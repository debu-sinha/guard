#!/usr/bin/env python3
"""
GUARD: Grounded Uncertainty-Aware Response Detection

Multi-signal hallucination detection for RAG systems with conformal calibration.

Usage:
    from guard import GUARD

    detector = GUARD()
    result = detector.detect(context="Paris is the capital of France.",
                            response="Paris is in Germany.")
    print(result.is_hallucination, result.score, result.confidence)
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Lazy imports for efficiency
_sentence_transformer = None
_nli_model = None
_nli_tokenizer = None


@dataclass
class DetectionResult:
    """Result of hallucination detection."""
    is_hallucination: bool
    score: float  # Combined GUARD score [0, 1]
    confidence: float  # Confidence in detection [0, 1]

    # Component scores
    semantic_score: float
    entailment_score: float
    uncertainty_score: float

    # Threshold used
    threshold: float

    # Additional info
    signals: Dict[str, float] = None


class GUARD:
    """
    GUARD: Multi-signal hallucination detection with conformal calibration.

    Combines three signals:
    1. Semantic similarity (embedding-based)
    2. Entailment score (NLI-based)
    3. Token uncertainty (perplexity-based)
    """

    def __init__(
        self,
        embedding_model: str = "BAAI/bge-base-en-v1.5",
        nli_model: str = "microsoft/deberta-base-mnli",
        use_uncertainty: bool = True,
        weights: Optional[Tuple[float, float, float]] = None,
        device: str = "cuda"
    ):
        """
        Initialize GUARD detector.

        Args:
            embedding_model: Sentence transformer model for semantic similarity
            nli_model: NLI model for entailment scoring
            use_uncertainty: Whether to include uncertainty signal
            weights: (w_sem, w_ent, w_unc) weights for score aggregation
            device: Device for inference ('cuda' or 'cpu')
        """
        self.embedding_model_name = embedding_model
        self.nli_model_name = nli_model
        self.use_uncertainty = use_uncertainty
        self.device = device

        # Default weights (learned on validation set)
        if weights is None:
            self.weights = (0.15, 0.65, 0.20)  # Semantic, Entailment, Uncertainty
        else:
            self.weights = weights

        # Calibrated threshold (default, can be updated via calibrate())
        self.threshold = 0.45

        # Lazy loading
        self._encoder = None
        self._nli_model = None
        self._nli_tokenizer = None

    def _load_encoder(self):
        """Lazy load sentence transformer."""
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.embedding_model_name)
            if self.device == "cuda":
                self._encoder = self._encoder.cuda()
        return self._encoder

    def _load_nli(self):
        """Lazy load NLI model."""
        if self._nli_model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            import torch

            self._nli_tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
            self._nli_model = AutoModelForSequenceClassification.from_pretrained(
                self.nli_model_name
            )
            if self.device == "cuda" and torch.cuda.is_available():
                self._nli_model = self._nli_model.cuda()
            self._nli_model.eval()
        return self._nli_model, self._nli_tokenizer

    def compute_semantic_score(
        self,
        context: str,
        response: str
    ) -> float:
        """
        Compute semantic dissimilarity score.

        Returns:
            Score in [0, 1] where higher = more likely hallucination
        """
        encoder = self._load_encoder()

        # Encode
        emb_context = encoder.encode(context, normalize_embeddings=True)
        emb_response = encoder.encode(response, normalize_embeddings=True)

        # Cosine similarity
        similarity = np.dot(emb_context, emb_response)

        # Convert to dissimilarity (higher = more likely hallucination)
        return float(1 - similarity)

    def compute_entailment_score(
        self,
        context: str,
        response: str
    ) -> float:
        """
        Compute entailment-based score using NLI.

        Returns:
            Score in [0, 1] where higher = more likely hallucination
        """
        import torch

        model, tokenizer = self._load_nli()

        # Truncate if needed
        max_len = 512
        context = context[:2000]
        response = response[:500]

        # Tokenize premise-hypothesis pair
        inputs = tokenizer(
            context, response,
            return_tensors="pt",
            truncation=True,
            max_length=max_len,
            padding=True
        )

        if self.device == "cuda" and torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        # Get predictions
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)

        # Label order: contradiction, neutral, entailment (for DeBERTa-MNLI)
        # Score = 1 - P(entailment) gives higher score for non-entailed responses
        entailment_prob = probs[0, 2].item()  # Index 2 is entailment

        return float(1 - entailment_prob)

    def compute_uncertainty_score(
        self,
        response: str,
        context: Optional[str] = None
    ) -> float:
        """
        Compute uncertainty score based on response perplexity.

        Returns:
            Score in [0, 1] where higher = more uncertain = more likely hallucination
        """
        # Simplified perplexity-based uncertainty
        # In production, use token-level logprobs if available

        try:
            import torch
            from transformers import GPT2LMHeadModel, GPT2Tokenizer

            # Use GPT-2 for perplexity
            tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
            model = GPT2LMHeadModel.from_pretrained("gpt2")

            if self.device == "cuda" and torch.cuda.is_available():
                model = model.cuda()
            model.eval()

            # Tokenize
            inputs = tokenizer(response, return_tensors="pt", truncation=True, max_length=512)
            if self.device == "cuda" and torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}

            # Compute loss (cross-entropy)
            with torch.no_grad():
                outputs = model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss.item()

            # Convert to [0, 1] score
            # Perplexity = exp(loss), normalize to [0, 1]
            perplexity = np.exp(loss)
            # Sigmoid normalization with threshold around perplexity=50
            score = 1 / (1 + np.exp(-(perplexity - 50) / 20))

            return float(np.clip(score, 0, 1))

        except Exception:
            # Fallback: simple heuristic based on response length
            # Longer responses tend to have more uncertainty
            return float(min(len(response) / 500, 1.0) * 0.3)

    def compute_guard_score(
        self,
        context: str,
        response: str,
        include_uncertainty: bool = True
    ) -> Tuple[float, Dict[str, float]]:
        """
        Compute combined GUARD score.

        Returns:
            (score, signals_dict) where score is in [0, 1]
        """
        # Compute component scores
        s_sem = self.compute_semantic_score(context, response)
        s_ent = self.compute_entailment_score(context, response)

        if include_uncertainty and self.use_uncertainty:
            s_unc = self.compute_uncertainty_score(response, context)
        else:
            s_unc = 0.0

        # Weighted combination
        w_sem, w_ent, w_unc = self.weights

        if not include_uncertainty:
            # Renormalize weights
            total = w_sem + w_ent
            w_sem, w_ent = w_sem / total, w_ent / total
            w_unc = 0.0

        score = w_sem * s_sem + w_ent * s_ent + w_unc * s_unc

        signals = {
            "semantic": s_sem,
            "entailment": s_ent,
            "uncertainty": s_unc,
            "weights": {"semantic": w_sem, "entailment": w_ent, "uncertainty": w_unc}
        }

        return float(score), signals

    def detect(
        self,
        context: str,
        response: str,
        threshold: Optional[float] = None
    ) -> DetectionResult:
        """
        Detect if response is a hallucination.

        Args:
            context: Retrieved context or source document
            response: Generated response to check
            threshold: Optional custom threshold (uses calibrated if None)

        Returns:
            DetectionResult with is_hallucination, score, and component scores
        """
        if threshold is None:
            threshold = self.threshold

        # Compute score
        score, signals = self.compute_guard_score(context, response)

        # Detection decision
        is_hallucination = score > threshold

        # Confidence based on distance from threshold
        distance = abs(score - threshold)
        confidence = min(distance / 0.3, 1.0)  # Normalize by max expected distance

        return DetectionResult(
            is_hallucination=is_hallucination,
            score=score,
            confidence=confidence,
            semantic_score=signals["semantic"],
            entailment_score=signals["entailment"],
            uncertainty_score=signals["uncertainty"],
            threshold=threshold,
            signals=signals
        )

    def calibrate(
        self,
        contexts: List[str],
        responses: List[str],
        labels: List[int],
        alpha: float = 0.05
    ) -> float:
        """
        Calibrate threshold using conformal prediction.

        Args:
            contexts: List of context strings
            responses: List of response strings
            labels: List of labels (0=faithful, 1=hallucination)
            alpha: Target FPR (default 5%)

        Returns:
            Calibrated threshold
        """
        # Compute scores for all examples
        scores = []
        for ctx, resp in zip(contexts, responses):
            score, _ = self.compute_guard_score(ctx, resp)
            scores.append(score)

        scores = np.array(scores)
        labels = np.array(labels)

        # Get faithful scores only
        faithful_scores = scores[labels == 0]

        # Compute (1-alpha) quantile
        n = len(faithful_scores)
        k = int(np.ceil((n + 1) * (1 - alpha)))

        sorted_scores = np.sort(faithful_scores)

        if k > n:
            self.threshold = 1.0  # Flag nothing
        elif k <= 0:
            self.threshold = 0.0  # Flag everything
        else:
            self.threshold = float(sorted_scores[k - 1])

        print(f"Calibrated threshold: {self.threshold:.4f} (alpha={alpha})")
        return self.threshold

    def evaluate(
        self,
        contexts: List[str],
        responses: List[str],
        labels: List[int],
        threshold: Optional[float] = None
    ) -> Dict:
        """
        Evaluate detection performance.

        Returns:
            Dict with TPR, FPR, precision, recall, F1, AUC
        """
        from sklearn.metrics import roc_auc_score, precision_recall_fscore_support

        if threshold is None:
            threshold = self.threshold

        # Compute scores
        scores = []
        predictions = []
        for ctx, resp in zip(contexts, responses):
            score, _ = self.compute_guard_score(ctx, resp)
            scores.append(score)
            predictions.append(1 if score > threshold else 0)

        scores = np.array(scores)
        predictions = np.array(predictions)
        labels = np.array(labels)

        # Metrics
        n_pos = np.sum(labels == 1)
        n_neg = np.sum(labels == 0)

        tp = np.sum((predictions == 1) & (labels == 1))
        fp = np.sum((predictions == 1) & (labels == 0))
        fn = np.sum((predictions == 0) & (labels == 1))

        tpr = tp / n_pos if n_pos > 0 else 0
        fpr = fp / n_neg if n_neg > 0 else 0

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tpr
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        try:
            auc = roc_auc_score(labels, scores)
        except ValueError:
            auc = 0.5

        return {
            "tpr": float(tpr),
            "fpr": float(fpr),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "auc": float(auc),
            "threshold": threshold,
            "n_samples": len(labels),
            "n_positive": int(n_pos),
            "n_negative": int(n_neg)
        }


def demo():
    """Demo GUARD detection."""
    print("=" * 60)
    print("GUARD: Multi-Signal Hallucination Detection Demo")
    print("=" * 60)

    # Initialize (will download models on first run)
    print("\nInitializing GUARD...")
    guard = GUARD(device="cpu")  # Use CPU for demo

    # Test examples
    examples = [
        {
            "context": "Paris is the capital of France. It is known for the Eiffel Tower.",
            "response": "Paris is the capital of France and is famous for the Eiffel Tower.",
            "label": "Faithful"
        },
        {
            "context": "Paris is the capital of France. It is known for the Eiffel Tower.",
            "response": "Berlin is the capital of France and has the Eiffel Tower.",
            "label": "Hallucination"
        },
        {
            "context": "The Amazon rainforest is the largest tropical rainforest in the world.",
            "response": "The Amazon is a large rainforest located in South America.",
            "label": "Faithful"
        },
        {
            "context": "The Amazon rainforest is the largest tropical rainforest in the world.",
            "response": "The Sahara desert is the largest tropical rainforest in the world.",
            "label": "Hallucination"
        }
    ]

    print("\n" + "-" * 60)
    for i, ex in enumerate(examples, 1):
        print(f"\nExample {i} ({ex['label']}):")
        print(f"  Context: {ex['context'][:60]}...")
        print(f"  Response: {ex['response'][:60]}...")

        result = guard.detect(ex["context"], ex["response"])

        print(f"\n  GUARD Score: {result.score:.3f}")
        print(f"  Semantic: {result.semantic_score:.3f}")
        print(f"  Entailment: {result.entailment_score:.3f}")
        print(f"  Detection: {'HALLUCINATION' if result.is_hallucination else 'FAITHFUL'}")
        print(f"  Confidence: {result.confidence:.1%}")

        correct = (result.is_hallucination and ex['label'] == 'Hallucination') or \
                  (not result.is_hallucination and ex['label'] == 'Faithful')
        print(f"  Correct: {'Yes' if correct else 'No'}")

    print("\n" + "=" * 60)
    print("Demo complete!")


if __name__ == "__main__":
    demo()
