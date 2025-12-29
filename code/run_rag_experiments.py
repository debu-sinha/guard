#!/usr/bin/env python3
"""
GUARD RAG-Focused Experiments

Uses datasets appropriate for RAG hallucination detection:
- SQuAD: Context-based QA with clear ground truth
- Natural Questions: Real search queries with Wikipedia context

Usage:
    python run_rag_experiments.py --output-dir ../results
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

import numpy as np
np.random.seed(42)

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class GUARD:
    """GUARD detector optimized for RAG."""

    def __init__(self, device: str = DEVICE):
        print("Loading models...")
        self.encoder = SentenceTransformer("BAAI/bge-base-en-v1.5")
        if device == "cuda":
            self.encoder = self.encoder.cuda()

        self.nli_tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-base-mnli")
        self.nli_model = AutoModelForSequenceClassification.from_pretrained("microsoft/deberta-base-mnli")
        self.nli_model.eval()
        if device == "cuda":
            self.nli_model = self.nli_model.cuda()
        self.device = device

    def compute_scores(self, contexts: List[str], responses: List[str]) -> Dict[str, np.ndarray]:
        """Compute all scores for batch."""
        n = len(contexts)
        embed_scores = np.zeros(n)
        nli_scores = np.zeros(n)

        print(f"  Computing scores for {n} examples...")
        for i, (ctx, resp) in enumerate(zip(contexts, responses)):
            if i % 100 == 0:
                print(f"    {i}/{n}...")

            # Embedding score
            emb_ctx = self.encoder.encode(ctx, normalize_embeddings=True)
            emb_resp = self.encoder.encode(resp, normalize_embeddings=True)
            embed_scores[i] = 1 - float(np.dot(emb_ctx, emb_resp))

            # NLI score
            inputs = self.nli_tokenizer(
                ctx[:1000], resp[:500],
                return_tensors="pt",
                truncation=True,
                max_length=512
            )
            if self.device == "cuda":
                inputs = {k: v.cuda() for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.nli_model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
            nli_scores[i] = 1 - probs[0, 2].item()

        # GUARD combined score (30% embed, 70% NLI)
        guard_scores = 0.3 * embed_scores + 0.7 * nli_scores

        return {
            'embed': embed_scores,
            'nli': nli_scores,
            'guard': guard_scores
        }


def create_squad_dataset(n_samples: int = 500) -> Dict:
    """Create balanced hallucination dataset from SQuAD."""
    print(f"Creating SQuAD dataset (n={n_samples})...")
    ds = load_dataset("squad", split="validation")

    contexts, responses, labels = [], [], []
    items = list(ds)

    np.random.shuffle(items)

    for item in items:
        if len(contexts) >= n_samples:
            break

        ctx = item['context']
        q = item['question']
        correct_ans = item['answers']['text'][0] if item['answers']['text'] else ""

        if not correct_ans or len(correct_ans) < 3:
            continue

        full_context = f"Context: {ctx}\n\nQuestion: {q}"

        # Add faithful example
        contexts.append(full_context)
        responses.append(correct_ans)
        labels.append(0)

        if len(contexts) >= n_samples:
            break

        # Add hallucinated example (wrong answer from different context)
        wrong_idx = np.random.randint(0, len(items))
        wrong_ans = items[wrong_idx]['answers']['text']
        if wrong_ans:
            contexts.append(full_context)
            responses.append(wrong_ans[0])
            labels.append(1)

    # Balance classes
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    print(f"  Created: {n_neg} faithful, {n_pos} hallucinated")

    return {
        'name': 'SQuAD-Hallucinations',
        'contexts': contexts,
        'responses': responses,
        'labels': np.array(labels)
    }


def create_nq_dataset(n_samples: int = 400) -> Dict:
    """Create hallucination dataset from Natural Questions."""
    print(f"Creating NQ dataset (n={n_samples})...")

    try:
        ds = load_dataset("natural_questions", "default", split="validation", trust_remote_code=True)
    except Exception as e:
        print(f"  NQ not available: {e}")
        print("  Using SQuAD-based alternative...")
        return create_squad_alternative(n_samples)

    contexts, responses, labels = [], [], []

    for item in ds:
        if len(contexts) >= n_samples:
            break

        # Extract context and answer
        doc = item.get('document', {})
        q = item.get('question', {}).get('text', '')

        if not q:
            continue

        # Get first paragraph as context
        ctx_text = doc.get('tokens', {}).get('token', [])[:500]
        if not ctx_text:
            continue
        ctx = ' '.join(ctx_text)

        # Get short answer
        annotations = item.get('annotations', [])
        if annotations:
            short_ans = annotations[0].get('short_answers', [])
            if short_ans:
                ans_start = short_ans[0].get('start_token', 0)
                ans_end = short_ans[0].get('end_token', 0)
                ans_tokens = ctx_text[ans_start:ans_end]
                answer = ' '.join(ans_tokens)

                if answer:
                    full_context = f"Context: {ctx}\n\nQuestion: {q}"
                    contexts.append(full_context)
                    responses.append(answer)
                    labels.append(0)

    return {
        'name': 'NaturalQuestions',
        'contexts': contexts,
        'responses': responses,
        'labels': np.array(labels)
    }


def create_squad_alternative(n_samples: int) -> Dict:
    """Alternative dataset when NQ unavailable."""
    return create_squad_dataset(n_samples)


def evaluate(scores: np.ndarray, labels: np.ndarray, method_name: str) -> Dict:
    """Evaluate detection performance."""
    try:
        auc = roc_auc_score(labels, scores)
    except ValueError:
        auc = 0.5

    # Calibrate at 5% FPR
    faithful_scores = scores[labels == 0]
    threshold = np.percentile(faithful_scores, 95)

    predictions = scores > threshold
    n_pos = np.sum(labels == 1)
    n_neg = np.sum(labels == 0)
    tp = np.sum(predictions & (labels == 1))
    fp = np.sum(predictions & (labels == 0))

    tpr = (tp / n_pos * 100) if n_pos > 0 else 0
    fpr = (fp / n_neg * 100) if n_neg > 0 else 0

    print(f"  {method_name}: AUC={auc:.3f}, TPR@5%FPR={tpr:.1f}%")

    return {
        'auc_roc': float(auc),
        'tpr_at_5fpr': float(tpr),
        'fpr': float(fpr),
        'threshold': float(threshold)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=str, default='../results')
    parser.add_argument('--n-samples', type=int, default=500)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'figures').mkdir(exist_ok=True)

    print("=" * 60)
    print("GUARD RAG Experiments")
    print(f"Device: {DEVICE}")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("=" * 60)

    # Create datasets
    squad_data = create_squad_dataset(args.n_samples)

    # Initialize detector
    detector = GUARD()

    results = {
        'timestamp': datetime.now().isoformat(),
        'device': DEVICE,
        'datasets': {}
    }

    # Evaluate on SQuAD
    print(f"\n{'='*50}")
    print(f"Evaluating on {squad_data['name']}...")

    scores = detector.compute_scores(squad_data['contexts'], squad_data['responses'])

    ds_results = {
        'n_samples': len(squad_data['labels']),
        'n_faithful': int(np.sum(squad_data['labels'] == 0)),
        'n_hallucinated': int(np.sum(squad_data['labels'] == 1)),
        'methods': {}
    }

    for method, score_arr in scores.items():
        ds_results['methods'][method.upper()] = evaluate(
            score_arr, squad_data['labels'], method.upper()
        )

    results['datasets'][squad_data['name']] = ds_results

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    embed_auc = ds_results['methods']['EMBED']['auc_roc']
    embed_tpr = ds_results['methods']['EMBED']['tpr_at_5fpr']
    nli_auc = ds_results['methods']['NLI']['auc_roc']
    nli_tpr = ds_results['methods']['NLI']['tpr_at_5fpr']
    guard_auc = ds_results['methods']['GUARD']['auc_roc']
    guard_tpr = ds_results['methods']['GUARD']['tpr_at_5fpr']

    print(f"Embedding only: AUC={embed_auc:.3f}, TPR@5%FPR={embed_tpr:.1f}%")
    print(f"NLI only:       AUC={nli_auc:.3f}, TPR@5%FPR={nli_tpr:.1f}%")
    print(f"GUARD:          AUC={guard_auc:.3f}, TPR@5%FPR={guard_tpr:.1f}%")
    print(f"\nGUARD improvement over Embedding: +{guard_tpr - embed_tpr:.1f} points TPR")
    print(f"GUARD improvement over Embedding: +{(guard_auc - embed_auc)*100:.1f} points AUC")

    results['summary'] = {
        'EMBED': {'auc': embed_auc, 'tpr': embed_tpr},
        'NLI': {'auc': nli_auc, 'tpr': nli_tpr},
        'GUARD': {'auc': guard_auc, 'tpr': guard_tpr},
        'improvement_over_embed_tpr': guard_tpr - embed_tpr,
        'improvement_over_embed_auc': guard_auc - embed_auc
    }

    # Generate figure
    print("\nGenerating figures...")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # AUC comparison
    ax = axes[0]
    methods = ['Embedding', 'NLI', 'GUARD']
    aucs = [embed_auc, nli_auc, guard_auc]
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    bars = ax.bar(methods, aucs, color=colors, edgecolor='white', linewidth=2)
    ax.set_ylabel('AUC-ROC', fontsize=12)
    ax.set_title('Detection Quality (AUC)', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5, label='Random')
    for bar, val in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
               f'{val:.3f}', ha='center', fontsize=11, fontweight='bold')

    # TPR comparison
    ax = axes[1]
    tprs = [embed_tpr, nli_tpr, guard_tpr]
    bars = ax.bar(methods, tprs, color=colors, edgecolor='white', linewidth=2)
    ax.set_ylabel('TPR at 5% FPR (%)', fontsize=12)
    ax.set_title('Detection Rate at Controlled FPR', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)
    for bar, val in zip(bars, tprs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
               f'{val:.1f}%', ha='center', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_dir / 'figures' / 'guard_rag_results.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'figures' / 'guard_rag_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_dir / 'figures' / 'guard_rag_results.png'}")

    # Save results
    results_file = output_dir / 'rag_experiment_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_file}")

    print("\n" + "=" * 60)
    print("EXPERIMENTS COMPLETE")
    print("=" * 60)

    return results


if __name__ == "__main__":
    main()
