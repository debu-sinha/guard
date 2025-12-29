#!/usr/bin/env python3
"""
GUARD Fast Experiments - Optimized for quick GPU runs

This version:
- Skips uncertainty component (slow GPT-2 inference)
- Uses smaller sample sizes
- Optimized for fast iteration

Usage:
    python run_fast_experiments.py --output-dir ../results
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

import numpy as np
np.random.seed(42)

# Check dependencies
try:
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    import torch
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install datasets sentence-transformers transformers scikit-learn scipy matplotlib torch")
    sys.exit(1)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")


class FastGUARD:
    """Fast GUARD without uncertainty (2-signal version)."""

    def __init__(self, device: str = DEVICE):
        print("Loading embedding model...")
        self.encoder = SentenceTransformer("BAAI/bge-base-en-v1.5")
        if device == "cuda":
            self.encoder = self.encoder.cuda()

        print("Loading NLI model...")
        self.nli_tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-base-mnli")
        self.nli_model = AutoModelForSequenceClassification.from_pretrained("microsoft/deberta-base-mnli")
        self.nli_model.eval()
        if device == "cuda":
            self.nli_model = self.nli_model.cuda()

        self.device = device
        # Weights: semantic 0.3, entailment 0.7
        self.w_sem = 0.3
        self.w_ent = 0.7

    def compute_score(self, context: str, response: str) -> float:
        """Compute GUARD score (higher = more likely hallucination)."""
        # Semantic dissimilarity
        emb_ctx = self.encoder.encode(context, normalize_embeddings=True)
        emb_resp = self.encoder.encode(response, normalize_embeddings=True)
        s_sem = 1 - float(np.dot(emb_ctx, emb_resp))

        # Entailment score
        inputs = self.nli_tokenizer(
            context[:1000], response[:500],
            return_tensors="pt",
            truncation=True,
            max_length=512
        )
        if self.device == "cuda":
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.nli_model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
        # DeBERTa-MNLI: [contradiction, neutral, entailment]
        s_ent = 1 - probs[0, 2].item()

        # Combined score
        return self.w_sem * s_sem + self.w_ent * s_ent


class EmbeddingBaseline:
    """Embedding-only baseline."""

    def __init__(self, device: str = DEVICE):
        self.encoder = SentenceTransformer("BAAI/bge-base-en-v1.5")
        if device == "cuda":
            self.encoder = self.encoder.cuda()

    def compute_score(self, context: str, response: str) -> float:
        emb_ctx = self.encoder.encode(context, normalize_embeddings=True)
        emb_resp = self.encoder.encode(response, normalize_embeddings=True)
        return float(1 - np.dot(emb_ctx, emb_resp))


def load_datasets(n_per_dataset: int = 400) -> Dict:
    """Load evaluation datasets."""
    datasets = {}

    # TruthfulQA
    print(f"Loading TruthfulQA (n={n_per_dataset})...")
    ds = load_dataset("truthful_qa", "generation", split="validation")
    contexts, responses, labels = [], [], []
    for item in ds:
        q = item['question']
        correct = item['correct_answers']
        incorrect = item['incorrect_answers']
        if correct:
            contexts.append(f"Question: {q}")
            responses.append(correct[0])
            labels.append(0)
        if incorrect:
            contexts.append(f"Question: {q}")
            responses.append(incorrect[0])
            labels.append(1)
        if len(contexts) >= n_per_dataset:
            break
    perm = np.random.permutation(len(contexts))[:n_per_dataset]
    datasets['TruthfulQA'] = {
        'contexts': [contexts[i] for i in perm],
        'responses': [responses[i] for i in perm],
        'labels': [labels[i] for i in perm]
    }

    # SQuAD-based
    print(f"Loading SQuAD (n={n_per_dataset})...")
    ds = load_dataset("squad", split="validation")
    contexts, responses, labels = [], [], []
    items = list(ds)[:n_per_dataset * 3]
    for i, item in enumerate(items):
        if len(contexts) >= n_per_dataset:
            break
        ctx = item['context'][:400]
        q = item['question']
        ans = item['answers']['text'][0] if item['answers']['text'] else ""
        if not ans:
            continue
        full_ctx = f"Context: {ctx}\nQuestion: {q}"
        if np.random.random() < 0.6:
            contexts.append(full_ctx)
            responses.append(ans)
            labels.append(0)
        else:
            wrong_idx = np.random.randint(0, len(items))
            wrong = items[wrong_idx]['answers']['text']
            contexts.append(full_ctx)
            responses.append(wrong[0] if wrong else "Unknown")
            labels.append(1)
    perm = np.random.permutation(len(contexts))[:n_per_dataset]
    datasets['SQuAD'] = {
        'contexts': [contexts[i] for i in perm],
        'responses': [responses[i] for i in perm],
        'labels': [labels[i] for i in perm]
    }

    return datasets


def evaluate(detector, contexts: List[str], responses: List[str], labels: List[int]) -> Dict:
    """Evaluate detector and return metrics."""
    scores = []
    for ctx, resp in zip(contexts, responses):
        scores.append(detector.compute_score(ctx, resp))

    scores = np.array(scores)
    labels = np.array(labels)

    # AUC
    try:
        auc_roc = roc_auc_score(labels, scores)
    except ValueError:
        auc_roc = 0.5

    # Calibrate threshold at 5% FPR
    faithful_scores = scores[labels == 0]
    threshold = np.percentile(faithful_scores, 95)

    # Metrics
    predictions = scores > threshold
    n_pos = np.sum(labels == 1)
    n_neg = np.sum(labels == 0)
    tp = np.sum(predictions & (labels == 1))
    fp = np.sum(predictions & (labels == 0))

    tpr = tp / n_pos if n_pos > 0 else 0
    fpr = fp / n_neg if n_neg > 0 else 0

    return {
        'auc_roc': float(auc_roc),
        'tpr_at_5fpr': float(tpr) * 100,
        'fpr': float(fpr) * 100,
        'threshold': float(threshold),
        'n_samples': len(labels)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=str, default='../results')
    parser.add_argument('--n-samples', type=int, default=400)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'figures').mkdir(exist_ok=True)

    print("=" * 60)
    print("GUARD Fast Experiments")
    print(f"Device: {DEVICE}")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("=" * 60)

    # Load datasets
    datasets = load_datasets(args.n_samples)

    # Initialize detectors
    print("\nInitializing detectors...")
    embed_baseline = EmbeddingBaseline()
    guard = FastGUARD()

    results = {
        'timestamp': datetime.now().isoformat(),
        'device': DEVICE,
        'n_samples': args.n_samples,
        'datasets': {},
        'summary': {}
    }

    # Evaluate
    for ds_name, ds_data in datasets.items():
        print(f"\n{'='*50}")
        print(f"Evaluating on {ds_name}...")
        n_pos = sum(ds_data['labels'])
        n_neg = len(ds_data['labels']) - n_pos
        print(f"  N={len(ds_data['labels'])} (faithful={n_neg}, hallucinated={n_pos})")

        results['datasets'][ds_name] = {'methods': {}}

        # Embedding baseline
        print("  EmbedSim...")
        embed_metrics = evaluate(embed_baseline, ds_data['contexts'],
                                ds_data['responses'], ds_data['labels'])
        results['datasets'][ds_name]['methods']['EmbedSim'] = embed_metrics
        print(f"    AUC: {embed_metrics['auc_roc']:.3f}, TPR@5%FPR: {embed_metrics['tpr_at_5fpr']:.1f}%")

        # GUARD
        print("  GUARD...")
        guard_metrics = evaluate(guard, ds_data['contexts'],
                                ds_data['responses'], ds_data['labels'])
        results['datasets'][ds_name]['methods']['GUARD'] = guard_metrics
        print(f"    AUC: {guard_metrics['auc_roc']:.3f}, TPR@5%FPR: {guard_metrics['tpr_at_5fpr']:.1f}%")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for method in ['EmbedSim', 'GUARD']:
        avg_auc = np.mean([results['datasets'][ds]['methods'][method]['auc_roc']
                          for ds in datasets])
        avg_tpr = np.mean([results['datasets'][ds]['methods'][method]['tpr_at_5fpr']
                          for ds in datasets])
        results['summary'][method] = {
            'avg_auc': float(avg_auc),
            'avg_tpr_at_5fpr': float(avg_tpr)
        }
        print(f"{method}: AUC={avg_auc:.3f}, TPR@5%FPR={avg_tpr:.1f}%")

    # Calculate improvement
    embed_tpr = results['summary']['EmbedSim']['avg_tpr_at_5fpr']
    guard_tpr = results['summary']['GUARD']['avg_tpr_at_5fpr']
    improvement = guard_tpr - embed_tpr
    print(f"\nGUARD improvement over EmbedSim: +{improvement:.1f} points")

    # Generate figure
    print("\nGenerating figure...")
    fig, ax = plt.subplots(figsize=(8, 5))
    methods = ['EmbedSim', 'GUARD']
    tprs = [results['summary'][m]['avg_tpr_at_5fpr'] for m in methods]
    colors = ['#e74c3c', '#2ecc71']
    bars = ax.bar(methods, tprs, color=colors, edgecolor='white', linewidth=2)
    ax.set_ylabel('TPR at 5% FPR (%)', fontsize=12)
    ax.set_title('Hallucination Detection Performance', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)
    for bar, val in zip(bars, tprs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
               f'{val:.1f}%', ha='center', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'figures' / 'guard_comparison.pdf', dpi=300)
    plt.savefig(output_dir / 'figures' / 'guard_comparison.png', dpi=150)
    plt.close()
    print(f"  Saved: {output_dir / 'figures' / 'guard_comparison.png'}")

    # Save results
    results_file = output_dir / 'experiment_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_file}")

    print("\n" + "=" * 60)
    print("EXPERIMENTS COMPLETE")
    print("=" * 60)

    return results


if __name__ == "__main__":
    main()
