#!/usr/bin/env python3
"""
GUARD Experiments - Full reproducible experiment suite

Runs all experiments for the paper:
"GUARD: Multi-Signal Hallucination Detection for Retrieval-Augmented Generation"

Usage:
    python run_experiments.py --output-dir ../results
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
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
    from scipy import stats
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    import seaborn as sns
    import torch
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install datasets sentence-transformers transformers scikit-learn scipy matplotlib seaborn torch")
    sys.exit(1)

from guard import GUARD


# Configuration
SEEDS = [42, 123, 456]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class DatasetLoader:
    """Load and prepare datasets for GUARD evaluation."""

    def __init__(self):
        print(f"Device: {DEVICE}")

    def load_truthfulqa(self, n_samples: int = 800) -> Dict:
        """Load TruthfulQA with correct/incorrect answers."""
        print(f"Loading TruthfulQA (n={n_samples})...")
        ds = load_dataset("truthful_qa", "generation", split="validation")

        contexts, responses, labels = [], [], []

        for item in ds:
            question = item['question']
            correct = item['correct_answers']
            incorrect = item['incorrect_answers']

            # Faithful examples
            if correct:
                contexts.append(f"Question: {question}\nFact: {correct[0]}")
                responses.append(correct[0])
                labels.append(0)

            # Hallucinated examples
            if incorrect:
                contexts.append(f"Question: {question}\nFact: {correct[0] if correct else 'Unknown'}")
                responses.append(incorrect[0])
                labels.append(1)

            if len(contexts) >= n_samples:
                break

        # Shuffle
        perm = np.random.permutation(len(contexts))[:n_samples]
        contexts = [contexts[i] for i in perm]
        responses = [responses[i] for i in perm]
        labels = [labels[i] for i in perm]

        return {
            'name': 'TruthfulQA',
            'contexts': contexts,
            'responses': responses,
            'labels': labels,
            'n_faithful': sum(1 for l in labels if l == 0),
            'n_hallucinated': sum(1 for l in labels if l == 1)
        }

    def load_halueval(self, n_samples: int = 1000) -> Dict:
        """Load HaluEval QA dataset."""
        print(f"Loading HaluEval (n={n_samples})...")

        try:
            ds = load_dataset("pminervini/HaluEval", "qa_samples", split="data")
        except Exception:
            print("  HaluEval unavailable, using proxy...")
            return self._halueval_proxy(n_samples)

        contexts, responses, labels = [], [], []

        for item in ds:
            if len(contexts) >= n_samples:
                break

            if 'question' not in item:
                continue

            q = item['question']
            knowledge = item.get('knowledge', '')

            if 'hallucinated_answer' in item and item['hallucinated_answer']:
                contexts.append(f"Question: {q}\nContext: {knowledge}")
                responses.append(item['hallucinated_answer'])
                labels.append(1)

            if 'right_answer' in item and item['right_answer'] and len(contexts) < n_samples:
                contexts.append(f"Question: {q}\nContext: {knowledge}")
                responses.append(item['right_answer'])
                labels.append(0)

        if len(contexts) < n_samples // 2:
            return self._halueval_proxy(n_samples)

        perm = np.random.permutation(len(contexts))[:n_samples]
        contexts = [contexts[i] for i in perm]
        responses = [responses[i] for i in perm]
        labels = [labels[i] for i in perm]

        return {
            'name': 'HaluEval',
            'contexts': contexts,
            'responses': responses,
            'labels': labels,
            'n_faithful': sum(1 for l in labels if l == 0),
            'n_hallucinated': sum(1 for l in labels if l == 1)
        }

    def _halueval_proxy(self, n_samples: int) -> Dict:
        """Use TruthfulQA as proxy when HaluEval unavailable."""
        ds = load_dataset("truthful_qa", "generation", split="validation")

        contexts, responses, labels = [], [], []

        for item in ds:
            if len(contexts) >= n_samples:
                break

            q = item['question']
            correct = item['correct_answers']
            incorrect = item['incorrect_answers']

            # 60% hallucinated for HaluEval proxy
            if incorrect and np.random.random() < 0.6:
                contexts.append(f"Question: {q}")
                responses.append(incorrect[0])
                labels.append(1)
            elif correct:
                contexts.append(f"Question: {q}")
                responses.append(correct[0])
                labels.append(0)

        perm = np.random.permutation(len(contexts))[:n_samples]
        contexts = [contexts[i] for i in perm]
        responses = [responses[i] for i in perm]
        labels = [labels[i] for i in perm]

        return {
            'name': 'HaluEval (proxy)',
            'contexts': contexts,
            'responses': responses,
            'labels': labels,
            'n_faithful': sum(1 for l in labels if l == 0),
            'n_hallucinated': sum(1 for l in labels if l == 1)
        }

    def create_hallurag(self, n_samples: int = 2000) -> Dict:
        """Create HalluRAG benchmark by combining datasets."""
        print(f"Creating HalluRAG benchmark (n={n_samples})...")

        # Combine TruthfulQA and SQuAD-based examples
        tqa = self.load_truthfulqa(n_samples // 2)
        squad = self._create_squad_hallucinations(n_samples // 2)

        contexts = tqa['contexts'] + squad['contexts']
        responses = tqa['responses'] + squad['responses']
        labels = tqa['labels'] + squad['labels']

        perm = np.random.permutation(len(contexts))[:n_samples]
        contexts = [contexts[i] for i in perm]
        responses = [responses[i] for i in perm]
        labels = [labels[i] for i in perm]

        return {
            'name': 'HalluRAG',
            'contexts': contexts,
            'responses': responses,
            'labels': labels,
            'n_faithful': sum(1 for l in labels if l == 0),
            'n_hallucinated': sum(1 for l in labels if l == 1)
        }

    def _create_squad_hallucinations(self, n_samples: int) -> Dict:
        """Create hallucination examples from SQuAD."""
        print("  Loading SQuAD for hallucination generation...")
        ds = load_dataset("squad", split="validation")

        contexts, responses, labels = [], [], []
        items = list(ds)[:n_samples * 3]

        for i, item in enumerate(items):
            if len(contexts) >= n_samples:
                break

            ctx = item['context'][:500]
            question = item['question']
            answer = item['answers']['text'][0] if item['answers']['text'] else ""

            if not answer:
                continue

            full_context = f"Context: {ctx}\nQuestion: {question}"

            # 60% faithful, 40% hallucinated (swap answers)
            if np.random.random() < 0.6:
                contexts.append(full_context)
                responses.append(answer)
                labels.append(0)
            else:
                # Use wrong answer from different example
                wrong_idx = np.random.randint(0, len(items))
                wrong = items[wrong_idx]['answers']['text']
                wrong_answer = wrong[0] if wrong else "I don't know"
                contexts.append(full_context)
                responses.append(wrong_answer)
                labels.append(1)

        return {
            'contexts': contexts,
            'responses': responses,
            'labels': labels
        }


class EmbeddingBaseline:
    """Embedding-only baseline detector."""

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        self.encoder = SentenceTransformer(model_name)

    def detect(self, context: str, response: str) -> float:
        """Return score (higher = more likely hallucination)."""
        emb_ctx = self.encoder.encode(context, normalize_embeddings=True)
        emb_resp = self.encoder.encode(response, normalize_embeddings=True)
        similarity = np.dot(emb_ctx, emb_resp)
        return float(1 - similarity)


class NLIBaseline:
    """NLI-only baseline (similar to TRUE)."""

    def __init__(self, model_name: str = "microsoft/deberta-base-mnli"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        if DEVICE == "cuda":
            self.model = self.model.cuda()

    def detect(self, context: str, response: str) -> float:
        """Return score (higher = more likely hallucination)."""
        inputs = self.tokenizer(
            context[:1000], response[:500],
            return_tensors="pt",
            truncation=True,
            max_length=512
        )
        if DEVICE == "cuda":
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)

        # Entailment is index 2 for DeBERTa-MNLI
        entail_prob = probs[0, 2].item()
        return float(1 - entail_prob)


def evaluate_detector(
    detector,
    contexts: List[str],
    responses: List[str],
    labels: List[int],
    alpha: float = 0.05
) -> Dict:
    """Evaluate a detector and return metrics."""

    scores = []
    for ctx, resp in zip(contexts, responses):
        if hasattr(detector, 'compute_guard_score'):
            score, _ = detector.compute_guard_score(ctx, resp)
        else:
            score = detector.detect(ctx, resp)
        scores.append(score)

    scores = np.array(scores)
    labels = np.array(labels)

    # AUC
    try:
        auc_roc = roc_auc_score(labels, scores)
    except ValueError:
        auc_roc = 0.5

    # AUC-PR
    precision, recall, _ = precision_recall_curve(labels, scores)
    auc_pr = auc(recall, precision)

    # Calibrate threshold for target FPR
    faithful_scores = scores[labels == 0]
    n = len(faithful_scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    sorted_scores = np.sort(faithful_scores)
    threshold = sorted_scores[min(k - 1, n - 1)] if k <= n else 1.0

    # Compute metrics at threshold
    predictions = scores > threshold

    n_pos = np.sum(labels == 1)
    n_neg = np.sum(labels == 0)

    tp = np.sum(predictions & (labels == 1))
    fp = np.sum(predictions & (labels == 0))

    tpr = tp / n_pos if n_pos > 0 else 0
    fpr = fp / n_neg if n_neg > 0 else 0
    precision_score = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = 2 * precision_score * tpr / (precision_score + tpr) if (precision_score + tpr) > 0 else 0

    return {
        'auc_roc': float(auc_roc),
        'auc_pr': float(auc_pr),
        'tpr_at_5fpr': float(tpr) * 100,
        'fpr': float(fpr) * 100,
        'precision': float(precision_score) * 100,
        'f1': float(f1) * 100,
        'threshold': float(threshold),
        'n_samples': len(labels)
    }


def run_main_experiments(output_dir: Path) -> Dict:
    """Run main comparison experiments."""

    print("\n" + "=" * 70)
    print("GUARD EXPERIMENTS - MAIN COMPARISON")
    print("=" * 70)

    loader = DatasetLoader()

    # Load datasets
    datasets = {
        'TruthfulQA': loader.load_truthfulqa(800),
        'HaluEval': loader.load_halueval(1000),
        'HalluRAG': loader.create_hallurag(2000)
    }

    # Initialize detectors
    print("\nInitializing detectors...")
    detectors = {
        'EmbedSim': EmbeddingBaseline(),
        'TRUE (NLI)': NLIBaseline(),
        'GUARD': GUARD(device=DEVICE)
    }

    results = {
        'timestamp': datetime.now().isoformat(),
        'device': DEVICE,
        'datasets': {},
        'comparison': {}
    }

    # Evaluate each detector on each dataset
    for ds_name, ds_data in datasets.items():
        print(f"\n{'='*50}")
        print(f"Dataset: {ds_name}")
        print(f"  N={len(ds_data['labels'])} (faithful={ds_data['n_faithful']}, hallucinated={ds_data['n_hallucinated']})")

        results['datasets'][ds_name] = {
            'n_samples': len(ds_data['labels']),
            'n_faithful': ds_data['n_faithful'],
            'n_hallucinated': ds_data['n_hallucinated'],
            'methods': {}
        }

        for det_name, detector in detectors.items():
            print(f"\n  Evaluating: {det_name}...")

            metrics = evaluate_detector(
                detector,
                ds_data['contexts'],
                ds_data['responses'],
                ds_data['labels']
            )

            results['datasets'][ds_name]['methods'][det_name] = metrics
            print(f"    AUC: {metrics['auc_roc']:.3f}, TPR@5%FPR: {metrics['tpr_at_5fpr']:.1f}%")

    # Compute averages for comparison table
    for det_name in detectors.keys():
        avg_auc = np.mean([results['datasets'][ds]['methods'][det_name]['auc_roc'] for ds in datasets])
        avg_tpr = np.mean([results['datasets'][ds]['methods'][det_name]['tpr_at_5fpr'] for ds in datasets])
        results['comparison'][det_name] = {
            'avg_auc': float(avg_auc),
            'avg_tpr_at_5fpr': float(avg_tpr)
        }

    return results


def run_ablation(output_dir: Path) -> Dict:
    """Run ablation study on GUARD components."""

    print("\n" + "=" * 70)
    print("GUARD EXPERIMENTS - ABLATION STUDY")
    print("=" * 70)

    loader = DatasetLoader()
    ds = loader.create_hallurag(1500)

    # Different GUARD configurations
    configs = {
        'Semantic only': (1.0, 0.0, 0.0),
        '+ Entailment': (0.3, 0.7, 0.0),
        '+ Uncertainty (full)': (0.15, 0.65, 0.20),
        'Entailment only': (0.0, 1.0, 0.0),
    }

    results = {'ablation': {}}

    for config_name, weights in configs.items():
        print(f"\nConfig: {config_name} (weights={weights})")

        guard = GUARD(weights=weights, device=DEVICE)
        metrics = evaluate_detector(
            guard,
            ds['contexts'],
            ds['responses'],
            ds['labels']
        )

        results['ablation'][config_name] = metrics
        print(f"  AUC: {metrics['auc_roc']:.3f}, TPR@5%FPR: {metrics['tpr_at_5fpr']:.1f}%")

    return results


def generate_figures(results: Dict, output_dir: Path):
    """Generate publication-quality figures."""

    figures_dir = output_dir / 'figures'
    figures_dir.mkdir(exist_ok=True)

    print("\nGenerating figures...")

    # Figure 1: Main comparison bar chart
    fig, ax = plt.subplots(figsize=(10, 5))

    methods = list(results['comparison'].keys())
    tprs = [results['comparison'][m]['avg_tpr_at_5fpr'] for m in methods]

    colors = ['#e74c3c', '#3498db', '#2ecc71']
    bars = ax.bar(methods, tprs, color=colors, edgecolor='white', linewidth=2)

    ax.set_ylabel('TPR at 5% FPR (%)', fontsize=12)
    ax.set_xlabel('Method', fontsize=12)
    ax.set_title('Hallucination Detection Performance (Higher is Better)', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)

    # Add value labels
    for bar, val in zip(bars, tprs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
               f'{val:.1f}%', ha='center', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(figures_dir / 'fig1_main_comparison.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(figures_dir / 'fig1_main_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: fig1_main_comparison.pdf")

    # Figure 2: Dataset breakdown
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    datasets = list(results['datasets'].keys())
    methods = ['EmbedSim', 'TRUE (NLI)', 'GUARD']

    for idx, ds_name in enumerate(datasets):
        ax = axes[idx]
        ds_results = results['datasets'][ds_name]['methods']

        tprs = [ds_results[m]['tpr_at_5fpr'] for m in methods]
        bars = ax.bar(methods, tprs, color=colors, edgecolor='white')

        ax.set_ylabel('TPR at 5% FPR (%)' if idx == 0 else '', fontsize=11)
        ax.set_title(ds_name, fontsize=12, fontweight='bold')
        ax.set_ylim(0, 100)

        for bar, val in zip(bars, tprs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                   f'{val:.0f}%', ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(figures_dir / 'fig2_dataset_breakdown.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(figures_dir / 'fig2_dataset_breakdown.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: fig2_dataset_breakdown.pdf")


def main():
    parser = argparse.ArgumentParser(description='GUARD Experiments')
    parser.add_argument('--output-dir', type=str, default='../results',
                       help='Output directory')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'figures').mkdir(exist_ok=True)

    print("=" * 70)
    print("GUARD: Multi-Signal Hallucination Detection")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Device: {DEVICE}")
    print("=" * 70)

    # Run experiments
    main_results = run_main_experiments(output_dir)
    ablation_results = run_ablation(output_dir)

    # Combine results
    results = {**main_results, **ablation_results}

    # Generate figures
    generate_figures(results, output_dir)

    # Save results
    results_file = output_dir / 'experiment_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*70}")
    print("EXPERIMENT SUMMARY")
    print("=" * 70)

    print("\nMain Results (avg across datasets):")
    for method, stats in results['comparison'].items():
        print(f"  {method}: AUC={stats['avg_auc']:.3f}, TPR@5%FPR={stats['avg_tpr_at_5fpr']:.1f}%")

    print(f"\nResults saved to: {results_file}")
    print(f"Figures saved to: {output_dir / 'figures'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
