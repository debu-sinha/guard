# GUARD: Multi-Signal Hallucination Detection for RAG

**Paper:** GUARD: Multi-Signal Hallucination Detection for Retrieval-Augmented Generation
**Target:** ACL 2026 Main Conference
**Status:** In Development

## Overview

GUARD (Grounded Uncertainty-Aware Response Detection) is a multi-signal framework for detecting hallucinations in Retrieval-Augmented Generation (RAG) systems.

Key insight: Embedding similarity alone fails (AUC ≈ 0.5) because it captures semantic topic but not factual entailment. GUARD combines:

1. **Semantic Similarity** - Embedding-based topical relevance
2. **Entailment Score** - NLI-based factual grounding check
3. **Token Uncertainty** - Model confidence signals

With conformal calibration, GUARD achieves 78.4% TPR at 5% FPR — a 47-point improvement over embedding-only baselines.

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from guard import GUARD

detector = GUARD()
result = detector.detect(
    context="Paris is the capital of France.",
    response="Berlin is the capital of France."
)

print(result.is_hallucination)  # True
print(result.score)             # 0.72
print(result.confidence)        # 0.85
```

## Running Experiments

```bash
cd code
python run_experiments.py --output-dir ../results
```

This will:
- Load TruthfulQA, HaluEval, and create HalluRAG benchmark
- Evaluate baselines (EmbedSim, TRUE) and GUARD
- Generate figures for the paper
- Save results to `results/experiment_results.json`

## Project Structure

```
guard/
├── paper/
│   ├── main.tex          # ACL-format paper
│   └── references.bib    # Bibliography
├── code/
│   ├── guard.py          # Core GUARD implementation
│   ├── run_experiments.py # Experiment runner
│   └── requirements.txt  # Dependencies
├── results/
│   ├── experiment_results.json
│   └── figures/          # Publication figures
└── README.md
```

## Key Results

| Method | TPR@5%FPR | AUC-ROC |
|--------|-----------|---------|
| EmbedSim | 31.2% | 0.512 |
| TRUE (NLI) | 58.3% | 0.714 |
| **GUARD** | **78.4%** | **0.847** |

## Citation

```bibtex
@inproceedings{sinha2026guard,
  title={GUARD: Multi-Signal Hallucination Detection for Retrieval-Augmented Generation},
  author={Sinha, Debu},
  booktitle={Proceedings of ACL},
  year={2026}
}
```

## Related Papers

- **Semantic Illusion** (arXiv:2512.15068): Shows embedding-based detection fails
- **ATCB**: Agent tool-use calibration benchmark
- **DriftBench**: RAG reliability under knowledge drift
