# GUARD

GUARD checks whether a generated answer is supported by the supplied context. The [detector](code/guard.py) combines embedding similarity and natural language inference with an optional uncertainty score.

## Recorded results

The [SQuAD-Hallucinations experiment](results/rag_experiment_results.json) used 300 faithful answers and 300 constructed hallucinations. Its [runner](code/run_rag_experiments.py) combines two scores, weighting the embedding score at 30% and the inference score at 70%.

| Method | Hallucinations detected at 5% false positives | AUROC |
| --- | ---: | ---: |
| Embedding similarity | 47.7% | 0.902 |
| Natural language inference | 35.7% | 0.844 |
| GUARD (combined) | 58.3% | 0.899 |

The separate [TruthfulQA and SQuAD run](results/experiment_results.json) reports results by dataset. The [manuscript](paper/main.pdf) describes the approach.

## Try the detector

From the repository root:

```bash
cd code
python -m pip install -r requirements.txt
```

In a Python session started in that directory:

```python
from guard import GUARD

detector = GUARD(device="cpu")
result = detector.detect(
    context="Paris is the capital of France.",
    response="Berlin is the capital of France.",
)
print(result.is_hallucination, result.score)
```

To run the SQuAD experiment from the same directory:

```bash
python run_rag_experiments.py --n-samples 600 --output-dir ../results
```

## Citation

```bibtex
@misc{sinha2025guard,
  author = {Debu Sinha},
  title = {{GUARD}: Multi-Signal Hallucination Detection for Retrieval-Augmented Generation},
  year = {2025},
  url = {https://github.com/debu-sinha/guard}
}
```
