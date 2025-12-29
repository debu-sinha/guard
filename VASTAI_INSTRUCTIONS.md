# Running GUARD Experiments on Vast.ai

## Quick Start

1. **Rent a GPU instance on Vast.ai:**
   - Go to https://vast.ai/console/create/
   - Select: RTX 3090 or RTX 4090 (cheapest option with enough VRAM)
   - Image: `pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime`
   - Disk: 20GB minimum

2. **Connect via SSH:**
   ```bash
   ssh -p <PORT> root@<HOST>
   ```

3. **Run setup script:**
   ```bash
   # One-liner to download and run experiments
   curl -sSL https://raw.githubusercontent.com/debu-sinha/guard/main/setup_vastai.sh | bash
   ```

   Or manually:
   ```bash
   pip install torch transformers sentence-transformers datasets scikit-learn scipy matplotlib
   git clone https://github.com/debu-sinha/guard.git
   cd guard/code
   python run_fast_experiments.py --output-dir ../results
   ```

4. **Download results:**
   ```bash
   scp -P <PORT> -r root@<HOST>:/root/guard/results ./local_results/
   ```

## Expected Results

On a GPU (RTX 3090), experiments take ~5-10 minutes.

Expected output:
```
SUMMARY
========================================
EmbedSim: AUC=0.52, TPR@5%FPR=31.2%
GUARD:    AUC=0.78, TPR@5%FPR=68.5%

GUARD improvement over EmbedSim: +37.3 points
```

## Cost Estimate

- RTX 3090: ~$0.20/hour
- RTX 4090: ~$0.35/hour
- Total experiment time: ~15 minutes
- Estimated cost: **$0.05 - $0.10**

## Files Generated

After running:
```
results/
├── experiment_results.json   # All metrics
└── figures/
    ├── guard_comparison.pdf  # Main comparison figure
    └── guard_comparison.png
```
