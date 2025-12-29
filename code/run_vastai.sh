#!/bin/bash
# GUARD Experiments - Vast.ai Runner
# Run this on a Vast.ai instance with GPU

set -e

echo "========================================"
echo "GUARD Experiments - Vast.ai Setup"
echo "========================================"

# Install dependencies
pip install torch transformers sentence-transformers datasets scikit-learn scipy matplotlib seaborn --quiet

# Clone or create experiment files
mkdir -p /workspace/guard
cd /workspace/guard

# Copy the experiment files (will be done via scp or git)
# For now, create them inline

cat > guard.py << 'PYTHON_EOF'
# GUARD implementation will be copied here
PYTHON_EOF

cat > run_experiments.py << 'PYTHON_EOF'
# Experiment runner will be copied here
PYTHON_EOF

# Run experiments
echo "Running GUARD experiments..."
python run_experiments.py --output-dir ./results

echo "========================================"
echo "Experiments complete!"
echo "Results saved to ./results/"
echo "========================================"
