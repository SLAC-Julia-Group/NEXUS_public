#!/bin/bash
# GPU environment setup — EXAMPLE for NERSC Perlmutter.
# Usage: source gpu_setup.sh
#
# This script is cluster-specific: the `module load` lines below are the
# Perlmutter recipe. Adapt (or delete) them for your own site. The project's
# TensorFlow (2.13.x) comes from the venv activated by setup.sh; the CUDA/cuDNN
# runtime is what the system module provides.

# 1. Activate virtual environment (provides TensorFlow 2.13.x)
source setup.sh

# 2. Load site GPU modules (Perlmutter example — edit for your cluster).
#    These provide the CUDA/cuDNN runtime TensorFlow needs. Comment out or
#    replace with your cluster's equivalents if you are not on Perlmutter.
module load craype
module load cudatoolkit    # replace with your site's CUDA module

# 3. Set environment variables for GPU and threading
export SLURM_CPU_BIND="cores"
export NUMEXPR_MAX_THREADS=128
export CUDA_VISIBLE_DEVICES=0
export TF_NUM_INTEROP_THREADS=8
export TF_NUM_INTRAOP_THREADS=16
export OMP_NUM_THREADS=16

# 4. Verify GPU access
echo "Checking GPU access..."
nvidia-smi || {
    echo "WARNING: nvidia-smi failed, but continuing..."
}

# 5. Set Python to unbuffered mode for better logging
export PYTHONUNBUFFERED=1

echo "GPU environment setup complete!"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
