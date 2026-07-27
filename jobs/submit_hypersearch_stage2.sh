#!/bin/bash
#SBATCH --job-name=hyper_s2
#SBATCH --account=<your_slurm_account>
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
#SBATCH --time=08:00:00
#SBATCH --array=0-95%40          # MODIFY THIS: N configs → use 0-(N-1)%40
                                 # For 'separate' mode: typically 18-30 configs
                                 # For 'mixed' mode: typically 30-60+ configs
#SBATCH --output=logs/hypersearch/stage2/job_%A_%a.out
#SBATCH --error=logs/hypersearch/stage2/job_%A_%a.err

# Print job information
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "=========================================="

cd "$(git rev-parse --show-toplevel 2>/dev/null || dirname "$0")"
source setup.sh

mkdir -p logs/hypersearch/stage2

echo "Loading site GPU modules (Perlmutter example -- edit for your cluster)..."
module load craype
module load cudatoolkit    # replace with your site's CUDA module; TensorFlow 2.13.x comes from the venv

# Set environment variables
export SLURM_CPU_BIND="cores"
export NUMEXPR_MAX_THREADS=128
export CUDA_VISIBLE_DEVICES=0
export TF_NUM_INTEROP_THREADS=8
export TF_NUM_INTRAOP_THREADS=16
export OMP_NUM_THREADS=16

# Verify GPU access
echo "Checking GPU access..."
nvidia-smi || {
    echo "WARNING: nvidia-smi failed, but continuing..."
}


# Get all config files (sorted for reproducibility)
CONFIGS=($(ls configs/hypersearch/stage2/*.yaml | sort))

# Get config for this array task
CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}

echo "=========================================="
echo "Config: $CONFIG"
echo "=========================================="

# Run training
echo "Starting training..."
export PYTHONUNBUFFERED=1
python scripts/train.py --config $CONFIG || {
    echo "ERROR: Training failed!"
    exit 1
}

echo "=========================================="
echo "Training complete!"
echo "End time: $(date)"
echo "=========================================="
