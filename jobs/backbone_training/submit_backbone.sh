#!/bin/bash
#SBATCH --job-name=backbone
#SBATCH --account=<your_slurm_account>
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
#SBATCH --time=21:00:00
#SBATCH --array=0-3                # MODIFY THIS: size = (#LEARNING_RATES * SEEDS_PER_LR)
#SBATCH --output=logs/backbone_training/job_%A_%a.out
#SBATCH --error=logs/backbone_training/job_%A_%a.err

# ============================================================================
# Full-data foundation backbone training, one (learning rate, seed) per task.
#
# Run this AFTER the LR scan has narrowed the architecture and learning rate.
# Each array task trains ONE final backbone on the FULL training set, writing to
# runs/pretrain_scan/<OUTPUT_NAME>/. The array index maps to a (LR, seed) pair so
# you can hedge a couple of LRs with a few seeds each; afterwards pick the run
# with the lowest val_loss as the backbone.
#
# Default: LEARNING_RATES=(2e-4 3e-4) x SEEDS_PER_LR=2 -> array 0-3:
#   task 0 -> 2e-4 seed42   task 1 -> 2e-4 seed43
#   task 2 -> 3e-4 seed42   task 3 -> 3e-4 seed43
#
# Usage:  edit the CHOICES below, then:
#         sbatch jobs/backbone_training/submit_backbone.sh
# ============================================================================

# -------------------- CHOICES (edit after the scan) -------------------------
ARCHITECTURE="transformer_base"          # transformer_base | deep_encoder2
LEARNING_RATES=("2e-4" "3e-4")           # LRs to train; array index selects one
SEEDS_PER_LR=2                           # seeds per LR
BASE_SEED=42                             # first seed (then +1, +2, ...)
OUTPUT_NAME="transformer_base_final"     # runs/pretrain_scan/<OUTPUT_NAME>/
# NOTE: keep --array size == (#LEARNING_RATES * SEEDS_PER_LR).
# ----------------------------------------------------------------------------

# Map this array task to one (learning rate, seed) pair.
LEARNING_RATE="${LEARNING_RATES[$((SLURM_ARRAY_TASK_ID / SEEDS_PER_LR))]}"
SEED=$((BASE_SEED + SLURM_ARRAY_TASK_ID % SEEDS_PER_LR))

# Print job information
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Node: $SLURM_NODELIST"
echo "Architecture: $ARCHITECTURE | LR: $LEARNING_RATE | seed: $SEED"
echo "Start time: $(date)"
echo "=========================================="

cd "$(git rev-parse --show-toplevel 2>/dev/null || dirname "$0")"
source setup.sh

mkdir -p logs/backbone_training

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


# Run full-data backbone training for this seed (--train-fraction 1.0 = full set)
echo "=========================================="
echo "Training backbone: $ARCHITECTURE @ LR=$LEARNING_RATE seed=$SEED on FULL data"
echo "=========================================="
export PYTHONUNBUFFERED=1
python scripts/pretrain_scan/run.py \
    --architectures "$ARCHITECTURE" \
    --lrs "$LEARNING_RATE" \
    --n-seeds 1 \
    --base-seed "$SEED" \
    --num-gpus 1 \
    --train-fraction 1.0 \
    --output-name "$OUTPUT_NAME" || {
    echo "ERROR: Training failed!"
    exit 1
}

echo "=========================================="
echo "Backbone training complete (seed $SEED)!"
echo "Output: runs/pretrain_scan/$OUTPUT_NAME/"
echo "End time: $(date)"
echo "=========================================="
