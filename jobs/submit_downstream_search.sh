#!/bin/bash
#SBATCH --account=<your_slurm_account>
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --job-name=downstream_search
#SBATCH --output=logs/downstream_search/job_%A_%a.out
#SBATCH --error=logs/downstream_search/job_%A_%a.err
#SBATCH --array=0-99%20

# Downstream task hyperparameter search job submission
# Trains model and evaluates on test set automatically

# Usage:
#   sbatch jobs/submit_downstream_search.sh

set -e

# Create log directory
mkdir -p logs/downstream_search

# Load environment
source gpu_setup.sh

# Get config file for this array task
CONFIG_LIST="configs/downstream_search/config_list.txt"

if [ ! -f "$CONFIG_LIST" ]; then
    echo "Error: Config list not found: $CONFIG_LIST"
    echo "Please run: python scripts/generate_downstream_configs.py first"
    exit 1
fi

# Get total number of configs
TOTAL_CONFIGS=$(wc -l < "$CONFIG_LIST")

# Check if array task index is within range
if [ $SLURM_ARRAY_TASK_ID -ge $TOTAL_CONFIGS ]; then
    echo "Array task ID $SLURM_ARRAY_TASK_ID >= total configs $TOTAL_CONFIGS, skipping"
    exit 0
fi

# Get config for this task (1-indexed to 0-indexed)
CONFIG_FILE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CONFIG_LIST")

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Config: $CONFIG_FILE"
echo "=========================================="

# Train model
echo ""
echo "=========================================="
echo "TRAINING"
echo "=========================================="
python scripts/train_downstream.py --config "$CONFIG_FILE"

# Evaluate model
echo ""
echo "=========================================="
echo "EVALUATION"
echo "=========================================="
python scripts/evaluate_downstream.py --config "$CONFIG_FILE"

echo ""
echo "=========================================="
echo "DONE"
echo "=========================================="
