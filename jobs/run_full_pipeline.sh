#!/bin/bash
#SBATCH --job-name=fm_full_pipeline
#SBATCH --account=<your_slurm_account>
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH -n 1
#SBATCH -c 32         # Required: NERSC gpu_shared_ss11 queue mandates 32 cores per GPU
#SBATCH --gpus-per-task=1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j/%x-%j.out
#SBATCH --error=logs/%x-%j/%x-%j.err


# Print job information
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"
echo "=========================================="


cd "$(git rev-parse --show-toplevel 2>/dev/null || dirname "$0")"
source setup.sh

mkdir -p logs

echo "Loading site GPU modules (Perlmutter example -- edit for your cluster)..."
module load craype
module load cudatoolkit    # replace with your site's CUDA module; TensorFlow 2.13.x comes from the venv

# Set environment variables
export SLURM_CPU_BIND="cores"
export NUMEXPR_MAX_THREADS=128
export CUDA_VISIBLE_DEVICES=0
# Utilize available cores while keeping GPU workload optimal
export TF_NUM_INTEROP_THREADS=8
export TF_NUM_INTRAOP_THREADS=16
export OMP_NUM_THREADS=16

# Verify GPU access
echo "Checking GPU access..."
nvidia-smi || {
    echo "WARNING: nvidia-smi failed, but continuing..."
}


# Verify environment
echo "Python version: $(python --version)"
echo "Python location: $(which python)"

# Test TensorFlow functionality
echo "Testing TensorFlow functionality..."
python -c "
import tensorflow as tf
print(f'TensorFlow version: {tf.__version__}')
print(f'GPU available: {tf.config.list_physical_devices(\"GPU\")}')
print(f'CUDA available: {tf.test.is_built_with_cuda()}')
" || {
    echo "WARNING: TensorFlow test failed, but continuing..."
}

# Configuration file
CONFIG_FILE="${1:-configs/foundation/foundation_model.yaml}"
echo "Using configuration: $CONFIG_FILE"

# ============================================================================
# STEP 1: Data Visualization (Recommended First)
# ============================================================================
echo ""
echo "=========================================="
echo "STEP 1: Visualizing Data Pipeline"
echo "Time: $(date)"
echo "=========================================="
python scripts/visualize_data.py --config "$CONFIG_FILE" || {
    echo "ERROR: Data visualization failed!"
    exit 1
}

# ============================================================================
# STEP 2: Prepare Training Data
# ============================================================================
echo ""
echo "=========================================="
echo "STEP 2: Preparing Training Data"
echo "Time: $(date)"
echo "=========================================="
python scripts/prepare_data.py --config "$CONFIG_FILE" || {
    echo "ERROR: Data preparation failed!"
    exit 1
}

# ============================================================================
# STEP 3: Verify Model Architecture (Optional)
# ============================================================================
echo ""
echo "=========================================="
echo "STEP 3: Verifying Model Architecture"
echo "Time: $(date)"
echo "=========================================="
python scripts/verify_model.py --config "$CONFIG_FILE" || {
    echo "WARNING: Model verification failed, but continuing..."
}

# ============================================================================
# STEP 4: Train Model
# ============================================================================
echo ""
echo "=========================================="
echo "STEP 4: Training Model"
echo "Time: $(date)"
echo "=========================================="
python scripts/train.py --config "$CONFIG_FILE" || {
    echo "ERROR: Training failed!"
    exit 1
}

# Extract config name from config file
CONFIG_NAME=$(python -c "import sys; sys.path.insert(0, '.'); from src.utils.config import Config; print(Config.from_yaml('$CONFIG_FILE').name)")
RUN_DIR="runs/${CONFIG_NAME}"

if [ ! -d "$RUN_DIR" ]; then
    echo "ERROR: Run directory not found: $RUN_DIR"
    exit 1
fi

echo "Run directory: $RUN_DIR"
MODEL_PATH="${RUN_DIR}/training/best_model.keras"

if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Best model not found at $MODEL_PATH"
    exit 1
fi

# ============================================================================
# STEP 5: Evaluate Model
# ============================================================================
echo ""
echo "=========================================="
echo "STEP 5: Evaluating Model"
echo "Time: $(date)"
echo "=========================================="
python scripts/evaluate.py --config "$CONFIG_FILE" --model "$MODEL_PATH" || {
    echo "ERROR: Evaluation failed!"
    exit 1
}

echo ""
echo "=========================================="
echo "Pipeline completed successfully!"
echo "End time: $(date)"
echo "=========================================="
echo "Results directory: $RUN_DIR"
echo "  - Config: $RUN_DIR/config.yaml"
echo "  - Plots: $RUN_DIR/plots/"
echo "  - Training: $RUN_DIR/training/"
echo "  - Model: $MODEL_PATH"
echo "  - Evaluation: $RUN_DIR/evaluations/"
echo "=========================================="
