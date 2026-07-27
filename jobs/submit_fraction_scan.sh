#!/bin/bash
#SBATCH --account=<your_slurm_account>
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus=4
#SBATCH --job-name=frac_scan
#SBATCH --output=logs/fraction_scan/%x_%j.out
#SBATCH --error=logs/fraction_scan/%x_%j.err

# ==============================================================================
# Downstream Task Training Data Fraction Scan
# ==============================================================================
# Trains 4 model types (fx, ft, fs, it) across different training data fractions
# with multiple random seeds for statistical validation.
#
# Usage:
#   sbatch jobs/submit_fraction_scan.sh
#   sbatch jobs/submit_fraction_scan.sh --export=FRACTIONS="1.0,0.5,0.1"
#   sbatch jobs/submit_fraction_scan.sh --export=N_SEEDS=5
# ==============================================================================

set -e

# ==============================================================================
# CONFIGURABLE PARAMETERS (modify these as needed)
# ==============================================================================

# Training data fractions to scan (as percentages, will be converted to decimals)
# Default: 0.5%, 1%, 10%, 30%, 50%, 80%, 100%
FRACTIONS="${FRACTIONS:-0.5,1,10,30,50,80,100}"

# Number of repetitions with different seeds
N_SEEDS="${N_SEEDS:-3}"

# Base seeds (will use BASE_SEED, BASE_SEED+1, BASE_SEED+2, ...)
BASE_SEED="${BASE_SEED:-42}"

# Output directory name (under runs/downstream_fraction_scan/)
OUTPUT_NAME="${OUTPUT_NAME:-sm_mc_classification}"

# Base config files for each model type
CONFIG_FX="configs/downstream/sm_mc_classification/downstream_classification_fx.yaml"
CONFIG_FT="configs/downstream/sm_mc_classification/downstream_classification_ft.yaml"
CONFIG_FS="configs/downstream/sm_mc_classification/downstream_classification_fs.yaml"
CONFIG_IT="configs/downstream/sm_mc_classification/downstream_classification_it.yaml"

# ==============================================================================
# SETUP
# ==============================================================================

echo "=========================================="
echo "Fraction Scan Job Started"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  Fractions: $FRACTIONS"
echo "  N_SEEDS: $N_SEEDS"
echo "  BASE_SEED: $BASE_SEED"
echo "  OUTPUT_NAME: $OUTPUT_NAME"
echo "=========================================="

# Create directories
mkdir -p logs/fraction_scan

# Base output directory
BASE_OUTPUT_DIR="runs/downstream_fraction_scan/${OUTPUT_NAME}"
mkdir -p "$BASE_OUTPUT_DIR"

# Results directory
RESULTS_DIR="results/downstream_fraction_scan/${OUTPUT_NAME}"
mkdir -p "$RESULTS_DIR"

# Load environment
cd "$(git rev-parse --show-toplevel 2>/dev/null || dirname "$0")"
source setup.sh

echo "Loading site GPU modules (Perlmutter example -- edit for your cluster)..."
module load craype
module load cudatoolkit    # replace with your site's CUDA module; TensorFlow 2.13.x comes from the venv

# Set common environment variables
export SLURM_CPU_BIND="cores"
export NUMEXPR_MAX_THREADS=128
export TF_NUM_INTEROP_THREADS=8
export TF_NUM_INTRAOP_THREADS=16
export OMP_NUM_THREADS=16
export PYTHONUNBUFFERED=1

# Verify GPU access
echo "Checking GPU access..."
nvidia-smi || echo "WARNING: nvidia-smi failed, but continuing..."

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

# Function to run training for a single model type on a specific GPU
run_model_training() {
    local MODEL_TYPE=$1      # fx, ft, fs, it
    local GPU_ID=$2          # 0, 1, 2, 3
    local BASE_CONFIG=$3     # Path to base config file

    echo ""
    echo "=========================================="
    echo "Starting $MODEL_TYPE on GPU $GPU_ID"
    echo "=========================================="

    # Create model output directory
    local MODEL_DIR="${BASE_OUTPUT_DIR}/${MODEL_TYPE}"
    mkdir -p "$MODEL_DIR"

    # Copy base config as template
    local TEMPLATE_CONFIG="${MODEL_DIR}/config_template.yaml"
    cp "$BASE_CONFIG" "$TEMPLATE_CONFIG"

    # Convert fractions string to array
    IFS=',' read -ra FRAC_ARRAY <<< "$FRACTIONS"

    # Loop through fractions
    for FRAC_PCT in "${FRAC_ARRAY[@]}"; do
        # Convert percentage to decimal (e.g., 50 -> 0.5, 1 -> 0.01)
        FRAC_DEC=$(echo "scale=6; $FRAC_PCT / 100" | bc)

        # Create fraction directory name (e.g., 100p, 50p, 10p, 1p, 0.5p)
        FRAC_NAME="${FRAC_PCT}p"
        local FRAC_DIR="${MODEL_DIR}/${FRAC_NAME}"
        mkdir -p "$FRAC_DIR"

        # Loop through seeds
        for ((i=0; i<N_SEEDS; i++)); do
            SEED=$((BASE_SEED + i))
            local SEED_DIR="${FRAC_DIR}/seed${SEED}"
            mkdir -p "$SEED_DIR"

            # Create run-specific config with descriptive filename
            # Use unique name to avoid being overwritten by trainer's _save_config()
            local CONFIG_FILENAME="run_config_${MODEL_TYPE}_${FRAC_NAME}_seed${SEED}.yaml"
            local RUN_CONFIG="${SEED_DIR}/${CONFIG_FILENAME}"
            cp "$TEMPLATE_CONFIG" "$RUN_CONFIG"

            # Compute the run name for this specific run
            local RUN_NAME="downstream_fraction_scan/${OUTPUT_NAME}/${MODEL_TYPE}/${FRAC_NAME}/seed${SEED}"

            # Modify config file using sed
            # 1. Update name field
            sed -i "s|^name:.*|name: ${RUN_NAME}|" "$RUN_CONFIG"

            # 2. Update train_data_fraction
            sed -i "s|^  train_data_fraction:.*|  train_data_fraction: ${FRAC_DEC}|" "$RUN_CONFIG"

            # 3. Update data.random_seed
            sed -i "s|^  random_seed: 42$|  random_seed: ${SEED}|" "$RUN_CONFIG"

            # 4. Update training.random_seed (appears after training: section)
            # Use a more specific pattern to target the training section
            sed -i "/^training:/,/^[a-z]/ s|^  random_seed:.*|  random_seed: ${SEED}|" "$RUN_CONFIG"

            echo ""
            echo "------------------------------------------"
            echo "[$MODEL_TYPE] Fraction: ${FRAC_PCT}%, Seed: $SEED"
            echo "Config: $RUN_CONFIG"
            echo "------------------------------------------"

            # Run training
            CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/train_downstream.py --config "$RUN_CONFIG" 2>&1 | \
                tee "${SEED_DIR}/train.log" || {
                echo "ERROR: Training failed for $MODEL_TYPE, $FRAC_NAME, seed$SEED"
                continue
            }

            # Run evaluation
            CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/evaluate_downstream.py --config "$RUN_CONFIG" 2>&1 | \
                tee "${SEED_DIR}/eval.log" || {
                echo "ERROR: Evaluation failed for $MODEL_TYPE, $FRAC_NAME, seed$SEED"
                continue
            }

            echo "[$MODEL_TYPE] Completed: ${FRAC_PCT}%, seed${SEED}"
        done
    done

    echo ""
    echo "=========================================="
    echo "Completed all runs for $MODEL_TYPE"
    echo "=========================================="
}

# ==============================================================================
# MAIN EXECUTION - Run 4 models in parallel on 4 GPUs
# ==============================================================================

echo ""
echo "=========================================="
echo "Starting parallel training on 4 GPUs"
echo "=========================================="

# Launch all 4 model trainings in parallel, each on a different GPU
run_model_training "fx" 0 "$CONFIG_FX" &
PID_FX=$!

run_model_training "ft" 1 "$CONFIG_FT" &
PID_FT=$!

run_model_training "fs" 2 "$CONFIG_FS" &
PID_FS=$!

run_model_training "it" 3 "$CONFIG_IT" &
PID_IT=$!

# Wait for all background processes to complete
echo ""
echo "Waiting for all model trainings to complete..."
echo "  fx (GPU 0): PID $PID_FX"
echo "  ft (GPU 1): PID $PID_FT"
echo "  fs (GPU 2): PID $PID_FS"
echo "  it (GPU 3): PID $PID_IT"

wait $PID_FX || echo "WARNING: fx training had errors"
wait $PID_FT || echo "WARNING: ft training had errors"
wait $PID_FS || echo "WARNING: fs training had errors"
wait $PID_IT || echo "WARNING: it training had errors"

echo ""
echo "=========================================="
echo "All model trainings completed"
echo "=========================================="

# ==============================================================================
# RESULTS AGGREGATION AND PLOTTING
# ==============================================================================

echo ""
echo "=========================================="
echo "Generating summary and plots"
echo "=========================================="

python scripts/fraction_scan/plot.py \
    --input-dir "$BASE_OUTPUT_DIR" \
    --output-dir "$RESULTS_DIR" \
    --fractions "$FRACTIONS" \
    --n-seeds "$N_SEEDS" \
    --base-seed "$BASE_SEED" || {
    echo "WARNING: Plot generation failed, but training results are saved"
}

echo ""
echo "=========================================="
echo "Fraction Scan Job Completed"
echo "End time: $(date)"
echo "=========================================="
echo ""
echo "Results saved to:"
echo "  Training outputs: $BASE_OUTPUT_DIR"
echo "  Summary & plots:  $RESULTS_DIR"
echo "=========================================="
