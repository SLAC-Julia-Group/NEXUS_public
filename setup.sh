#!/bin/bash
# Setup script for NEXUS_v1 project
# Usage: source setup.sh

# Activate the uv-managed virtual environment
source .venv/bin/activate

# Add current directory to PYTHONPATH for module imports
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

echo "✓ NEXUS_v1 environment activated"
echo "  Python: $(python --version)"
echo "  Working directory: $(pwd)"
echo ""
echo "Quick start:"
echo "  Visualize:  python scripts/visualize_data.py --config configs/foundation/foundation_model.yaml"
echo "  Train:      python scripts/train.py --config configs/foundation/foundation_model.yaml"
echo "  Evaluate:   python scripts/evaluate.py --config configs/foundation/foundation_model.yaml --model runs/foundation_model/training/best_model.keras"
