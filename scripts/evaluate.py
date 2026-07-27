#!/usr/bin/env python
"""
Evaluation script for trained models.

Usage:
    python scripts/evaluate.py --config configs/foundation/foundation_model.yaml --model runs/foundation_model_20231105_120000/best_model.keras
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

# Suppress TensorFlow info messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import Config
from src.models.autoencoder import build_model
from src.evaluation import Evaluator
from src.evaluation.plots import plot_feature_histograms, plot_track_comparison, plot_event_features


def load_test_data(data_dir: str, batch_size: int):
    """Load test dataset."""
    data_dir = Path(data_dir)
    test_path = data_dir / "test.npz"

    if not test_path.exists():
        raise FileNotFoundError(f"Test data not found: {test_path}")

    test_data = np.load(test_path)

    def create_dataset(data):
        # Keep the test set in HOST memory (not GPU): pin the pipeline to /cpu:0
        # so only batched inputs are streamed to the device during evaluation.
        tracks = data['tracks'].astype(np.float32, copy=False)
        masks = data['tracks_masks'].astype(bool, copy=False)
        with tf.device('/cpu:0'):
            dataset = tf.data.Dataset.from_tensor_slices((tracks, masks))
            dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return dataset

    test_dataset = create_dataset(test_data)
    num_samples = len(test_data['tracks'])

    return test_dataset, num_samples


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained model')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model (.keras file)')
    parser.add_argument('--output', type=str, help='Output directory (default: from config)')
    parser.add_argument('--batch-size', type=int, help='Batch size for evaluation (default: from config)')
    args = parser.parse_args()

    # Load config
    config = Config.from_yaml(args.config)

    # Set batch size
    batch_size = args.batch_size or getattr(config, 'batch_size', 512)

    print("=" * 80)
    print(f"Config: {config.name}")
    print("=" * 80)

    # Load test data
    print("\nLOADING TEST DATA")
    print("=" * 80)
    test_dataset, num_samples = load_test_data(config.output_dir, batch_size)
    print(f"Test samples: {num_samples:,}")
    print(f"Batch size: {batch_size}")

    # Load model
    print("\n" + "=" * 80)
    print("LOADING MODEL")
    print("=" * 80)
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"Loading model from: {model_path}")

    # Build model architecture first (dispatches on config.model_type)
    model = build_model(config)

    # Build model by running one forward pass
    for x, mask in test_dataset.take(1):
        _ = model((x, mask), training=False)
        break

    # Load weights
    model.load_weights(args.model)
    print("Model loaded successfully")
    print(model.get_model_info())

    # Initialize evaluator
    output_dir = args.output if args.output else None
    evaluator = Evaluator(model=model, config=config, output_dir=output_dir)

    # Run evaluation
    results, predictions = evaluator.evaluate(test_dataset)

    # Generate plots based on config
    print("\n" + "=" * 80)
    print("GENERATING PLOTS")
    print("=" * 80)

    eval_config = getattr(config, 'evaluation', {})
    if isinstance(eval_config, dict):
        plots_config = eval_config.get('plots', {})
    else:
        plots_config = getattr(eval_config, 'plots', {})

    # Feature histograms
    if plots_config.get('feature_histograms', {}).get('enabled', True):
        hist_config = plots_config.get('feature_histograms', {})
        plot_feature_histograms(
            predictions=predictions,
            feature_names=config.track_features,
            output_dir=evaluator.output_dir,
            bins=hist_config.get('bins', 100),
            alpha=hist_config.get('alpha', 0.6),
            features_to_plot=hist_config.get('features'),
            x_ranges=hist_config.get('x_ranges')
        )

    # Leading track
    if plots_config.get('leading_track', {}).get('enabled', True):
        lead_config = plots_config.get('leading_track', {})
        plot_track_comparison(
            predictions=predictions,
            feature_names=config.track_features,
            output_dir=evaluator.output_dir,
            track_selection="leading",
            bins=lead_config.get('bins', 100),
            alpha=lead_config.get('alpha', 0.6),
            features_to_plot=lead_config.get('features'),
            x_ranges=lead_config.get('x_ranges')
        )

    # Subleading track
    if plots_config.get('subleading_track', {}).get('enabled', True):
        sublead_config = plots_config.get('subleading_track', {})
        plot_track_comparison(
            predictions=predictions,
            feature_names=config.track_features,
            output_dir=evaluator.output_dir,
            track_selection="subleading",
            bins=sublead_config.get('bins', 100),
            alpha=sublead_config.get('alpha', 0.6),
            features_to_plot=sublead_config.get('features'),
            x_ranges=sublead_config.get('x_ranges')
        )

    # Event-level features
    if plots_config.get('event_features', {}).get('enabled', True):
        event_config = plots_config.get('event_features', {})
        plot_event_features(
            predictions=predictions,
            feature_names=config.track_features,
            output_dir=evaluator.output_dir,
            bins=event_config.get('bins', 100),
            alpha=event_config.get('alpha', 0.6),
            x_ranges=event_config.get('x_ranges')
        )

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print(f"\nAll results saved to: {evaluator.output_dir}")
    print(f"\nTest loss: {results['test_loss']:.6f}")
    print("\nPer-feature metrics:")
    for feat_name, metrics in results['metrics'].items():
        print(f"  {feat_name:12s} - MSE: {metrics['mse']:.6f}, MAE: {metrics['mae']:.6f}")


if __name__ == '__main__':
    main()
