"""
Evaluator class for model evaluation.
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.utils.config import Config


class Evaluator:
    """
    Model evaluator for computing metrics and generating predictions.

    Features:
    - Test loss computation
    - Per-feature metrics (MSE, MAE)
    - Batch prediction with masking support
    - Automatic results saving
    """

    def __init__(self, model: keras.Model, config: Config, output_dir: Optional[Path] = None):
        """
        Initialize evaluator.

        Args:
            model: Trained Keras model
            config: Configuration object
            output_dir: Output directory (default: from config evaluation.output_dir or 'evaluations/')
        """
        self.model = model
        self.config = config

        # Setup output directory - place under runs/{config_name}/evaluations/
        if output_dir is None:
            # Use config name for consistent directory structure
            checkpoint_dir = getattr(config, 'checkpoint_dir', 'runs')
            base_run_dir = Path(checkpoint_dir) / config.name
            output_dir = base_run_dir / 'evaluations'

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Feature names
        self.feature_names = config.track_features

        print(f"Evaluator initialized")
        print(f"Output directory: {self.output_dir}")

    def evaluate(self, test_data: tf.data.Dataset) -> Dict:
        """
        Evaluate model on test data.

        Args:
            test_data: Test dataset

        Returns:
            Dictionary with evaluation metrics
        """
        print("\n" + "=" * 80)
        print("EVALUATION")
        print("=" * 80 + "\n")

        start_time = time.time()

        # Compute test loss
        print("Computing test loss...")
        test_loss = self._compute_test_loss(test_data)
        print(f"Test loss: {test_loss:.6f}")

        # Get predictions
        print("\nGenerating predictions...")
        predictions = self._predict(test_data)

        # Compute per-feature metrics
        print("\nComputing per-feature metrics...")
        metrics = self._compute_metrics(predictions)

        # Prepare results
        results = {
            'test_loss': float(test_loss),
            'metrics': metrics,
            'num_samples': predictions['num_samples'],
            'evaluation_time': time.time() - start_time
        }

        # Save results
        self._save_results(results)

        print(f"\n{'=' * 80}")
        print("EVALUATION COMPLETE")
        print("=" * 80)
        print(f"Time: {results['evaluation_time']:.1f}s")
        print(f"Results saved to: {self.output_dir}")

        return results, predictions

    def _compute_test_loss(self, test_data: tf.data.Dataset) -> float:
        """Compute average test loss."""
        losses = []
        for x, mask in test_data:
            output = self.model((x, mask), training=False)
            reconstructed = output['reconstruction']
            loss = self.model.compute_loss(x, reconstructed, mask)
            losses.append(float(loss))
        return np.mean(losses)

    def _predict(self, test_data: tf.data.Dataset) -> Dict:
        """
        Generate predictions for test data.

        Returns:
            Dictionary with inputs, outputs, masks
        """
        inputs_list = []
        outputs_list = []
        masks_list = []

        for x, mask in test_data:
            output = self.model((x, mask), training=False)
            reconstructed = output['reconstruction']

            inputs_list.append(x.numpy())
            outputs_list.append(reconstructed.numpy())
            masks_list.append(mask.numpy())

        # Concatenate all batches
        inputs = np.concatenate(inputs_list, axis=0)
        outputs = np.concatenate(outputs_list, axis=0)
        masks = np.concatenate(masks_list, axis=0)

        return {
            'inputs': inputs,            # (n_samples, max_tracks, n_features)
            'outputs': outputs,          # (n_samples, max_tracks, n_features)
            'masks': masks,              # (n_samples, max_tracks)
            'num_samples': len(inputs)
        }

    def _compute_metrics(self, predictions: Dict) -> Dict:
        """
        Compute per-feature metrics.

        Args:
            predictions: Dictionary with inputs, outputs, masks

        Returns:
            Dictionary with metrics for each feature
        """
        inputs = predictions['inputs']
        outputs = predictions['outputs']
        masks = predictions['masks']

        metrics = {}

        # Compute metrics for each feature
        for feat_idx, feat_name in enumerate(self.feature_names):
            # Extract feature values
            input_feat = inputs[:, :, feat_idx]   # (n_samples, max_tracks)
            output_feat = outputs[:, :, feat_idx]

            # Apply mask
            input_masked = input_feat[masks]      # (n_valid_tracks,)
            output_masked = output_feat[masks]

            # Compute metrics
            mse = np.mean((input_masked - output_masked) ** 2)
            mae = np.mean(np.abs(input_masked - output_masked))

            metrics[feat_name] = {
                'mse': float(mse),
                'mae': float(mae),
                'mean_input': float(np.mean(input_masked)),
                'std_input': float(np.std(input_masked)),
                'mean_output': float(np.mean(output_masked)),
                'std_output': float(np.std(output_masked))
            }

        return metrics

    def _save_results(self, results: Dict):
        """Save evaluation results to JSON."""
        results_path = self.output_dir / "evaluation_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {results_path}")
