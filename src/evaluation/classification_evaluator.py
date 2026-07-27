"""
Evaluator for classification models with comprehensive metrics and visualizations.

Features:
- Per-class accuracy, precision, recall, F1
- Overall accuracy
- ROC curves (one-vs-rest for multi-class)
- Confusion matrix with visualization
- Test loss computation
"""

import json
from pathlib import Path
from typing import Dict, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix,
    precision_recall_fscore_support
)

from src.utils.config import Config
from src.models.downstream import ClassificationModel


class ClassificationEvaluator:
    """
    Evaluator for classification models.

    Computes metrics and generates visualizations:
    - Per-class metrics (accuracy, precision, recall, F1)
    - ROC curves (all classes on one plot)
    - Confusion matrix heatmap
    """

    def __init__(
        self,
        model: ClassificationModel,
        config: Config,
        output_dir: Optional[Path] = None,
        class_names: Optional[list] = None
    ):
        """
        Initialize evaluator.

        Args:
            model: Trained ClassificationModel
            config: Config object
            output_dir: Output directory (default: runs/{config_name}/evaluations)
            class_names: List of class names for plotting (default: Class 0, Class 1, ...)
        """
        self.model = model
        self.config = config

        # Setup output directory
        if output_dir is None:
            base_dir = Path(getattr(config, 'checkpoint_dir', 'runs')) / config.name
            # Read from config.eval_output_dir, fallback to 'evaluations'
            eval_output_subdir = getattr(config, 'eval_output_dir', 'evaluations')
            self.output_dir = base_dir / eval_output_subdir
        else:
            self.output_dir = output_dir

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Class names (for original model classes)
        if class_names is None:
            self.class_names = [f"Class {i}" for i in range(model.num_classes)]
        else:
            self.class_names = class_names

        # Number of original classes from model
        self.num_classes = model.num_classes

        # Class mapping for evaluation-time class remapping
        # Format: {'eval_class_name': [original_class_indices]}
        self.class_mapping = getattr(config, 'eval_class_mapping', None)

        if self.class_mapping:
            # Validate class mapping
            self._validate_class_mapping()
            self.eval_class_names = list(self.class_mapping.keys())
            self.num_eval_classes = len(self.eval_class_names)
            print(f"Class mapping enabled: {self.num_classes} → {self.num_eval_classes} classes")
        else:
            self.eval_class_names = self.class_names
            self.num_eval_classes = self.num_classes

        print(f"ClassificationEvaluator initialized")
        print(f"Output directory: {self.output_dir}")
        print(f"Number of model classes: {self.num_classes}")
        if self.class_mapping:
            print(f"Number of eval classes: {self.num_eval_classes}")

    def _validate_class_mapping(self):
        """Validate the class mapping configuration."""
        if not isinstance(self.class_mapping, dict):
            raise ValueError("class_mapping must be a dictionary")

        all_indices = []
        for eval_name, orig_indices in self.class_mapping.items():
            if not isinstance(orig_indices, list):
                raise ValueError(f"class_mapping['{eval_name}'] must be a list of indices")

            for idx in orig_indices:
                if not isinstance(idx, int):
                    raise ValueError(f"class_mapping['{eval_name}'] contains non-integer: {idx}")
                if idx < 0 or idx >= self.num_classes:
                    raise ValueError(
                        f"class_mapping['{eval_name}'] contains invalid index {idx} "
                        f"(valid range: 0-{self.num_classes-1})"
                    )
                if idx in all_indices:
                    raise ValueError(
                        f"class_mapping contains duplicate index {idx} "
                        f"(each original class can only be mapped once)"
                    )
                all_indices.append(idx)

    def _apply_class_mapping(
        self,
        y_true_onehot: np.ndarray,
        y_prob: np.ndarray,
        sample_weights: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
        """
        Remap original classes to evaluation classes and filter out unmapped samples.

        For ground truth: If any of the merged original classes is true, the eval class is true.
        For predictions: Sum probabilities of merged classes, then renormalize.

        IMPORTANT: Samples belonging to classes NOT in the mapping are FILTERED OUT.
        This ensures only relevant samples are used for evaluation.

        Args:
            y_true_onehot: One-hot encoded labels (n_samples, n_original_classes)
            y_prob: Predicted probabilities (n_samples, n_original_classes)
            sample_weights: Optional sample weights (n_samples,)

        Returns:
            Tuple of:
                y_true_mapped: One-hot encoded labels (n_filtered_samples, n_eval_classes)
                y_prob_mapped: Predicted probabilities (n_filtered_samples, n_eval_classes)
                y_true_classes_mapped: Class indices (n_filtered_samples,)
                y_pred_classes_mapped: Predicted class indices (n_filtered_samples,)
                sample_weights_filtered: Filtered sample weights (n_filtered_samples,) or None
                valid_mask: Boolean mask of valid samples (n_samples,) - for debugging
        """
        if self.class_mapping is None:
            # No remapping, use original
            y_true_classes = np.argmax(y_true_onehot, axis=-1)
            y_pred_classes = np.argmax(y_prob, axis=-1)
            return y_true_onehot, y_prob, y_true_classes, y_pred_classes, sample_weights, np.ones(len(y_true_onehot), dtype=bool)

        n_samples = y_true_onehot.shape[0]
        n_eval_classes = len(self.class_mapping)

        # Get original class indices for each sample
        y_true_orig_classes = np.argmax(y_true_onehot, axis=-1)

        # Build set of all original class indices that are mapped
        mapped_orig_indices = set()
        for orig_indices in self.class_mapping.values():
            mapped_orig_indices.update(orig_indices)

        # Create mask for samples whose original class is in the mapping
        valid_mask = np.array([idx in mapped_orig_indices for idx in y_true_orig_classes])
        n_valid = np.sum(valid_mask)

        print(f"  Class mapping: filtering samples...")
        print(f"    Original samples: {n_samples}")
        print(f"    Mapped class indices: {sorted(mapped_orig_indices)}")
        print(f"    Valid samples (in mapped classes): {n_valid}")
        print(f"    Filtered out samples: {n_samples - n_valid}")

        # Filter to only valid samples
        y_true_onehot_filtered = y_true_onehot[valid_mask]
        y_prob_filtered = y_prob[valid_mask]

        # Initialize mapped arrays for filtered samples
        y_true_mapped = np.zeros((n_valid, n_eval_classes), dtype=np.float32)
        y_prob_mapped = np.zeros((n_valid, n_eval_classes), dtype=np.float32)

        # Apply mapping to filtered samples
        for eval_idx, (eval_name, orig_indices) in enumerate(self.class_mapping.items()):
            # Map ground truth: if any original class is 1, eval class is 1
            y_true_mapped[:, eval_idx] = np.max(y_true_onehot_filtered[:, orig_indices], axis=1)

            # Map probabilities: sum probabilities of merged classes
            y_prob_mapped[:, eval_idx] = np.sum(y_prob_filtered[:, orig_indices], axis=1)

        # Renormalize probabilities to sum to 1
        prob_sum = y_prob_mapped.sum(axis=1, keepdims=True)
        # Avoid division by zero (shouldn't happen if probabilities are valid)
        prob_sum = np.maximum(prob_sum, 1e-10)
        y_prob_mapped = y_prob_mapped / prob_sum

        # Get class indices
        y_true_classes_mapped = np.argmax(y_true_mapped, axis=-1)
        y_pred_classes_mapped = np.argmax(y_prob_mapped, axis=-1)

        # Filter sample weights if provided
        sample_weights_filtered = sample_weights[valid_mask] if sample_weights is not None else None

        return y_true_mapped, y_prob_mapped, y_true_classes_mapped, y_pred_classes_mapped, sample_weights_filtered, valid_mask

    def evaluate(self, test_data: tf.data.Dataset) -> Tuple[Dict, Dict]:
        """
        Run full evaluation on a tf.data.Dataset.

        Collects predictions via model inference, then delegates to
        evaluate_from_arrays() for metrics and plots.
        """
        print(f"\n{'='*80}")
        print("EVALUATION")
        print(f"{'='*80}\n")

        # Collect predictions and ground truth
        all_labels, all_probabilities, all_losses, all_weights = [], [], [], []
        has_weights = False

        print("Running model on test data...")
        for batch_idx, batch in enumerate(test_data):
            if len(batch) == 4:
                x, mask, labels, weights = batch
                all_weights.append(weights.numpy())
                has_weights = True
            else:
                x, mask, labels = batch

            predictions = self.model((x, mask), training=False)
            loss = self.model.compute_loss(predictions, labels, mask=None)

            all_labels.append(labels.numpy())
            all_probabilities.append(predictions['probabilities'].numpy())
            all_losses.append(float(loss))

            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {batch_idx + 1} batches...", end='\r')

        print(" " * 80)  # Clear line

        y_true = np.concatenate(all_labels, axis=0)
        y_prob = np.concatenate(all_probabilities, axis=0)
        avg_test_loss = np.mean(all_losses)
        sample_weights = np.concatenate(all_weights, axis=0) if has_weights else None

        return self.evaluate_from_arrays(y_true, y_prob, sample_weights, avg_test_loss)

    def evaluate_from_arrays(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
        mean_loss: float = 0.0,
    ) -> Tuple[Dict, Dict]:
        """
        Run evaluation from pre-computed arrays (no model inference).

        Reusable by MultiTaskEvaluator for classification evaluation.

        Args:
            y_true: One-hot encoded labels (n_samples, n_classes)
            y_prob: Predicted probabilities (n_samples, n_classes)
            sample_weights: Optional sample weights (n_samples,)
            mean_loss: Pre-computed mean test loss
        """
        if sample_weights is not None:
            print(f"Using MC event weights (min={sample_weights.min():.2e}, max={sample_weights.max():.2e})")

        # Apply class mapping if configured
        y_true_eval, y_prob_eval, y_true_classes, y_pred_classes, sample_weights_filtered, valid_mask = self._apply_class_mapping(
            y_true, y_prob, sample_weights
        )

        if self.class_mapping:
            print(f"Applied class mapping: {self.num_classes} → {self.num_eval_classes} classes")
            sample_weights = sample_weights_filtered

        # Compute metrics
        print("Computing metrics...")
        results = self._compute_metrics(y_true_eval, y_true_classes, y_prob_eval, y_pred_classes, mean_loss, sample_weights)

        # Save results + plots
        self._save_results(results)
        print("Generating plots...")
        self._plot_roc_curves(y_true_eval, y_prob_eval, sample_weights)
        self._plot_ovo_roc_curves(y_true_eval, y_prob_eval, sample_weights)
        self._plot_confusion_matrix(y_true_classes, y_pred_classes, sample_weights)

        # Print summary
        print(f"\n{'='*80}")
        print("EVALUATION COMPLETE")
        print(f"{'='*80}")
        print(f"Test Loss: {results['test_loss']:.6f}")
        if results['has_weights']:
            print(f"\nWeighted Metrics (Physics-correct for SM MC):")
            print(f"  Accuracy:  {results['overall_accuracy_weighted']:.4f}")
            print(f"  Precision: {results['macro_precision_weighted']:.4f}")
            print(f"  Recall:    {results['macro_recall_weighted']:.4f}")
            print(f"  F1 Score:  {results['macro_f1_weighted']:.4f}")
            print(f"\nUnweighted Metrics (Model Behavior):")
            print(f"  Accuracy:  {results['overall_accuracy_unweighted']:.4f}")
            print(f"  Precision: {results['macro_precision_unweighted']:.4f}")
            print(f"  Recall:    {results['macro_recall_unweighted']:.4f}")
            print(f"  F1 Score:  {results['macro_f1_unweighted']:.4f}")
        else:
            print(f"Test Accuracy:  {results['overall_accuracy_unweighted']:.4f}")
            print(f"Test Precision: {results['macro_precision_unweighted']:.4f}")
            print(f"Test Recall:    {results['macro_recall_unweighted']:.4f}")
            print(f"Test F1 Score:  {results['macro_f1_unweighted']:.4f}")
        print(f"\nResults saved to: {self.output_dir}")

        predictions_dict = {
            'labels': y_true_eval,
            'probabilities': y_prob_eval,
            'predicted_classes': y_pred_classes,
            'true_classes': y_true_classes,
            'num_samples': len(y_true_eval),
            'labels_original': y_true,
            'probabilities_original': y_prob,
            'valid_mask': valid_mask if self.class_mapping else None
        }

        return results, predictions_dict

    def _compute_metrics(
        self,
        y_true_onehot: np.ndarray,
        y_true_classes: np.ndarray,
        y_prob: np.ndarray,
        y_pred_classes: np.ndarray,
        test_loss: float,
        sample_weights: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Compute comprehensive classification metrics with optional MC weights.

        Args:
            y_true_onehot: One-hot encoded labels (n_samples, n_classes)
            y_true_classes: Class indices (n_samples,)
            y_prob: Predicted probabilities (n_samples, n_classes)
            y_pred_classes: Predicted class indices (n_samples,)
            test_loss: Average test loss
            sample_weights: Optional MC event weights (n_samples,)

        Returns:
            Dictionary with all metrics
        """
        # Use eval classes (may be different from model classes if mapping is applied)
        num_classes = self.num_eval_classes
        class_names = self.eval_class_names
        n_samples = len(y_true_classes)

        # Overall accuracy (always compute both weighted and unweighted)
        overall_accuracy_unweighted = np.mean(y_true_classes == y_pred_classes)

        if sample_weights is not None:
            correct = (y_true_classes == y_pred_classes).astype(float)
            overall_accuracy_weighted = np.sum(correct * sample_weights) / np.sum(sample_weights)
        else:
            overall_accuracy_weighted = overall_accuracy_unweighted

        # Per-class counts and accuracy (weighted if weights provided)
        class_counts = {}
        class_correct = {}
        class_accuracy = {}

        for i in range(num_classes):
            mask = (y_true_classes == i)

            if sample_weights is not None:
                count = np.sum(sample_weights[mask])
                correct_mask = (y_true_classes == i) & (y_pred_classes == i)
                correct = np.sum(sample_weights[correct_mask])
                class_counts[class_names[i]] = float(count)
                class_correct[class_names[i]] = float(correct)
            else:
                count = np.sum(mask)
                correct = np.sum((y_true_classes == i) & (y_pred_classes == i))
                class_counts[class_names[i]] = int(count)
                class_correct[class_names[i]] = int(correct)

            class_accuracy[class_names[i]] = float(correct / count if count > 0 else 0.0)

        # Per-class precision, recall, F1 (compute both weighted and unweighted)
        all_labels = list(range(num_classes))
        precision_unwt, recall_unwt, f1_unwt, support_unwt = precision_recall_fscore_support(
            y_true_classes, y_pred_classes, average=None, zero_division=0, labels=all_labels
        )

        if sample_weights is not None:
            precision_wt, recall_wt, f1_wt, support_wt = precision_recall_fscore_support(
                y_true_classes, y_pred_classes, average=None, zero_division=0,
                sample_weight=sample_weights, labels=all_labels
            )
        else:
            precision_wt, recall_wt, f1_wt, support_wt = precision_unwt, recall_unwt, f1_unwt, support_unwt

        class_metrics = {}
        for i in range(num_classes):
            # For weighted metrics, store both counts
            metrics_dict = {
                'accuracy': class_accuracy[class_names[i]],
                'precision_weighted': float(precision_wt[i]),
                'recall_weighted': float(recall_wt[i]),
                'f1_weighted': float(f1_wt[i]),
                'precision_unweighted': float(precision_unwt[i]),
                'recall_unweighted': float(recall_unwt[i]),
                'f1_unweighted': float(f1_unwt[i])
            }

            # Add count and correct (format depends on whether we have weights)
            if sample_weights is not None:
                metrics_dict['count_samples'] = int(support_unwt[i])  # Actual number of samples
                metrics_dict['count_weighted'] = float(support_wt[i])  # Sum of weights
                metrics_dict['correct'] = class_correct[class_names[i]]  # Weighted correct
            else:
                metrics_dict['count'] = int(support_unwt[i])
                metrics_dict['correct'] = class_correct[class_names[i]]

            class_metrics[class_names[i]] = metrics_dict

        # Macro-averaged metrics (both versions)
        macro_precision_weighted = float(np.mean(precision_wt))
        macro_recall_weighted = float(np.mean(recall_wt))
        macro_f1_weighted = float(np.mean(f1_wt))
        macro_precision_unweighted = float(np.mean(precision_unwt))
        macro_recall_unweighted = float(np.mean(recall_unwt))
        macro_f1_unweighted = float(np.mean(f1_unwt))

        # ROC AUC per class (one-vs-rest) — always compute both weighted and unweighted
        def _compute_roc_auc(weights):
            result = {}
            for i in range(num_classes):
                fpr, tpr, _ = roc_curve(
                    y_true_onehot[:, i],
                    y_prob[:, i],
                    sample_weight=weights
                )
                try:
                    result[class_names[i]] = float(auc(fpr, tpr))
                except ValueError as e:
                    tag = 'weighted' if weights is not None else 'unweighted'
                    print(f"  Warning: Could not compute {tag} ROC AUC for class '{class_names[i]}': {e}")
                    result[class_names[i]] = None
            return result

        roc_auc_unweighted = _compute_roc_auc(None)
        roc_auc_weighted = _compute_roc_auc(sample_weights) if sample_weights is not None else None

        # Compile results
        results = {
            'test_loss': float(test_loss),
            'num_samples': int(n_samples),
            'num_classes': int(num_classes),
            'has_weights': sample_weights is not None,
            # Weighted metrics (physics-correct for SM MC)
            'overall_accuracy_weighted': float(overall_accuracy_weighted),
            'macro_precision_weighted': macro_precision_weighted,
            'macro_recall_weighted': macro_recall_weighted,
            'macro_f1_weighted': macro_f1_weighted,
            # Unweighted metrics (model behavior)
            'overall_accuracy_unweighted': float(overall_accuracy_unweighted),
            'macro_precision_unweighted': macro_precision_unweighted,
            'macro_recall_unweighted': macro_recall_unweighted,
            'macro_f1_unweighted': macro_f1_unweighted,
            'per_class_metrics': class_metrics,
            'roc_auc': roc_auc_unweighted,           # unweighted (always present)
            'roc_auc_weighted': roc_auc_weighted,    # weighted (None if no weights)
        }

        return results

    def _save_results(self, results: Dict):
        """Save evaluation results to JSON."""
        results_path = self.output_dir / 'evaluation_results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)

        # Also save a human-readable summary
        summary_path = self.output_dir / 'evaluation_summary.txt'
        with open(summary_path, 'w') as f:
            f.write("CLASSIFICATION EVALUATION SUMMARY\n")
            f.write(f"{'='*80}\n\n")

            f.write(f"Test Loss: {results['test_loss']:.6f}\n")
            f.write(f"Test Samples: {results['num_samples']}\n")
            f.write(f"Number of Classes: {results['num_classes']}\n")
            f.write(f"MC Weights: {'Yes' if results['has_weights'] else 'No'}\n\n")

            if results['has_weights']:
                f.write(f"{'='*80}\n")
                f.write("WEIGHTED METRICS (Physics-correct for SM MC)\n")
                f.write(f"{'='*80}\n")
                f.write(f"Overall Accuracy: {results['overall_accuracy_weighted']:.4f}\n")
                f.write(f"Macro Precision:  {results['macro_precision_weighted']:.4f}\n")
                f.write(f"Macro Recall:     {results['macro_recall_weighted']:.4f}\n")
                f.write(f"Macro F1:         {results['macro_f1_weighted']:.4f}\n\n")

                f.write(f"{'='*80}\n")
                f.write("UNWEIGHTED METRICS (Model Behavior)\n")
                f.write(f"{'='*80}\n")
                f.write(f"Overall Accuracy: {results['overall_accuracy_unweighted']:.4f}\n")
                f.write(f"Macro Precision:  {results['macro_precision_unweighted']:.4f}\n")
                f.write(f"Macro Recall:     {results['macro_recall_unweighted']:.4f}\n")
                f.write(f"Macro F1:         {results['macro_f1_unweighted']:.4f}\n\n")
            else:
                f.write(f"Overall Accuracy: {results['overall_accuracy_unweighted']:.4f}\n")
                f.write(f"Macro Precision:  {results['macro_precision_unweighted']:.4f}\n")
                f.write(f"Macro Recall:     {results['macro_recall_unweighted']:.4f}\n")
                f.write(f"Macro F1:         {results['macro_f1_unweighted']:.4f}\n\n")

            f.write(f"{'='*80}\n")
            f.write("PER-CLASS METRICS\n")
            f.write(f"{'='*80}\n\n")

            for class_name, metrics in results['per_class_metrics'].items():
                f.write(f"{class_name}:\n")

                # Handle count display (different for weighted vs unweighted)
                if results['has_weights']:
                    f.write(f"  Samples: {metrics['count_samples']}\n")
                    f.write(f"  Weighted Count: {metrics['count_weighted']:.2f}\n")
                    f.write(f"  Weighted Correct: {metrics['correct']:.2f}\n")
                else:
                    f.write(f"  Count: {metrics['count']}\n")
                    f.write(f"  Correct: {metrics['correct']}\n")

                f.write(f"  Accuracy: {metrics['accuracy']:.4f}\n")
                if results['has_weights']:
                    f.write(f"  Precision (weighted):   {metrics['precision_weighted']:.4f}\n")
                    f.write(f"  Recall (weighted):      {metrics['recall_weighted']:.4f}\n")
                    f.write(f"  F1 (weighted):          {metrics['f1_weighted']:.4f}\n")
                    f.write(f"  Precision (unweighted): {metrics['precision_unweighted']:.4f}\n")
                    f.write(f"  Recall (unweighted):    {metrics['recall_unweighted']:.4f}\n")
                    f.write(f"  F1 (unweighted):        {metrics['f1_unweighted']:.4f}\n")
                else:
                    f.write(f"  Precision: {metrics['precision_unweighted']:.4f}\n")
                    f.write(f"  Recall:    {metrics['recall_unweighted']:.4f}\n")
                    f.write(f"  F1 Score:  {metrics['f1_unweighted']:.4f}\n")

                # Handle ROC AUC — always show unweighted; show weighted if available
                roc_auc_unwt = results['roc_auc'].get(class_name)
                roc_auc_wt = (results.get('roc_auc_weighted') or {}).get(class_name)
                if roc_auc_unwt is not None:
                    f.write(f"  ROC AUC (unweighted): {roc_auc_unwt:.4f}\n")
                else:
                    f.write(f"  ROC AUC (unweighted): N/A\n")
                if roc_auc_wt is not None:
                    f.write(f"  ROC AUC (weighted):   {roc_auc_wt:.4f}\n\n")
                elif results['has_weights']:
                    f.write(f"  ROC AUC (weighted):   N/A\n\n")
                else:
                    f.write(f"\n")

    def _plot_roc_curves(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        sample_weights: Optional[np.ndarray] = None
    ):
        """
        Plot ROC curves for all classes. Always produces two files:
          - roc_curves.png:          unweighted (always)
          - roc_curves_weighted.png: weighted   (only when sample_weights provided)

        Args:
            y_true: One-hot encoded labels (n_samples, n_classes)
            y_prob: Predicted probabilities (n_samples, n_classes)
            sample_weights: Optional MC event weights (n_samples,)
        """
        num_classes = self.num_eval_classes
        class_names = self.eval_class_names

        def _make_roc_plot(weights, filename, title_suffix):
            fig, ax = plt.subplots(figsize=(10, 8))
            for i in range(num_classes):
                fpr, tpr, _ = roc_curve(
                    y_true[:, i],
                    y_prob[:, i],
                    sample_weight=weights
                )
                try:
                    roc_auc_val = auc(fpr, tpr)
                    label = f'{class_names[i]} (AUC = {roc_auc_val:.3f})'
                except ValueError:
                    label = f'{class_names[i]} (AUC = N/A)'
                ax.plot(fpr, tpr, label=label, linewidth=2, alpha=0.8)

            ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random')
            ax.set_xlabel('False Positive Rate', fontsize=12)
            ax.set_ylabel('True Positive Rate', fontsize=12)
            ax.set_title(f'ROC Curves (One-vs-Rest){title_suffix}', fontsize=14, fontweight='bold')
            ax.legend(fontsize=10, loc='lower right')
            ax.grid(True, alpha=0.3)
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            plt.tight_layout()
            plt.savefig(self.output_dir / filename, dpi=150, bbox_inches='tight')
            plt.close()

        # Always plot unweighted version
        _make_roc_plot(None, 'roc_curves.png', '')

        # Plot weighted version only when weights are available
        if sample_weights is not None:
            _make_roc_plot(sample_weights, 'roc_curves_weighted.png', ' [Weighted]')

    def _plot_ovo_roc_curves(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        sample_weights: Optional[np.ndarray] = None
    ):
        """
        Plot one-vs-one ROC curves for specified class pairs, masking out unwanted classes.

        Configured via evaluation.ovo_roc_curves in the downstream config:
            ovo_roc_curves:
              - pos_class: 1          # index of positive class
                neg_class: 0          # index of negative class
                exclude_classes: [2]  # classes to mask out (e.g. "no jet")
                name: "b-jet vs non-b"  # optional plot label and filename

        Produces:
          - roc_ovo_{safe_name}.png          (unweighted)
          - roc_ovo_{safe_name}_weighted.png (only when sample_weights provided)
        """
        ovo_configs = getattr(self.config, 'eval_ovo_roc_curves', None)
        if not ovo_configs:
            return

        y_true_classes = np.argmax(y_true, axis=-1)

        for ovo_cfg in ovo_configs:
            pos_cls = ovo_cfg['pos_class']
            neg_cls = ovo_cfg['neg_class']
            name = ovo_cfg.get('name', f'class{pos_cls}_vs_class{neg_cls}')
            safe_name = name.replace(' ', '_').replace('/', 'vs').replace('+', 'plus')

            # Keep only pos and neg class samples (exclude everything else, e.g. "no jet")
            mask = np.isin(y_true_classes, [pos_cls, neg_cls])
            n_kept = mask.sum()
            n_total = len(mask)
            print(f"  OvO ROC '{name}': {n_kept}/{n_total} events kept "
                  f"(excluded {n_total - n_kept} 'no-jet' or other events)")

            y_bin = (y_true_classes[mask] == pos_cls).astype(int)
            scores = y_prob[mask, pos_cls]  # discriminant: P(pos_class)
            w_filt = sample_weights[mask] if sample_weights is not None else None

            pos_name = self.eval_class_names[pos_cls] if pos_cls < len(self.eval_class_names) else f'Class {pos_cls}'
            neg_name = self.eval_class_names[neg_cls] if neg_cls < len(self.eval_class_names) else f'Class {neg_cls}'

            def _make_plot(weights, filename, title_suffix):
                fpr, tpr, _ = roc_curve(y_bin, scores, sample_weight=weights)
                try:
                    roc_auc_val = auc(fpr, tpr)
                    auc_label = f'AUC = {roc_auc_val:.3f}'
                except ValueError:
                    auc_label = 'AUC = N/A'

                fig, ax = plt.subplots(figsize=(8, 7))
                ax.plot(fpr, tpr, linewidth=2, color='steelblue',
                        label=f'{name} ({auc_label})')
                ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random')
                ax.set_xlabel(f'False Positive Rate  ({neg_name} misclassified as {pos_name})', fontsize=11)
                ax.set_ylabel(f'True Positive Rate  ({pos_name} efficiency)', fontsize=11)
                ax.set_title(f'ROC Curve: {name}{title_suffix}', fontsize=13, fontweight='bold')
                ax.legend(fontsize=11, loc='lower right')
                ax.grid(True, alpha=0.3)
                ax.set_xlim([0.0, 1.0])
                ax.set_ylim([0.0, 1.05])
                plt.tight_layout()
                plt.savefig(self.output_dir / filename, dpi=150, bbox_inches='tight')
                plt.close()

            _make_plot(None, f'roc_ovo_{safe_name}.png', '')
            if sample_weights is not None:
                _make_plot(w_filt, f'roc_ovo_{safe_name}_weighted.png', ' [Weighted]')

    def _plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
        class_names: Optional[list] = None
    ):
        """
        Plot confusion matrix heatmap(s).

        Generates two plots when weights are available:
        - confusion_matrix.png: Unweighted (always generated)
        - confusion_matrix_weighted.png: Weighted (only when sample_weights provided)

        Args:
            y_true: True class indices (n_samples,)
            y_pred: Predicted class indices (n_samples,)
            sample_weights: Optional MC event weights (n_samples,)
            class_names: Optional class names for labels (default: self.class_names or self.eval_class_names)
        """
        # Use provided class names or fall back to instance attributes
        if class_names is None:
            class_names = getattr(self, 'eval_class_names', self.class_names)

        # Plot 1: Unweighted confusion matrix (always)
        self._plot_single_confusion_matrix(
            y_true, y_pred,
            weights=None,
            class_names=class_names,
            filename='confusion_matrix.png',
            title_suffix=''
        )

        # Plot 2: Weighted confusion matrix (only if weights available)
        if sample_weights is not None:
            self._plot_single_confusion_matrix(
                y_true, y_pred,
                weights=sample_weights,
                class_names=class_names,
                filename='confusion_matrix_weighted.png',
                title_suffix=' (Weighted)'
            )

    def _plot_single_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        weights: Optional[np.ndarray],
        class_names: list,
        filename: str,
        title_suffix: str
    ):
        """
        Plot a single confusion matrix heatmap.

        Automatically adapts visualization based on number of classes:
        - Auto-scales figure size and font sizes
        - Hides text annotations when num_classes > show_text_threshold (default: 15)
        - Configurable via evaluation.plots.confusion_matrix.show_text and show_text_threshold

        Args:
            y_true: True class indices (n_samples,)
            y_pred: Predicted class indices (n_samples,)
            weights: Optional sample weights (n_samples,)
            class_names: List of class names for labels
            filename: Output filename
            title_suffix: Suffix to add to plot titles (e.g., ' (Weighted)')
        """
        # Compute confusion matrix (with optional weights)
        # Pass labels to ensure correct shape when not all classes are present
        cm = confusion_matrix(y_true, y_pred, sample_weight=weights,
                              labels=list(range(len(class_names))))

        # Save raw confusion matrix for future analysis
        npy_filename = 'confusion_matrix_raw_weighted.npy' if weights is not None else 'confusion_matrix_raw.npy'
        np.save(self.output_dir / npy_filename, cm)

        # Normalize to percentages
        cm_normalized = cm.astype('float') / cm.sum(axis=1, keepdims=True)

        num_classes = len(class_names)

        # Get config parameters for confusion matrix plotting
        show_text = getattr(self.config, 'confusion_matrix_show_text', 'auto')
        show_text_threshold = getattr(self.config, 'confusion_matrix_show_text_threshold', 15)
        label_fontsize = getattr(self.config, 'confusion_matrix_label_fontsize', None)

        # Auto-decide whether to show text based on threshold
        if show_text == 'auto':
            show_text_annotations = num_classes <= show_text_threshold
        else:
            show_text_annotations = show_text

        # Auto-scale figure size based on number of classes
        # Base size for small matrices (up to 10 classes): 16x7
        # Scale up for larger matrices
        if num_classes <= 10:
            fig_width = 16
            fig_height = 7
        else:
            # Scale: 0.7 inches per class for width (split between 2 subplots)
            # 0.5 inches per class for height
            fig_width = max(16, num_classes * 0.7 * 2)
            fig_height = max(7, num_classes * 0.5)

        # Create figure with two subplots: raw counts and normalized
        fig, axes = plt.subplots(1, 2, figsize=(fig_width, fig_height))

        # Auto-scale font sizes based on number of classes
        if label_fontsize is None:
            # Adaptive font size for text annotations
            if num_classes <= 10:
                text_fontsize = 10
                tick_fontsize = 10
                label_fontsize = 12
                title_fontsize = 14
            elif num_classes <= 15:
                text_fontsize = 8
                tick_fontsize = 8
                label_fontsize = 10
                title_fontsize = 12
            elif num_classes <= 25:
                text_fontsize = 6
                tick_fontsize = 7
                label_fontsize = 9
                title_fontsize = 11
            else:
                text_fontsize = 5
                tick_fontsize = 6
                label_fontsize = 8
                title_fontsize = 10
        else:
            # Use custom font sizes (scale other fonts proportionally)
            text_fontsize = label_fontsize * 0.8
            tick_fontsize = label_fontsize * 0.8
            title_fontsize = label_fontsize * 1.2

        # Plot 1: Raw counts
        im1 = axes[0].imshow(cm, interpolation='nearest', cmap='Blues')
        axes[0].set_title(f'Confusion Matrix (Counts){title_suffix}', fontsize=title_fontsize, fontweight='bold')
        axes[0].set_xlabel('Predicted Label', fontsize=label_fontsize)
        axes[0].set_ylabel('True Label', fontsize=label_fontsize)

        # Add colorbar
        cbar1 = plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
        cbar1.set_label('Count', fontsize=label_fontsize * 0.8)
        cbar1.ax.tick_params(labelsize=tick_fontsize * 0.8)

        # Set tick labels
        axes[0].set_xticks(np.arange(num_classes))
        axes[0].set_yticks(np.arange(num_classes))
        axes[0].set_xticklabels(class_names, rotation=45, ha='right', fontsize=tick_fontsize)
        axes[0].set_yticklabels(class_names, fontsize=tick_fontsize)

        # Add text annotations (if enabled)
        if show_text_annotations:
            for i in range(num_classes):
                for j in range(num_classes):
                    # Format large numbers with commas for readability
                    count_text = f'{cm[i, j]:,}' if cm[i, j] >= 1000 else f'{cm[i, j]}'
                    axes[0].text(j, i, count_text,
                                ha="center", va="center",
                                color="white" if cm[i, j] > cm.max() / 2 else "black",
                                fontsize=text_fontsize,
                                weight='bold' if i == j else 'normal')

        # Plot 2: Normalized percentages
        im2 = axes[1].imshow(cm_normalized, interpolation='nearest', cmap='Blues', vmin=0, vmax=1)
        axes[1].set_title(f'Confusion Matrix (Normalized){title_suffix}', fontsize=title_fontsize, fontweight='bold')
        axes[1].set_xlabel('Predicted Label', fontsize=label_fontsize)
        axes[1].set_ylabel('True Label', fontsize=label_fontsize)

        # Add colorbar
        cbar2 = plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
        cbar2.set_label('Percentage', fontsize=label_fontsize * 0.8)
        cbar2.ax.tick_params(labelsize=tick_fontsize * 0.8)

        # Set tick labels
        axes[1].set_xticks(np.arange(num_classes))
        axes[1].set_yticks(np.arange(num_classes))
        axes[1].set_xticklabels(class_names, rotation=45, ha='right', fontsize=tick_fontsize)
        axes[1].set_yticklabels(class_names, fontsize=tick_fontsize)

        # Add text annotations (if enabled)
        if show_text_annotations:
            for i in range(num_classes):
                for j in range(num_classes):
                    # Only show percentage for significant values (>0.5%)
                    if cm_normalized[i, j] >= 0.005:
                        axes[1].text(j, i, f'{cm_normalized[i, j]:.1%}',
                                    ha="center", va="center",
                                    color="white" if cm_normalized[i, j] > 0.5 else "black",
                                    fontsize=text_fontsize,
                                    weight='bold' if i == j else 'normal')

        plt.tight_layout()

        # Use higher DPI for larger matrices to maintain clarity
        dpi = 200 if num_classes > 15 else 150
        plt.savefig(self.output_dir / filename, dpi=dpi, bbox_inches='tight')
        plt.close()

        # Print helpful message if text was auto-hidden
        if not show_text_annotations and show_text == 'auto':
            print(f"  Note: Text annotations hidden in {filename} (num_classes={num_classes} > threshold={show_text_threshold})")
            print(f"       Use confusion_matrix_show_text: true in config to force display")
