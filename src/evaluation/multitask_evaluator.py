"""
Evaluator for multi-task models (regression + classification).

Delegates to RegressionEvaluator (per-target) and ClassificationEvaluator
for full metrics, plots, and reports — no duplicated evaluation logic.
"""

import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from typing import Dict, Optional, Tuple

from src.evaluation.regression_evaluator import RegressionEvaluator
from src.evaluation.classification_evaluator import ClassificationEvaluator


class MultiTaskEvaluator:
    """
    Evaluator for MultiTaskModel.

    Single inference pass, then delegates per-target regression to
    RegressionEvaluator and classification to ClassificationEvaluator.
    """

    def __init__(self, model, config, output_dir: Optional[Path] = None):
        self.model = model
        self.config = config

        if output_dir is not None:
            self.output_dir = Path(output_dir)
        else:
            self.output_dir = (
                Path(getattr(config, 'checkpoint_dir', 'runs'))
                / config.name / 'evaluations'
            )
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.regression_target_keys = config.regression_target_keys
        self.classification_label_key = config.classification_label_key
        self.class_names = getattr(config, 'eval_class_names', None)

        # Per-target preprocessing info (for inverse transform)
        self.target_preprocessing = {}
        target_preproc_list = getattr(config, 'target_preprocessing', None)
        if target_preproc_list:
            if isinstance(target_preproc_list, dict):
                self.target_preprocessing = target_preproc_list
            elif isinstance(target_preproc_list, list):
                for tp in target_preproc_list:
                    self.target_preprocessing[tp['key']] = {
                        'method': tp['method'],
                        'params': tp.get('params', {}),
                        'unit': tp.get('unit', ''),
                    }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, test_dataset: tf.data.Dataset) -> Tuple[Dict, Dict]:
        """Run full multi-task evaluation."""
        reg_pred, reg_true, clf_logits, clf_true, weights, mean_loss = (
            self._collect_predictions(test_dataset))

        results = {'test_loss': mean_loss, 'n_events': len(reg_pred)}

        # ── Per-target regression via RegressionEvaluator ──
        reg_results = {}
        for i, key in enumerate(self.regression_target_keys):
            preproc = self.target_preprocessing.get(key)
            evaluator = RegressionEvaluator(
                model=self.model, config=self.config,
                output_dir=self.output_dir / 'regression' / key,
                target_key=key,
                target_preprocessing=preproc,
            )
            target_results, _ = evaluator.evaluate_from_arrays(
                reg_true[:, i], reg_pred[:, i], weights)
            reg_results[key] = target_results
        results['regression'] = reg_results

        # ── Classification via ClassificationEvaluator ──
        clf_probs = _softmax(clf_logits)
        clf_evaluator = ClassificationEvaluator(
            model=self.model, config=self.config,
            output_dir=self.output_dir / 'classification',
            class_names=self.class_names,
        )
        clf_results, _ = clf_evaluator.evaluate_from_arrays(
            clf_true, clf_probs, weights, mean_loss)
        results['classification'] = clf_results

        # Save combined results + summary
        self._save_results(results)
        self._print_summary(results)

        return results, {
            'regression_predictions': reg_pred,
            'regression_targets': reg_true,
            'classification_logits': clf_logits,
            'classification_probabilities': clf_probs,
            'classification_true': clf_true,
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _collect_predictions(self, test_dataset):
        """Single inference pass — collect all arrays."""
        all_reg_pred, all_reg_true = [], []
        all_clf_logits, all_clf_true = [], []
        all_weights = []
        total_loss, n_batches = 0.0, 0

        for batch in test_dataset:
            if len(batch) == 4:
                x, mask, labels, w = batch
                all_weights.append(w.numpy())
            else:
                x, mask, labels = batch

            reg_targets, clf_labels = labels
            predictions = self.model((x, mask), training=False)
            loss = self.model.compute_loss(predictions, labels, mask=None)

            all_reg_pred.append(predictions['regression'].numpy())
            all_reg_true.append(reg_targets.numpy())
            all_clf_logits.append(predictions['logits'].numpy())
            all_clf_true.append(clf_labels.numpy())
            total_loss += float(loss)
            n_batches += 1

        return (
            np.concatenate(all_reg_pred),
            np.concatenate(all_reg_true),
            np.concatenate(all_clf_logits),
            np.concatenate(all_clf_true),
            np.concatenate(all_weights) if all_weights else None,
            total_loss / n_batches if n_batches > 0 else 0.0,
        )

    def _save_results(self, results):
        """Save combined results as JSON."""
        def convert(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [convert(v) for v in obj]
            return obj

        with open(self.output_dir / 'evaluation_results.json', 'w') as f:
            json.dump(convert(results), f, indent=2)

    def _print_summary(self, results):
        print(f"\n{'='*60}")
        print("MULTI-TASK EVALUATION SUMMARY")
        print(f"{'='*60}")
        print(f"Test Loss: {results['test_loss']:.6f}")
        print(f"Events:    {results['n_events']}")

        print(f"\n--- Regression ---")
        for key, metrics in results['regression'].items():
            parts = [f"MAE={metrics['mae']:.4f}",
                     f"RMSE={metrics['rmse']:.4f}",
                     f"R²={metrics['r2']:.4f}"]
            if 'mae_physical' in metrics:
                unit = metrics.get('target_unit', '')
                parts.append(f"MAE({unit})={metrics['mae_physical']:.4f}")
            if 'mre_physical' in metrics:
                parts.append(f"MRE={metrics['mre_physical']:.2f}%")
            print(f"  {key}: {', '.join(parts)}")

        print(f"\n--- Classification ({self.classification_label_key}) ---")
        clf = results['classification']
        if clf.get('has_weights'):
            print(f"  Accuracy (weighted):   {clf['overall_accuracy_weighted']:.4f}")
            print(f"  Accuracy (unweighted): {clf['overall_accuracy_unweighted']:.4f}")
        else:
            print(f"  Accuracy: {clf['overall_accuracy_unweighted']:.4f}")

        print(f"\nResults: {self.output_dir}")


def _softmax(logits):
    """Numpy softmax."""
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
