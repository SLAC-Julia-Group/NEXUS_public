"""
Evaluator for regression downstream models.

Supports both unbinned and binned regression modes.

Metrics computed:
  - Test loss
  - MAE, RMSE, R², Pearson correlation  (unbinned + binned expected_value)
  - Bin accuracy (binned only): fraction where argmax(softmax) == true bin

Plots generated:
  Unbinned:
    - Scatter: true vs predicted count
    - Residual histogram: (pred - true)
    - 1-D overlay: true distribution vs predicted distribution

  Binned:
    - Bin confusion matrix (counts + row-normalised), saved as scatter_true_vs_pred.png
    - Bar chart: true vs predicted bin distribution (linear + log), saved as distributions.png
    - Residual histogram of (expected_value - true_count): saved as residuals.png
"""

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.utils.config import Config
from src.models.downstream import RegressionModel


class RegressionEvaluator:
    """Evaluate a trained RegressionModel on test data."""

    def __init__(
        self,
        model,
        config: Config,
        output_dir: Optional[Path] = None,
        target_key: Optional[str] = None,
        target_preprocessing: Optional[Dict] = None,
    ):
        self.model = model
        self.config = config
        self.regression_mode = getattr(model, 'regression_mode', 'unbinned')
        self.target_key = target_key or getattr(model, 'target_key', 'target')

        # Optional inverse preprocessing (to compute metrics in physical units)
        if target_preprocessing is not None:
            self._target_preprocessing = target_preprocessing
        else:
            self._target_preprocessing = getattr(config, 'target_preprocessing', None)
        self._target_unit = (
            self._target_preprocessing.get('unit', '')
            if isinstance(self._target_preprocessing, dict)
            else ''
        )

        if output_dir is None:
            base_dir = Path(getattr(config, 'checkpoint_dir', 'runs')) / config.name
            eval_subdir = getattr(config, 'eval_output_dir', 'evaluations')
            self.output_dir = base_dir / eval_subdir
        else:
            self.output_dir = Path(output_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Inverse preprocessing
    # ------------------------------------------------------------------

    def _inverse_preprocess(self, values: np.ndarray) -> Optional[np.ndarray]:
        """Invert target preprocessing to recover physical-unit values.

        Returns None if no preprocessing is configured or inversion is
        not analytically available (e.g. linear_tanh).
        """
        if not isinstance(self._target_preprocessing, dict):
            return None

        method = self._target_preprocessing.get('method', 'none')
        params = self._target_preprocessing.get('params', {})

        if method == 'none':
            return values.copy()
        elif method == 'log':
            add = params.get('add', 1.0)
            scale = params.get('scale', 1.0)
            divisor = params.get('divisor', 1.0)
            # Forward: y = log(add + x/scale) / divisor
            # Inverse: x = (exp(y * divisor) - add) * scale
            return (np.exp(np.asarray(values, dtype=np.float64) * divisor) - add) * scale
        elif method == 'arcsinh':
            divisor = params.get('divisor', 1.0)
            return np.sinh(np.asarray(values, dtype=np.float64) * divisor)
        elif method == 'sqrt':
            return np.maximum(values, 0.0) ** 2
        elif method == 'scale':
            divisor = params.get('divisor', 1.0)
            return values * divisor
        elif method == 'tanh':
            scale = params.get('scale', 50.0)
            return np.arctanh(np.clip(values, -1 + 1e-7, 1 - 1e-7)) * scale
        else:
            # linear_tanh and others: no analytic inverse
            return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self, test_data: tf.data.Dataset
    ) -> Tuple[Dict, Dict]:
        """
        Run full evaluation on a tf.data.Dataset.

        Collects predictions via model inference, then delegates to
        evaluate_from_arrays() for metrics and plots.
        """
        print(f"\nRunning regression evaluation ({self.regression_mode} mode)...")

        all_true, all_pred, all_weights, all_pred_probs = [], [], [], []
        total_loss, n_batches = 0.0, 0

        for batch in test_data:
            has_weights = len(batch) == 4
            if has_weights:
                x, mask, targets, weights = batch
                all_weights.append(weights.numpy())
            else:
                x, mask, targets = batch

            targets = tf.cast(targets, tf.float32)
            predictions = self.model((x, mask), training=False)

            loss = self.model.compute_loss(predictions, targets)
            total_loss += float(loss)
            n_batches += 1

            true_np = targets.numpy()
            if self.regression_mode == 'binned':
                pred_np = predictions['expected_value'].numpy()
                all_pred_probs.append(predictions['probabilities'].numpy())
            else:
                pred_np = tf.squeeze(predictions['prediction'], axis=-1).numpy()

            all_true.append(true_np)
            all_pred.append(pred_np)

        true = np.concatenate(all_true)
        pred = np.concatenate(all_pred)
        pred_probs = np.concatenate(all_pred_probs) if all_pred_probs else None
        weights_arr = np.concatenate(all_weights) if all_weights else None
        mean_loss = total_loss / n_batches if n_batches > 0 else 0.0

        return self.evaluate_from_arrays(true, pred, weights_arr, pred_probs, mean_loss)

    def evaluate_from_arrays(
        self,
        true: np.ndarray,
        pred: np.ndarray,
        weights: Optional[np.ndarray] = None,
        pred_probs: Optional[np.ndarray] = None,
        mean_loss: float = 0.0,
    ) -> Tuple[Dict, Dict]:
        """
        Run evaluation from pre-computed arrays (no model inference).

        Reusable by MultiTaskEvaluator for per-target regression evaluation.
        """
        # Compute physical-space values (inverse preprocessing, no weights)
        true_physical = self._inverse_preprocess(true)
        pred_physical = self._inverse_preprocess(pred)

        results = self._compute_metrics(true, pred, mean_loss,
                                        weights, pred_probs,
                                        true_physical, pred_physical)

        # Save outputs
        self._save_results(results)
        self._plot_scatter(true, pred, weights, pred_probs)
        self._plot_residuals(true, pred)
        self._plot_distributions(true, pred, pred_probs)

        # Physical-space plots (unweighted, original scale)
        if true_physical is not None and pred_physical is not None:
            self._plot_residuals_physical(true_physical, pred_physical)
            self._plot_distributions_physical(true_physical, pred_physical)

        # Weighted plots (when SM MC physics weights are available)
        has_valid_weights = (
            weights is not None and not np.all(np.isnan(weights))
        )
        if has_valid_weights:
            self._plot_residuals_weighted(true, pred, weights)
            self._plot_distributions_weighted(true, pred, weights, pred_probs)

        print(f"\nResults saved to: {self.output_dir}")
        raw = {'true': true, 'pred': pred, 'weights': weights}
        if pred_probs is not None:
            raw['pred_probs'] = pred_probs
        return results, raw

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def _compute_metrics(
        self, true: np.ndarray, pred: np.ndarray,
        mean_loss: float, weights: Optional[np.ndarray],
        pred_probs: Optional[np.ndarray] = None,
        true_physical: Optional[np.ndarray] = None,
        pred_physical: Optional[np.ndarray] = None,
    ) -> Dict:
        residuals = pred - true
        mae = float(np.mean(np.abs(residuals)))
        rmse = float(np.sqrt(np.mean(residuals ** 2)))

        # R²
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((true - np.mean(true)) ** 2)
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

        # Pearson correlation
        if np.std(true) > 0 and np.std(pred) > 0:
            pearson = float(np.corrcoef(true, pred)[0, 1])
        else:
            pearson = 0.0

        results = {
            'test_loss': mean_loss,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'pearson': pearson,
            'n_events': len(true),
            'regression_mode': self.regression_mode,
            'target_key': self.target_key,
        }

        if self.regression_mode == 'binned' and hasattr(self.model, 'bin_edges'):
            bin_edges_np = self.model.bin_edges.numpy()
            inner = bin_edges_np[1:-1]            # boundary values, e.g. [1, 4, 8]
            true_bins = np.clip(np.digitize(true, inner), 0, len(inner))
            if pred_probs is not None:
                # Most accurate: argmax of softmax gives the predicted bin directly
                pred_bins = np.argmax(pred_probs, axis=-1)
            else:
                # Fallback: recover predicted bin by re-digitising expected_value
                pred_bins = np.clip(np.digitize(pred, inner), 0, len(inner))
            bin_acc = float(np.mean(true_bins == pred_bins))
            results['bin_accuracy'] = bin_acc

        # Weighted metrics (if SM MC weights provided)
        if weights is not None and not np.all(np.isnan(weights)):
            valid = ~np.isnan(weights)
            w = weights[valid]
            mae_w = float(np.average(np.abs(residuals[valid]), weights=w))
            rmse_w = float(np.sqrt(np.average(residuals[valid] ** 2, weights=w)))
            results['mae_weighted'] = mae_w
            results['rmse_weighted'] = rmse_w
            results['has_weights'] = True
        else:
            results['has_weights'] = False

        # Physical-space metrics (unweighted, inverse preprocessing applied)
        if true_physical is not None and pred_physical is not None:
            res_phys = pred_physical - true_physical
            mae_phys = float(np.mean(np.abs(res_phys)))
            rmse_phys = float(np.sqrt(np.mean(res_phys ** 2)))
            ss_res_p = np.sum(res_phys ** 2)
            ss_tot_p = np.sum((true_physical - np.mean(true_physical)) ** 2)
            r2_phys = float(1.0 - ss_res_p / ss_tot_p) if ss_tot_p > 0 else 0.0
            if np.std(true_physical) > 0 and np.std(pred_physical) > 0:
                pearson_phys = float(np.corrcoef(true_physical, pred_physical)[0, 1])
            else:
                pearson_phys = 0.0
            results['mae_physical'] = mae_phys
            results['rmse_physical'] = rmse_phys
            results['r2_physical'] = r2_phys
            results['pearson_physical'] = pearson_phys
            results['target_unit'] = self._target_unit

            # Trimmed MAE: remove top/bottom 0.5% of residuals to suppress outliers
            trim_frac = 0.005
            lo_q = np.quantile(res_phys, trim_frac)
            hi_q = np.quantile(res_phys, 1.0 - trim_frac)
            mask_trim = (res_phys >= lo_q) & (res_phys <= hi_q)
            results['mae_physical_trimmed'] = float(np.mean(np.abs(res_phys[mask_trim])))

            # Mean Relative Error: mean(|pred - true| / true * 100%)
            # Only where true > 0 to avoid division by zero
            mask_pos = true_physical > 0
            if mask_pos.any():
                rel_err = np.abs(res_phys[mask_pos]) / true_physical[mask_pos] * 100.0
                results['mre_physical'] = float(np.mean(rel_err))
                # Trimmed MRE: remove top/bottom 0.5% of relative errors
                lo_q_r = np.quantile(rel_err, trim_frac)
                hi_q_r = np.quantile(rel_err, 1.0 - trim_frac)
                mask_trim_r = (rel_err >= lo_q_r) & (rel_err <= hi_q_r)
                results['mre_physical_trimmed'] = float(np.mean(rel_err[mask_trim_r]))

        # Print summary
        print(f"\nTest Loss: {mean_loss:.6f}")
        print(f"MAE (expected_value): {mae:.4f}")
        print(f"RMSE (expected_value):{rmse:.4f}")
        print(f"R²:        {r2:.4f}")
        print(f"Pearson:   {pearson:.4f}")
        if self.regression_mode == 'binned':
            print(f"Bin Acc:   {results.get('bin_accuracy', 'N/A'):.4f}")
        if results.get('has_weights'):
            print(f"MAE (weighted):  {results['mae_weighted']:.4f}")
            print(f"RMSE (weighted): {results['rmse_weighted']:.4f}")
        if 'mae_physical' in results:
            unit = f" {self._target_unit}" if self._target_unit else ""
            print(f"MAE (physical):  {results['mae_physical']:.4f}{unit}")
            print(f"RMSE (physical): {results['rmse_physical']:.4f}{unit}")
            print(f"R² (physical):   {results['r2_physical']:.4f}")
        if 'mre_physical' in results:
            print(f"MRE (physical):  {results['mre_physical']:.4f}%")
            print(f"MRE (trimmed):   {results['mre_physical_trimmed']:.4f}%")

        return results

    # ------------------------------------------------------------------
    # Plots — dispatcher methods
    # ------------------------------------------------------------------

    def _plot_scatter(
        self, true: np.ndarray, pred: np.ndarray,
        weights: Optional[np.ndarray],
        pred_probs: Optional[np.ndarray] = None
    ):
        if self.regression_mode == 'binned' and hasattr(self.model, 'bin_edges'):
            self._plot_bin_confusion_matrix(true, pred_probs, pred)
        else:
            self._plot_continuous_scatter(true, pred)

    def _plot_distributions(
        self, true: np.ndarray, pred: np.ndarray,
        pred_probs: Optional[np.ndarray] = None
    ):
        if self.regression_mode == 'binned' and hasattr(self.model, 'bin_edges'):
            self._plot_bin_distributions(true, pred_probs, pred)
        else:
            self._plot_continuous_distributions(true, pred)

    # ------------------------------------------------------------------
    # Plots — continuous (unbinned) mode
    # ------------------------------------------------------------------

    def _plot_continuous_scatter(self, true: np.ndarray, pred: np.ndarray):
        """Scatter plot: true vs predicted (unbinned mode)."""
        fig, ax = plt.subplots(figsize=(6, 6))

        n = len(true)
        if n > 50000:
            idx = np.random.choice(n, 50000, replace=False)
            t, p = true[idx], pred[idx]
        else:
            t, p = true, pred

        ax.scatter(t, p, alpha=0.3, s=5, rasterized=True)

        lo = min(t.min(), p.min())
        hi = max(t.max(), p.max())
        ax.plot([lo, hi], [lo, hi], 'r--', lw=1.5, label='ideal')

        ax.set_xlabel(f'True  ({self.target_key})')
        ax.set_ylabel('Predicted')
        ax.set_title(f'True vs Predicted  —  R²={self._r2(true, pred):.3f}')
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.output_dir / 'scatter_true_vs_pred.png', dpi=120)
        plt.close(fig)

    def _plot_continuous_distributions(self, true: np.ndarray, pred: np.ndarray):
        """Overlay histograms (unbinned mode)."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        lo = min(true.min(), pred.min())
        hi = max(true.max(), pred.max())
        bins = np.linspace(lo, hi, 80)

        for ax, yscale in zip(axes, ['linear', 'log']):
            ax.hist(true, bins=bins, alpha=0.6, label='True', density=False)
            ax.hist(pred, bins=bins, alpha=0.6, label='Predicted', density=False)
            ax.set_xlabel(self.target_key)
            ax.set_ylabel('Events')
            ax.set_title(f'Distribution comparison ({yscale})')
            ax.set_yscale(yscale)
            ax.legend()

        fig.tight_layout()
        fig.savefig(self.output_dir / 'distributions.png', dpi=120)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Plots — binned mode
    # ------------------------------------------------------------------

    def _bin_setup(self):
        """Return (bin_edges_np, inner_edges, bin_labels, n_bins).

        Labels are generic ("Bin 0", "Bin 1", ...) so this evaluator works
        for any regression target, not just flood-days.
        """
        bin_edges_np = self.model.bin_edges.numpy()
        n_bins = len(bin_edges_np) - 1
        inner = bin_edges_np[1:-1]
        labels = [f'Bin {i}' for i in range(n_bins)]
        return bin_edges_np, inner, labels, n_bins

    def _get_bin_indices(
        self, true: np.ndarray, inner: np.ndarray, n_bins: int,
        pred_probs: Optional[np.ndarray], pred_expected: np.ndarray
    ):
        """Return (true_bins, pred_bins) as integer arrays in [0, n_bins)."""
        true_bins = np.clip(np.digitize(true, inner), 0, n_bins - 1)
        if pred_probs is not None:
            pred_bins = np.argmax(pred_probs, axis=-1)
        else:
            pred_bins = np.clip(np.digitize(pred_expected, inner), 0, n_bins - 1)
        return true_bins.astype(int), pred_bins.astype(int)

    def _plot_bin_confusion_matrix(
        self, true: np.ndarray,
        pred_probs: Optional[np.ndarray],
        pred_expected: np.ndarray
    ):
        """
        Bin confusion matrix (counts + row-normalised).

        Saved as scatter_true_vs_pred.png for compatibility with downstream
        scripts that look for that filename.
        """
        _, inner, labels, n_bins = self._bin_setup()
        true_bins, pred_bins = self._get_bin_indices(
            true, inner, n_bins, pred_probs, pred_expected)

        # Build confusion matrix  (rows = true, cols = predicted)
        cm = np.zeros((n_bins, n_bins), dtype=int)
        for t, p in zip(true_bins, pred_bins):
            cm[t, p] += 1

        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.where(row_sums > 0, cm / row_sums, 0.0)

        bin_acc = float(np.mean(true_bins == pred_bins))

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        for ax, data, fmt, title in zip(
            axes,
            [cm, cm_norm],
            ['{:d}', '{:.2f}'],
            ['Counts', 'Row-normalised (recall per bin)']
        ):
            im = ax.imshow(data, aspect='auto', cmap='Blues',
                           vmin=0, vmax=(None if data is cm else 1.0))
            ax.set_xticks(range(n_bins))
            ax.set_yticks(range(n_bins))
            ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.set_yticklabels(labels)
            ax.set_xlabel('Predicted bin')
            ax.set_ylabel('True bin')
            ax.set_title(f'Bin confusion matrix — {title}')
            plt.colorbar(im, ax=ax)

        fig.suptitle(f'Bin confusion matrix  —  accuracy = {bin_acc:.3f}  ({self.target_key})',
                     fontsize=13)
        fig.tight_layout()
        fig.savefig(self.output_dir / 'scatter_true_vs_pred.png', dpi=120)
        plt.close(fig)

    def _plot_bin_distributions(
        self, true: np.ndarray,
        pred_probs: Optional[np.ndarray],
        pred_expected: np.ndarray
    ):
        """
        Bar chart: true vs predicted bin distribution (linear + log).

        For binned mode, each prediction is the argmax bin (not a continuous value),
        so a bar chart is the correct representation.

        Saved as distributions.png.
        """
        _, inner, labels, n_bins = self._bin_setup()
        true_bins, pred_bins = self._get_bin_indices(
            true, inner, n_bins, pred_probs, pred_expected)

        true_counts = np.bincount(true_bins, minlength=n_bins)
        pred_counts = np.bincount(pred_bins, minlength=n_bins)

        x = np.arange(n_bins)
        width = 0.35

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        for ax, yscale in zip(axes, ['linear', 'log']):
            bars_t = ax.bar(x - width / 2, true_counts, width,
                            label='True', alpha=0.75, color='steelblue')
            bars_p = ax.bar(x + width / 2, pred_counts, width,
                            label='Predicted (argmax)', alpha=0.75, color='darkorange')
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.set_xlabel(f'{self.target_key} bin')
            ax.set_ylabel('Events')
            ax.set_title(f'Bin distribution ({yscale})')
            ax.set_yscale(yscale)
            ax.legend()

        fig.suptitle(f'Bin distribution  —  {self.target_key}', fontsize=13)
        fig.tight_layout()
        fig.savefig(self.output_dir / 'distributions.png', dpi=120)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Plots — physical space (inverse preprocessing, unweighted)
    # ------------------------------------------------------------------

    def _plot_residuals_physical(self, true_p: np.ndarray, pred_p: np.ndarray):
        """Residual histogram in physical units (after inverse preprocessing)."""
        unit = f" ({self._target_unit})" if self._target_unit else ""
        residuals = pred_p - true_p
        mae_p = float(np.mean(np.abs(residuals)))

        bins = min(100, max(30, len(residuals) // 500))
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        for ax, yscale in zip(axes, ['linear', 'log']):
            ax.hist(residuals, bins=bins, alpha=0.7, color='steelblue', edgecolor='none')
            ax.axvline(0, color='r', lw=1.5, ls='--')
            ax.set_xlabel(f'Predicted − True{unit}')
            ax.set_ylabel('Events')
            ax.set_title(f'Residuals — physical scale ({yscale})')
            ax.set_yscale(yscale)

        fig.suptitle(f'{self.target_key}{unit}  —  MAE={mae_p:.4f}{unit}  (physical scale)')
        fig.tight_layout()
        fig.savefig(self.output_dir / 'residuals_physical.png', dpi=120)
        plt.close(fig)

    def _plot_distributions_physical(self, true_p: np.ndarray, pred_p: np.ndarray):
        """Overlay histograms in physical units (after inverse preprocessing)."""
        unit = f" ({self._target_unit})" if self._target_unit else ""
        lo = min(true_p.min(), pred_p.min())
        hi = max(true_p.max(), pred_p.max())
        bins = np.linspace(lo, hi, 80)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, yscale in zip(axes, ['linear', 'log']):
            ax.hist(true_p, bins=bins, alpha=0.6, label='True', density=False)
            ax.hist(pred_p, bins=bins, alpha=0.6, label='Predicted', density=False)
            ax.set_xlabel(f'{self.target_key}{unit}')
            ax.set_ylabel('Events')
            ax.set_title(f'Distribution — physical scale ({yscale})')
            ax.set_yscale(yscale)
            ax.legend()

        fig.suptitle(f'{self.target_key}{unit}  —  physical scale', fontsize=13)
        fig.tight_layout()
        fig.savefig(self.output_dir / 'distributions_physical.png', dpi=120)
        plt.close(fig)

    def _plot_distributions_weighted(
        self, true: np.ndarray, pred: np.ndarray,
        weights: np.ndarray,
        pred_probs: Optional[np.ndarray] = None
    ):
        """Weighted distribution plots using SM MC physics weights (w_ss)."""
        valid = ~np.isnan(weights)
        w_v = weights[valid]

        if self.regression_mode == 'binned' and hasattr(self.model, 'bin_edges'):
            _, inner, labels, n_bins = self._bin_setup()
            true_bins, pred_bins = self._get_bin_indices(
                true, inner, n_bins, pred_probs, pred)
            true_bins_v = true_bins[valid]
            pred_bins_v = pred_bins[valid]

            # Weighted bin counts
            true_counts_w = np.array([
                w_v[true_bins_v == b].sum() for b in range(n_bins)])
            pred_counts_w = np.array([
                w_v[pred_bins_v == b].sum() for b in range(n_bins)])

            x = np.arange(n_bins)
            width = 0.35
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            for ax, yscale in zip(axes, ['linear', 'log']):
                ax.bar(x - width / 2, true_counts_w, width,
                       label='True', alpha=0.75, color='steelblue')
                ax.bar(x + width / 2, pred_counts_w, width,
                       label='Predicted (argmax)', alpha=0.75, color='darkorange')
                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=45, ha='right')
                ax.set_xlabel(f'{self.target_key} bin')
                ax.set_ylabel('Weighted events')
                ax.set_title(f'Weighted bin distribution ({yscale})')
                ax.set_yscale(yscale)
                ax.legend()
            fig.suptitle(
                f'Weighted bin distribution  —  {self.target_key}', fontsize=13)
        else:
            true_v, pred_v = true[valid], pred[valid]
            lo = min(true_v.min(), pred_v.min())
            hi = max(true_v.max(), pred_v.max())
            bins = np.linspace(lo, hi, 80)

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            for ax, yscale in zip(axes, ['linear', 'log']):
                ax.hist(true_v, bins=bins, weights=w_v, alpha=0.6,
                        label='True', density=False)
                ax.hist(pred_v, bins=bins, weights=w_v, alpha=0.6,
                        label='Predicted', density=False)
                ax.set_xlabel(self.target_key)
                ax.set_ylabel('Weighted events')
                ax.set_title(f'Weighted distribution comparison ({yscale})')
                ax.set_yscale(yscale)
                ax.legend()
            fig.suptitle(
                f'Weighted distribution  —  {self.target_key}', fontsize=13)

        fig.tight_layout()
        fig.savefig(self.output_dir / 'distributions_weighted.png', dpi=120)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Residuals (shared — uses expected_value vs true for binned)
    # ------------------------------------------------------------------

    def _plot_residuals(self, true: np.ndarray, pred: np.ndarray):
        """
        Residual histogram: (pred - true).

        For binned mode, pred = expected_value (continuous proxy).
        """
        residuals = pred - true
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        bins = min(100, max(30, len(residuals) // 500))
        ylabel = 'Expected value − true count' if self.regression_mode == 'binned' else 'Predicted − True'

        axes[0].hist(residuals, bins=bins, alpha=0.7, color='steelblue', edgecolor='none')
        axes[0].axvline(0, color='r', lw=1.5, ls='--')
        axes[0].set_xlabel(ylabel)
        axes[0].set_ylabel('Events')
        axes[0].set_title('Residuals (linear)')

        axes[1].hist(residuals, bins=bins, alpha=0.7, color='steelblue', edgecolor='none')
        axes[1].axvline(0, color='r', lw=1.5, ls='--')
        axes[1].set_xlabel(ylabel)
        axes[1].set_ylabel('Events')
        axes[1].set_title('Residuals (log scale)')
        axes[1].set_yscale('log')

        fig.suptitle(f'{self.target_key}  —  MAE={np.mean(np.abs(residuals)):.4f}')
        fig.tight_layout()
        fig.savefig(self.output_dir / 'residuals.png', dpi=120)
        plt.close(fig)

    def _plot_residuals_weighted(
        self, true: np.ndarray, pred: np.ndarray, weights: np.ndarray
    ):
        """Weighted residual histogram using SM MC physics weights (w_ss)."""
        residuals = pred - true
        valid = ~np.isnan(weights)
        res_v, w_v = residuals[valid], weights[valid]

        bins = min(100, max(30, len(res_v) // 500))
        ylabel = 'Expected value − true count' if self.regression_mode == 'binned' else 'Predicted − True'
        mae_w = float(np.average(np.abs(res_v), weights=w_v))

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].hist(res_v, bins=bins, weights=w_v, alpha=0.7,
                     color='darkorange', edgecolor='none')
        axes[0].axvline(0, color='r', lw=1.5, ls='--')
        axes[0].set_xlabel(ylabel)
        axes[0].set_ylabel('Weighted events')
        axes[0].set_title('Residuals — weighted (linear)')

        axes[1].hist(res_v, bins=bins, weights=w_v, alpha=0.7,
                     color='darkorange', edgecolor='none')
        axes[1].axvline(0, color='r', lw=1.5, ls='--')
        axes[1].set_xlabel(ylabel)
        axes[1].set_ylabel('Weighted events')
        axes[1].set_title('Residuals — weighted (log scale)')
        axes[1].set_yscale('log')

        fig.suptitle(f'{self.target_key}  —  MAE (weighted)={mae_w:.4f}')
        fig.tight_layout()
        fig.savefig(self.output_dir / 'residuals_weighted.png', dpi=120)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save_results(self, results: Dict):
        # JSON
        json_results = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                        for k, v in results.items()}
        with open(self.output_dir / 'evaluation_results.json', 'w') as f:
            json.dump(json_results, f, indent=2)

        # Human-readable summary
        with open(self.output_dir / 'evaluation_summary.txt', 'w') as f:
            f.write(f"Regression Evaluation Summary\n{'='*50}\n\n")
            f.write(f"Target:          {results['target_key']}\n")
            f.write(f"Mode:            {results['regression_mode']}\n")
            f.write(f"Events:          {results['n_events']}\n\n")
            f.write(f"Test Loss:       {results['test_loss']:.6f}\n")
            f.write(f"MAE:             {results['mae']:.4f}\n")
            f.write(f"RMSE:            {results['rmse']:.4f}\n")
            f.write(f"R²:              {results['r2']:.4f}\n")
            f.write(f"Pearson:         {results['pearson']:.4f}\n")
            if results.get('regression_mode') == 'binned':
                f.write(f"Bin Accuracy:    {results.get('bin_accuracy', 'N/A'):.4f}\n")
                f.write(f"\nNote: MAE/RMSE/R²/Pearson are for expected_value vs true_count.\n")
                f.write(f"      Bin Accuracy uses argmax(softmax) as the predicted bin.\n")
            if results.get('has_weights'):
                f.write(f"\nWeighted metrics:\n")
                f.write(f"  MAE:           {results['mae_weighted']:.4f}\n")
                f.write(f"  RMSE:          {results['rmse_weighted']:.4f}\n")
            if 'mae_physical' in results:
                unit = f" {results.get('target_unit', '')}" if results.get('target_unit') else ""
                f.write(f"\nPhysical-scale metrics (unweighted, inverse preprocessing):\n")
                f.write(f"  MAE:           {results['mae_physical']:.4f}{unit}\n")
                f.write(f"  RMSE:          {results['rmse_physical']:.4f}{unit}\n")
                f.write(f"  R²:            {results['r2_physical']:.4f}\n")
                f.write(f"  Pearson:       {results['pearson_physical']:.4f}\n")
            if 'mre_physical' in results:
                f.write(f"  MRE:           {results['mre_physical']:.4f}%\n")
                f.write(f"  MRE (trimmed): {results['mre_physical_trimmed']:.4f}%\n")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _r2(true: np.ndarray, pred: np.ndarray) -> float:
        ss_res = np.sum((pred - true) ** 2)
        ss_tot = np.sum((true - np.mean(true)) ** 2)
        return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0