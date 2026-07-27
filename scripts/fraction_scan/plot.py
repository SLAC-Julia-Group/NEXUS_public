#!/usr/bin/env python3
"""
Plot and summarize results from downstream task fraction scan.

Auto-detects task type (classification / regression / multitask) and generates
appropriate plots:

Classification:
  1. summary.csv / summary_aggregated.csv
  2. val_acc_vs_fraction.png
  3. test_acc_weighted_vs_fraction.png
  4. test_acc_unweighted_vs_fraction.png
  5. train_loss_vs_epoch.png
  6. val_loss_vs_epoch.png

Regression (replaces the three accuracy plots):
  1. summary.csv / summary_aggregated.csv
  2. val_mae_vs_fraction.png
  3. test_mae_vs_fraction.png
  4. test_r2_vs_fraction.png
  5. train_loss_vs_epoch.png
  6. val_loss_vs_epoch.png
  7. val_mae_vs_epoch.png              (extra: MAE learning curve)
  8. test_mae_physical_vs_fraction.png (if target_preprocessing set)
  9. test_mae_physical_trimmed_vs_fraction.png
 10. test_mre_physical_vs_fraction.png        (mean relative error %)
 11. test_mre_physical_trimmed_vs_fraction.png (mean relative error %, trimmed ±0.5%)
 12. val_mae_physical_vs_fraction.png         (requires re-eval → evaluations/val/)
 13. val_mae_physical_trimmed_vs_fraction.png
 14. val_mae_weighted_vs_fraction.png         (if SM MC weights available)

Multitask (regression + classification):
  1. summary.csv / summary_aggregated.csv
  2. test_clf_accuracy_vs_fraction.png
  3. test_{target}_mae_vs_fraction.png       (per regression target)
  4. test_{target}_mae_physical_vs_fraction.png (if target_preprocessing set)
  5. test_{target}_r2_vs_fraction.png
  6. train_loss_vs_epoch.png
  7. val_loss_vs_epoch.png

Usage:
    python scripts/fraction_scan/plot.py \\
        --input-dir runs/downstream_fraction_scan/sm_mc_classification \\
        --output-dir results/downstream_fraction_scan/sm_mc_classification \\
        --fractions "0.5,1,10,30,50,80,100" \\
        --n-seeds 3 \\
        --base-seed 42

    # Custom evaluation subdirectory
    python scripts/fraction_scan/plot.py \\
        --input-dir runs/downstream_fraction_scan/sm_mc_classification \\
        --output-dir results/downstream_fraction_scan/sm_mc_classification_5class \\
        --eval-subdir evaluations_5class
"""

import argparse
import json
from math import floor
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml


# Model display names and colors — Okabe-Ito colorblind-safe palette
MODEL_CONFIG = {
    'fx': {'name': 'Linear Probe',         'color': '#0072B2', 'marker': 'o'},  # blue
    'ft': {'name': 'Fine-tuned',           'color': '#009E73', 'marker': '^'},  # bluish green
    'fs': {'name': 'From-scratch',         'color': '#D55E00', 'marker': 'v'},  # vermilion
    'it': {'name': 'Randomly-Initialized', 'color': '#E69F00', 'marker': 's'},  # orange
}


def parse_args():
    parser = argparse.ArgumentParser(description='Plot fraction scan results')
    parser.add_argument('--input-dir', type=str, required=True,
                        help='Input directory containing model results')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='Output directory for plots and summaries')
    parser.add_argument('--fractions', type=str, default='0.5,1,10,30,50,80,100',
                        help='Comma-separated list of fractions (percentages)')
    parser.add_argument('--n-seeds', type=int, default=3,
                        help='Number of seeds per configuration')
    parser.add_argument('--base-seed', type=int, default=42,
                        help='Base random seed')
    parser.add_argument('--eval-subdir', type=str, default='evaluations',
                        help='Evaluation subdirectory name (default: evaluations)')
    parser.add_argument('--max-plot-epochs', type=int, default=300,
                        help='Maximum epochs to show in loss vs epoch plots (default: 300, 0=no limit)')
    parser.add_argument('--baseline-file', type=str, default=None,
                        help='Path to calo_baseline.json to overlay as horizontal dashed line')
    return parser.parse_args()


def _has_column(df: pd.DataFrame, col: str) -> bool:
    """True iff the column exists in df and has at least one non-NaN value."""
    return col in df.columns and df[col].notna().any()


def _emit_plot_specs(specs, df_agg, plot_fn, target_dir: Path, **shared_kwargs):
    """Generic plot dispatcher: each spec produces one figure (if its column exists).

    Each spec is a dict with keys:
        filename, mean_col, std_col, ylabel, title (optional), and any extra
        kwargs forwarded to plot_fn.

    Specs whose mean_col is missing/all-nan are silently skipped, so a single
    spec list works for both classification and regression runs.
    """
    target_dir = Path(target_dir)
    for spec in specs:
        spec = dict(spec)
        mean_col = spec.pop('mean_col')
        if not _has_column(df_agg, mean_col):
            continue
        filename = spec.pop('filename')
        std_col = spec.pop('std_col', mean_col.replace('_mean', '_std'))
        plot_fn(df_agg, target_dir / filename,
                mean_col=mean_col, std_col=std_col, **spec, **shared_kwargs)


def detect_classification_subtitle(input_dir: Path, fractions: list,
                                   n_seeds: int, base_seed: int,
                                   eval_subdir: str = 'evaluations') -> str:
    """Probe one evaluation_results.json to derive a subtitle like '9-class SM classification'.

    Returns None if no eval json is found or has no class-count metadata.
    Domain qualifier (SM / exotic-signal) inferred from input_dir path.
    """
    path_str = str(input_dir).lower()
    if 'sm_mc' in path_str or 'sm-mc' in path_str:
        domain = 'SM '
    elif 'exotic' in path_str:
        domain = 'exotic-signal '
    else:
        domain = ''

    for mt in ('fx', 'ft', 'fs', 'it'):
        for frac in fractions:
            for i in range(n_seeds):
                ep = (input_dir / mt / f'{frac}p' / f'seed{base_seed + i}'
                      / eval_subdir / 'evaluation_results.json')
                if not ep.exists():
                    continue
                try:
                    with open(ep) as f:
                        er = json.load(f)
                except Exception:
                    continue
                n_cls = (er.get('num_classes')
                         or len(er.get('per_class_metrics') or {})
                         or len(er.get('class_names') or [])
                         or None)
                if n_cls:
                    return f'{n_cls}-class {domain}classification'.strip()
    return None


def load_training_log(log_path: Path) -> dict:
    if not log_path.exists():
        return None
    with open(log_path) as f:
        return json.load(f)


def load_evaluation_results(eval_path: Path) -> dict:
    if not eval_path.exists():
        return None
    with open(eval_path) as f:
        return json.load(f)


def detect_task_type(input_dir: Path, fractions: list, n_seeds: int,
                     base_seed: int, eval_subdir: str) -> str:
    """Auto-detect task type from the first available evaluation_results.json."""
    for model_type in ['fx', 'ft', 'fs', 'it']:
        for frac in fractions:
            for i in range(n_seeds):
                seed = base_seed + i
                eval_path = (input_dir / model_type / f"{frac}p"
                             / f"seed{seed}" / eval_subdir / "evaluation_results.json")
                if eval_path.exists():
                    with open(eval_path) as f:
                        data = json.load(f)
                    if 'regression' in data and 'classification' in data:
                        return 'multitask'
                    if 'mae' in data:
                        return 'regression'
                    if 'overall_accuracy_unweighted' in data or 'overall_accuracy_weighted' in data:
                        return 'classification'
    return 'classification'  # default


def _get_multitask_target_keys(input_dir: Path, fractions: list, n_seeds: int,
                                base_seed: int, eval_subdir: str) -> list:
    """Extract regression target keys from the first available multitask result."""
    for model_type in ['fx', 'ft', 'fs', 'it']:
        for frac in fractions:
            for i in range(n_seeds):
                seed = base_seed + i
                eval_path = (input_dir / model_type / f"{frac}p"
                             / f"seed{seed}" / eval_subdir / "evaluation_results.json")
                if eval_path.exists():
                    with open(eval_path) as f:
                        data = json.load(f)
                    if 'regression' in data:
                        return list(data['regression'].keys())
    return []


def collect_results(input_dir: Path, fractions: list, n_seeds: int, base_seed: int,
                    eval_subdir: str = 'evaluations',
                    task_type: str = 'classification') -> pd.DataFrame:
    """Collect all results into a DataFrame (supports classification, regression, multitask)."""
    records = []

    # For multitask, discover target keys first
    multitask_keys = []
    if task_type == 'multitask':
        multitask_keys = _get_multitask_target_keys(
            input_dir, fractions, n_seeds, base_seed, eval_subdir)

    for model_type in ['fx', 'ft', 'fs', 'it']:
        model_dir = input_dir / model_type
        if not model_dir.exists():
            print(f"WARNING: Model directory not found: {model_dir}")
            continue

        for frac in fractions:
            frac_name = f"{frac}p"
            frac_dir = model_dir / frac_name
            if not frac_dir.exists():
                print(f"WARNING: Fraction directory not found: {frac_dir}")
                continue

            for i in range(n_seeds):
                seed = base_seed + i
                seed_dir = frac_dir / f"seed{seed}"
                if not seed_dir.exists():
                    print(f"WARNING: Seed directory not found: {seed_dir}")
                    continue

                training_log = load_training_log(seed_dir / "training" / "training_log.json")
                eval_results = load_evaluation_results(
                    seed_dir / eval_subdir / "evaluation_results.json")

                record = {
                    'model': model_type,
                    'fraction': frac,
                    'seed': seed,
                    'best_val_loss': None,
                    'best_epoch': None,
                    'test_loss': None,
                }

                if task_type == 'multitask':
                    # Metrics to collect per regression target
                    REG_METRICS = [
                        'mae', 'rmse', 'r2', 'pearson',
                        'mae_physical', 'rmse_physical', 'r2_physical',
                        'mae_physical_trimmed',
                        'mre_physical', 'mre_physical_trimmed',
                        'mae_weighted', 'rmse_weighted',
                    ]
                    VAL_REG_METRICS = [
                        'mae_physical', 'mae_physical_trimmed', 'mae_weighted',
                    ]

                    # Classification
                    record['test_clf_accuracy'] = None
                    record['test_clf_accuracy_unweighted'] = None
                    record['test_clf_accuracy_weighted'] = None
                    record['best_val_acc'] = None
                    record['best_val_mae'] = None

                    # Per-target regression (test + val)
                    for key in multitask_keys:
                        for m in REG_METRICS:
                            record[f'test_{key}_{m}'] = None
                        record[f'test_{key}_unit'] = None
                        for m in VAL_REG_METRICS:
                            record[f'val_{key}_{m}'] = None

                    if training_log:
                        record['best_val_loss'] = training_log.get('best_val_loss')
                        record['best_epoch'] = training_log.get('best_epoch')
                        record['best_val_acc'] = training_log.get('best_val_accuracy')
                        record['best_val_mae'] = training_log.get('best_val_mae')

                    if eval_results:
                        record['test_loss'] = eval_results.get('test_loss')
                        clf = eval_results.get('classification', {})
                        # Support both old ('accuracy') and new format
                        record['test_clf_accuracy'] = clf.get(
                            'overall_accuracy_unweighted', clf.get('accuracy'))
                        record['test_clf_accuracy_unweighted'] = clf.get('overall_accuracy_unweighted')
                        record['test_clf_accuracy_weighted'] = clf.get('overall_accuracy_weighted')

                        reg = eval_results.get('regression', {})
                        for key in multitask_keys:
                            tm = reg.get(key, {})
                            for m in REG_METRICS:
                                record[f'test_{key}_{m}'] = tm.get(m)
                            record[f'test_{key}_unit'] = tm.get(
                                'target_unit', tm.get('unit'))

                    # Val regression metrics
                    val_eval_results = load_evaluation_results(
                        seed_dir / eval_subdir / 'val' / 'evaluation_results.json')
                    if val_eval_results:
                        val_reg = val_eval_results.get('regression', {})
                        for key in multitask_keys:
                            vtm = val_reg.get(key, {})
                            for m in VAL_REG_METRICS:
                                record[f'val_{key}_{m}'] = vtm.get(m)
                            if record.get(f'test_{key}_unit') is None:
                                record[f'test_{key}_unit'] = vtm.get('target_unit')

                else:
                    # Classification / Regression fields
                    record.update({
                        'best_val_acc': None,
                        'test_acc_weighted': None,
                        'test_acc_unweighted': None,
                        'best_val_mae': None,
                        'test_mae': None,
                        'test_rmse': None,
                        'test_r2': None,
                        'test_pearson': None,
                        'test_bin_accuracy': None,
                        'test_mae_weighted': None,
                        'test_rmse_weighted': None,
                        'test_mae_physical': None,
                        'test_rmse_physical': None,
                        'test_r2_physical': None,
                        'test_mae_physical_trimmed': None,
                        'test_mre_physical': None,
                        'test_mre_physical_trimmed': None,
                        'val_mae_physical': None,
                        'val_mae_physical_trimmed': None,
                        'val_mae_weighted': None,
                        'target_unit': None,
                    })

                    if training_log:
                        record['best_val_loss'] = training_log.get('best_val_loss')
                        record['best_epoch'] = training_log.get('best_epoch')
                        record['best_val_acc'] = training_log.get('best_val_accuracy')
                        record['best_val_mae'] = training_log.get('best_val_mae')

                    if eval_results:
                        record['test_loss'] = eval_results.get('test_loss')
                        record['test_acc_weighted'] = eval_results.get('overall_accuracy_weighted')
                        record['test_acc_unweighted'] = eval_results.get('overall_accuracy_unweighted')
                        record['test_mae'] = eval_results.get('mae')
                        record['test_rmse'] = eval_results.get('rmse')
                        record['test_r2'] = eval_results.get('r2')
                        record['test_pearson'] = eval_results.get('pearson')
                        record['test_bin_accuracy'] = eval_results.get('bin_accuracy')
                        record['test_mae_weighted'] = eval_results.get('mae_weighted')
                        record['test_rmse_weighted'] = eval_results.get('rmse_weighted')
                        record['test_mae_physical'] = eval_results.get('mae_physical')
                        record['test_rmse_physical'] = eval_results.get('rmse_physical')
                        record['test_r2_physical'] = eval_results.get('r2_physical')
                        record['test_mae_physical_trimmed'] = eval_results.get('mae_physical_trimmed')
                        record['test_mre_physical'] = eval_results.get('mre_physical')
                        record['test_mre_physical_trimmed'] = eval_results.get('mre_physical_trimmed')
                        record['target_unit'] = eval_results.get('target_unit')

                    val_eval_results = load_evaluation_results(
                        seed_dir / eval_subdir / 'val' / 'evaluation_results.json')
                    if val_eval_results:
                        record['val_mae_physical'] = val_eval_results.get('mae_physical')
                        record['val_mae_physical_trimmed'] = val_eval_results.get('mae_physical_trimmed')
                        record['val_mae_weighted'] = val_eval_results.get('mae_weighted')
                        if record['target_unit'] is None:
                            record['target_unit'] = val_eval_results.get('target_unit')

                records.append(record)

    return pd.DataFrame(records)


def aggregate_results(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate results by model and fraction (mean ± std across seeds).

    Dynamically aggregates all numeric columns (supports classification,
    regression, and multitask with arbitrary per-target columns).
    """
    agg_records = []
    # Identify numeric columns to aggregate (exclude grouping keys)
    skip_cols = {'model', 'fraction', 'seed'}
    numeric_cols = [c for c in df.columns
                    if c not in skip_cols and df[c].dtype.kind in ('f', 'i')]
    # String columns to take first non-null value
    str_cols = [c for c in df.columns
                if c not in skip_cols and c not in numeric_cols]

    for model in df['model'].unique():
        for frac in df['fraction'].unique():
            subset = df[(df['model'] == model) & (df['fraction'] == frac)]
            if len(subset) == 0:
                continue

            record = {'model': model, 'fraction': frac, 'n_runs': len(subset)}
            for col in numeric_cols:
                record[f'{col}_mean'] = subset[col].mean()
                record[f'{col}_std'] = subset[col].std()
            for col in str_cols:
                vals = subset[col].dropna()
                record[col] = vals.iloc[0] if len(vals) > 0 else ''
            agg_records.append(record)

    return pd.DataFrame(agg_records)


def plot_metric_vs_fraction(df_agg: pd.DataFrame, output_path: Path,
                            mean_col: str, std_col: str,
                            ylabel: str, title: str,
                            baseline: float = None, baseline_label: str = 'Calo baseline'):
    """Generic metric vs training fraction plot (classification or regression)."""
    fig, ax = plt.subplots(figsize=(12, 8))
    fractions = sorted(df_agg['fraction'].unique())
    plot_order = ['ft', 'fx', 'fs', 'it']

    for model in plot_order:
        if model not in df_agg['model'].values:
            continue
        cfg = MODEL_CONFIG[model]
        model_data = df_agg[df_agg['model'] == model].sort_values('fraction')

        ax.errorbar(
            model_data['fraction'],
            model_data[mean_col],
            yerr=model_data[std_col],
            marker=cfg['marker'],
            linestyle='-',
            linewidth=2,
            markersize=8,
            capsize=5,
            capthick=2,
            label=cfg['name'],
            color=cfg['color'],
        )

    if baseline is not None:
        ax.axhline(baseline, color='black', linestyle='--', linewidth=1.8,
                   label=f'{baseline_label} ({baseline:.2f})')

    ax.set_xlabel('Training Dataset Percentage (%)', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=12, framealpha=0.9)
    ax.set_xticks(fractions)
    ax.set_xticklabels([f'{x}%' for x in fractions], rotation=45, ha='right')
    ax.tick_params(axis='both', labelsize=12)

    fig.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def _npz_event_count(data_dir: str, split: str = 'train', key: str = 'tracks') -> int:
    """Number of events in <data_dir>/<split>.npz[key], read from the .npy header
    only (no full-array load). Returns 0 if unavailable."""
    if not data_dir:
        return 0
    npz = Path(data_dir) / f'{split}.npz'
    if not npz.exists():
        return 0
    import zipfile
    from numpy.lib import format as npf
    try:
        with zipfile.ZipFile(npz) as z, z.open(f'{key}.npy') as f:
            ver = npf.read_magic(f)
            read_header = (npf.read_array_header_1_0 if ver == (1, 0)
                           else npf.read_array_header_2_0)
            shape, _, _ = read_header(f)
        return int(shape[0])
    except (KeyError, OSError, ValueError):
        return 0


def compute_training_events(run_config_path: Path, fraction_pct: float) -> int:
    """Compute the effective number of training events for a single run.

    Supports three sampling specifications (per dataset entry):
      - dsid_sampling.train: {dsid: count, ...}   (sm_mc style)
      - event_sampling.train: int                 (exotic_mc / non-DSID style)
      - sampling.train.fraction: float            (per-fraction Format 2/3)

    All counts are scaled by data.train_data_fraction (floor-rounded per
    dataset, matching the multi_dataset_loader). Falls back to fraction_pct/100
    if train_data_fraction is absent. Returns total events summed over datasets.
    """
    with open(run_config_path) as f:
        cfg = yaml.safe_load(f) or {}
    data_cfg = cfg.get('data', {}) or {}
    frac = data_cfg.get('train_data_fraction')
    if frac is None:
        frac = fraction_pct / 100.0
    frac = float(frac)

    total = 0
    for ds in data_cfg.get('datasets', []) or []:
        # 1) dsid_sampling.train (sm_mc style)
        dsid_train = (ds.get('dsid_sampling') or {}).get('train') or {}
        if dsid_train:
            for v in dsid_train.values():
                try:
                    total += floor(int(v) * frac)
                except (TypeError, ValueError):
                    continue
            continue

        # 2) event_sampling.train (exotic_mc / non-DSID style)
        es = ds.get('event_sampling')
        if isinstance(es, dict) and es.get('train') is not None:
            try:
                total += floor(int(es['train']) * frac)
                continue
            except (TypeError, ValueError):
                pass
        elif isinstance(es, (int, float)):
            try:
                total += floor(int(es) * frac)
                continue
            except (TypeError, ValueError):
                pass

        # 3) sampling.train.{offset,limit,fraction} (Format 3, e.g. GW): the scan
        #    writes the scaled fraction directly here, so resolve it against the
        #    absolute train-set size read from the npz header.
        samp = (ds.get('sampling') or {}).get('train') or {}
        if 'fraction' in samp:
            n = _npz_event_count(ds.get('data_dir', ''))
            if n:
                offset, limit = float(samp.get('offset', 0.0)), float(samp.get('limit', 1.0))
                rng = int(n * (offset + limit)) - int(n * offset)
                total += floor(rng * float(samp['fraction']))
    return total


def collect_training_events(input_dir: Path, fractions: list,
                            n_seeds: int, base_seed: int) -> dict:
    """Build {fraction_pct: training_event_count}.

    Probes the first available run_config for each fraction across model types
    and seeds, so the mapping works regardless of which subset of runs exists.
    Missing fractions are simply omitted.
    """
    events = {}
    for frac in fractions:
        frac_name = f"{frac}p"
        for model_type in ['fx', 'ft', 'fs', 'it']:
            for i in range(n_seeds):
                seed = base_seed + i
                seed_dir = input_dir / model_type / frac_name / f"seed{seed}"
                cfg_path = seed_dir / f"run_config_{model_type}_{frac_name}_seed{seed}.yaml"
                if cfg_path.exists():
                    n = compute_training_events(cfg_path, frac)
                    if n > 0:
                        events[frac] = n
                    break
            if frac in events:
                break
    return events


def _open_final_plots_dir(output_dir: Path, input_dir: Path, fractions: list,
                          n_seeds: int, base_seed: int):
    """Resolve the {fraction: #train_events} map and create final_plots/.

    Shared setup for every task's final_plots block. Returns
    (final_dir, events_map), or (None, None) when the event counts cannot be
    derived (no run_config_*.yaml found) — in which case final_plots is skipped.
    """
    events_map = collect_training_events(input_dir, fractions, n_seeds, base_seed)
    if not events_map:
        print("NOTE: Could not derive training-event counts (no run_config_*.yaml "
              "found). Skipping final_plots/.")
        return None, None
    final_dir = output_dir / 'final_plots'
    final_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nGenerating final_plots/ (training events: "
          f"{ {f: events_map[f] for f in sorted(events_map)} })")
    return final_dir, events_map


def _format_si(x, _pos=None):
    """Tick formatter: 1500000 -> '1.5M', 5000 -> '5K'."""
    if x >= 1e6:
        return f'{x / 1e6:.1f}M'.replace('.0M', 'M')
    if x >= 1e3:
        return f'{x / 1e3:.0f}K'
    return f'{int(x)}'


# Publication-style rcParams for final plots — HEP serif aesthetic
_FINAL_RC = {
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif', 'Liberation Serif', 'Times New Roman',
                   'STIX', 'serif'],
    'mathtext.fontset': 'dejavuserif',
    'font.size': 18,
    'axes.titlesize': 22,
    'axes.labelsize': 22,
    'axes.labelweight': 'bold',
    'axes.linewidth': 1.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'xtick.major.size': 7,
    'ytick.major.size': 7,
    'xtick.major.width': 1.4,
    'ytick.major.width': 1.4,
    'xtick.minor.size': 4,
    'ytick.minor.size': 4,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': False,
    'ytick.right': False,
    'legend.fontsize': 17,
    'legend.frameon': True,
    'legend.framealpha': 0.75,
    'legend.edgecolor': 'none',
    'legend.facecolor': 'white',
    'lines.linewidth': 2.8,
    'lines.markersize': 14,
    'figure.dpi': 110,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
}


def plot_final_metric_vs_events(df_agg: pd.DataFrame, output_path: Path,
                                mean_col: str, std_col: str,
                                ylabel: str, events_map: dict,
                                baseline: float = None,
                                baseline_label: str = 'Calo baseline',
                                y_as_percent: bool = False,
                                percent_xmax: float = 1.0,
                                title: str = None,
                                subtitle: str = None,
                                annotate_endpoints: bool = False,
                                invert_yaxis: bool = False):
    """Publication-quality plot: metric vs # of training events, with error bands.

    Aesthetics: large fonts, log-x with K/M tick labels, semi-transparent error
    bands instead of error bars, no in-figure annotation of 'weighted/unweighted'.

    Args:
        y_as_percent: If True, format y-axis ticks with a '%' suffix.
        percent_xmax: Denominator for the percent formatter (only when
            y_as_percent=True). Use 1.0 for fraction data in [0,1] (e.g. accuracy)
            and 100.0 for data already expressed in percent (e.g. MRE values).
        invert_yaxis: If True, flip the y-axis so smaller values sit at the top.
            Use for "lower-is-better" metrics (e.g. MAE [GeV], MRE %) so that,
            visually, higher position = better and curves rise to the right with
            more data, while real (positive) values stay on the ticks.
    """
    from matplotlib.ticker import FuncFormatter, LogLocator, PercentFormatter

    plot_order = ['ft', 'fx', 'fs', 'it']

    with plt.rc_context(_FINAL_RC):
        fig, ax = plt.subplots(figsize=(11, 8))

        y_lo_data, y_hi_data = np.inf, -np.inf

        for model in plot_order:
            if model not in df_agg['model'].values:
                continue
            cfg = MODEL_CONFIG[model]
            model_data = df_agg[df_agg['model'] == model].sort_values('fraction')

            # Filter rows with a known event count and a non-nan mean
            fracs = model_data['fraction'].values
            keep = np.array([f in events_map for f in fracs])
            if not keep.any():
                continue
            model_data = model_data.iloc[keep]
            x = np.array([events_map[f] for f in model_data['fraction']], dtype=float)
            y = model_data[mean_col].to_numpy(dtype=float)
            yerr = model_data[std_col].to_numpy(dtype=float)
            mask = ~np.isnan(y)
            if not mask.any():
                continue
            x, y, yerr = x[mask], y[mask], np.where(np.isnan(yerr[mask]), 0.0, yerr[mask])

            order = np.argsort(x)
            x, y, yerr = x[order], y[order], yerr[order]

            y_lo_data = min(y_lo_data, float(np.min(y - yerr)))
            y_hi_data = max(y_hi_data, float(np.max(y + yerr)))

            ax.plot(x, y, marker=cfg['marker'], linestyle='-',
                    color=cfg['color'], label=cfg['name'],
                    markerfacecolor='white',
                    markeredgecolor=cfg['color'],
                    markeredgewidth=2.4,
                    zorder=3)
            ax.fill_between(x, y - yerr, y + yerr,
                            color=cfg['color'], alpha=0.22, linewidth=0, zorder=2)

            # Endpoint value annotation
            if annotate_endpoints and len(x) > 0:
                last_x, last_y = float(x[-1]), float(y[-1])
                label = (f'{last_y * 100:.1f}%' if y_as_percent
                         else f'{last_y:.3g}')
                ax.annotate(label,
                            xy=(last_x, last_y),
                            xytext=(10, 0), textcoords='offset points',
                            color=cfg['color'], fontsize=14,
                            fontweight='bold', va='center', ha='left',
                            zorder=4)

        if baseline is not None and np.isfinite(baseline):
            ax.axhline(baseline, color='black', linestyle='--', linewidth=2.0,
                       label=baseline_label, zorder=1)
            y_lo_data = min(y_lo_data, baseline)
            y_hi_data = max(y_hi_data, baseline)

        ax.set_xscale('log')
        ax.set_xlabel('Number of Training Events', labelpad=10)
        ax.set_ylabel(ylabel, labelpad=10)
        # Title (+ optional italic grey subtitle stacked just above the axes)
        if title and subtitle:
            ax.set_title(title, fontsize=24, fontweight='bold', pad=36)
            ax.annotate(subtitle, xy=(0.5, 1.0), xycoords='axes fraction',
                        xytext=(0, 8), textcoords='offset points',
                        ha='center', va='bottom',
                        fontsize=17, color='#555555', style='italic',
                        annotation_clip=False)
        elif title:
            ax.set_title(title, pad=15)
        ax.grid(True, which='major', alpha=0.35, linewidth=1.0)
        ax.grid(True, which='minor', alpha=0.15, linewidth=0.6)
        ax.xaxis.set_major_formatter(FuncFormatter(_format_si))
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1,
                                              numticks=12))

        # Y-axis: percentage formatting + headroom (avoid markers touching top)
        if y_as_percent:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=percent_xmax, decimals=0))

        if np.isfinite(y_lo_data) and np.isfinite(y_hi_data) and y_hi_data > y_lo_data:
            span = y_hi_data - y_lo_data
            ax.set_ylim(y_lo_data - 0.08 * span, y_hi_data + 0.12 * span)

        # Flip y so lower (better) values sit at the top: "higher position = better"
        if invert_yaxis:
            ax.invert_yaxis()

        # Margin on x: extra room on the right for endpoint annotations
        ax.margins(x=0.10 if annotate_endpoints else 0.04)

        # Modern legend: hollow markers carry through naturally; rcParams handle the rest
        ax.legend(loc='best', handlelength=2.6, borderpad=0.7,
                  labelspacing=0.6, fancybox=True)
        fig.tight_layout(pad=1.2)
        fig.savefig(output_path, pad_inches=0.25)
        plt.close(fig)
    print(f"Saved: {output_path}")


def load_all_training_logs(input_dir: Path, model_types: list, fractions: list,
                           n_seeds: int, base_seed: int) -> dict:
    """Load all training logs for specified models."""
    logs = {}
    for model in model_types:
        logs[model] = {}
        model_dir = input_dir / model
        for frac in fractions:
            logs[model][frac] = []
            for i in range(n_seeds):
                seed = base_seed + i
                log_path = (model_dir / f"{frac}p" / f"seed{seed}"
                            / "training" / "training_log.json")
                log_data = load_training_log(log_path)
                if log_data:
                    logs[model][frac].append(log_data)
    return logs


def compute_mean_and_std_curves(logs_list: list, key: str) -> tuple:
    """Compute mean and std curves from multiple training logs."""
    if not logs_list:
        return None, None, None
    curves = [log.get(key, []) for log in logs_list if log.get(key)]
    if not curves:
        return None, None, None
    min_len = min(len(c) for c in curves)
    curves = np.array([c[:min_len] for c in curves])
    return np.arange(1, min_len + 1), np.mean(curves, axis=0), np.std(curves, axis=0)


def plot_loss_vs_epoch(logs: dict, fractions: list, output_path: Path,
                       loss_key: str = 'train_losses', ylabel: str = 'Loss',
                       title: str = 'Training Loss vs Epochs',
                       max_epochs: int = None):
    """Plot any per-epoch metric (loss or MAE) for fx, ft, fs models."""
    fig, ax = plt.subplots(figsize=(14, 7))

    import matplotlib.cm as cm
    sorted_fractions = sorted(fractions, reverse=True)
    n_fractions = len(sorted_fractions)
    cmap = cm.get_cmap('tab10') if n_fractions <= 10 else cm.get_cmap('tab20')
    frac_colors = {frac: cmap(i / max(n_fractions - 1, 1))
                   for i, frac in enumerate(sorted_fractions)}

    linestyle_map = {'fx': ':', 'ft': '-', 'fs': '--'}
    marker_map = {'fx': 's', 'ft': 'o', 'fs': 'v'}

    for frac in sorted_fractions:
        color = frac_colors.get(frac, 'gray')
        for model in ['fx', 'ft', 'fs']:
            if model not in logs or frac not in logs[model]:
                continue
            epochs, mean_curve, std_curve = compute_mean_and_std_curves(
                logs[model][frac], loss_key)
            if epochs is None:
                continue
            if max_epochs and max_epochs > 0 and len(epochs) > max_epochs:
                epochs = epochs[:max_epochs]
                mean_curve = mean_curve[:max_epochs]
                std_curve = std_curve[:max_epochs]

            ax.plot(epochs, mean_curve,
                    color=color, linestyle=linestyle_map[model],
                    marker=marker_map[model],
                    markevery=max(len(epochs) // 15, 1),
                    markersize=5, linewidth=1.5, alpha=0.9,
                    label=f"{frac}% | {MODEL_CONFIG[model]['name']}")
            ax.fill_between(epochs, mean_curve - std_curve, mean_curve + std_curve,
                            color=color, alpha=0.15)

    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    n_entries = len(sorted_fractions) * 3
    ax.legend(title='Data Size | Model', fontsize=9, framealpha=0.9,
              loc='upper right', ncol=3 if n_entries > 12 else 2)
    ax.tick_params(axis='both', labelsize=10)

    fig.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fractions = [float(f) for f in args.fractions.split(',')]

    print("=" * 60)
    print("Fraction Scan Results Summary")
    print("=" * 60)
    print(f"Input directory:  {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Fractions:        {fractions}")
    print(f"Seeds:            {args.base_seed} to {args.base_seed + args.n_seeds - 1}")

    # Auto-detect task type
    task_type = detect_task_type(input_dir, fractions, args.n_seeds,
                                 args.base_seed, args.eval_subdir)
    print(f"Task type:        {task_type.upper()} (auto-detected)")
    print("=" * 60)

    # Collect and aggregate
    print("\nCollecting results...")
    df = collect_results(input_dir, fractions, args.n_seeds, args.base_seed,
                         args.eval_subdir, task_type=task_type)
    if df.empty:
        print("ERROR: No results found!")
        return
    print(f"Found {len(df)} individual runs")

    df.to_csv(output_dir / 'summary.csv', index=False)
    print(f"Saved: {output_dir / 'summary.csv'}")

    print("\nAggregating results...")
    df_agg = aggregate_results(df)
    df_agg.to_csv(output_dir / 'summary_aggregated.csv', index=False)
    print(f"Saved: {output_dir / 'summary_aggregated.csv'}")

    # Print summary table
    print("\n" + "=" * 60)
    if task_type == 'multitask':
        print("Aggregated Results (Test Classification Accuracy)")
        print("=" * 60)
        if 'test_clf_accuracy_mean' in df_agg.columns:
            pivot = df_agg.pivot(index='fraction', columns='model', values='test_clf_accuracy_mean')
            print(pivot.to_string())
    elif task_type == 'regression':
        print("Aggregated Results (Best Val MAE)")
        print("=" * 60)
        pivot = df_agg.pivot(index='fraction', columns='model', values='best_val_mae_mean')
        print(pivot.to_string())
    else:
        print("Aggregated Results (Best Val Accuracy)")
        print("=" * 60)
        pivot = df_agg.pivot(index='fraction', columns='model', values='best_val_acc_mean')
        print(pivot.to_string())

    # Load optional baseline (calo_baseline.json) — traditional calorimeter
    # leading-jet pT reconstruction. Only defined for leading-jet pT.
    baseline_mre, baseline_mre_trimmed = None, None
    baseline_mae, baseline_mae_trimmed = None, None
    if args.baseline_file:
        with open(args.baseline_file) as f:
            bl = json.load(f)
        combined = bl.get('combined', {})
        baseline_mre         = combined.get('mre_physical')
        baseline_mre_trimmed = combined.get('mre_physical_trimmed')
        baseline_mae         = combined.get('mae_physical')
        baseline_mae_trimmed = combined.get('mae_physical_trimmed')
        print(f"Calo baseline loaded: MAE={baseline_mae:.2f} GeV  "
              f"MRE={baseline_mre:.2f}%")

    # Generate scaling plots
    print("\n" + "=" * 60)
    print("Generating plots...")
    print("=" * 60)

    if task_type == 'multitask':
        # Discover target keys from DataFrame columns
        multitask_keys = _get_multitask_target_keys(
            input_dir, fractions, args.n_seeds, args.base_seed, args.eval_subdir)

        # --- Classification subplots ---
        clf_dir = output_dir / 'classification'
        clf_dir.mkdir(parents=True, exist_ok=True)
        if 'test_clf_accuracy_mean' in df_agg.columns:
            plot_metric_vs_fraction(
                df_agg, clf_dir / 'test_accuracy_vs_fraction.png',
                mean_col='test_clf_accuracy_mean', std_col='test_clf_accuracy_std',
                ylabel='Test Classification Accuracy',
                title='Classification Accuracy vs Training Data Fraction')
        for suffix, label in [('_unweighted', ' (Unweighted)'), ('_weighted', ' (Weighted)')]:
            col = f'test_clf_accuracy{suffix}_mean'
            if col in df_agg.columns and df_agg[col].notna().any():
                plot_metric_vs_fraction(
                    df_agg, clf_dir / f'test_accuracy{suffix}_vs_fraction.png',
                    mean_col=col, std_col=f'test_clf_accuracy{suffix}_std',
                    ylabel=f'Test Classification Accuracy{label}',
                    title=f'Classification Accuracy{label} vs Training Data Fraction')

        # --- Per-target regression subplots ---
        for key in multitask_keys:
            target_dir = output_dir / 'regression' / key
            target_dir.mkdir(parents=True, exist_ok=True)

            # Resolve unit label for this target
            unit = ''
            unit_col = f'test_{key}_unit'
            if unit_col in df_agg.columns:
                unit_vals = df_agg[unit_col].dropna()
                if len(unit_vals) > 0:
                    unit = str(unit_vals.iloc[0])
            unit_label = f' ({unit})' if unit else ''

            # Helper to plot a metric if data exists
            def _plot(fname, mean_col, std_col, ylabel, title, **kw):
                if mean_col in df_agg.columns and df_agg[mean_col].notna().any():
                    plot_metric_vs_fraction(
                        df_agg, target_dir / fname,
                        mean_col=mean_col, std_col=std_col,
                        ylabel=ylabel, title=title, **kw)

            # Basic metrics
            _plot('test_mae_vs_fraction.png',
                  f'test_{key}_mae_mean', f'test_{key}_mae_std',
                  f'Test MAE ({key})', f'{key}: Test MAE vs Fraction')

            _plot('test_r2_vs_fraction.png',
                  f'test_{key}_r2_mean', f'test_{key}_r2_std',
                  f'Test R² ({key})', f'{key}: Test R² vs Fraction')

            _plot('test_rmse_vs_fraction.png',
                  f'test_{key}_rmse_mean', f'test_{key}_rmse_std',
                  f'Test RMSE ({key})', f'{key}: Test RMSE vs Fraction')

            # Physical-space metrics
            _plot('test_mae_physical_vs_fraction.png',
                  f'test_{key}_mae_physical_mean', f'test_{key}_mae_physical_std',
                  f'Test MAE{unit_label} — Physical ({key})',
                  f'{key}: Test MAE{unit_label} vs Fraction (Physical)')

            _plot('test_rmse_physical_vs_fraction.png',
                  f'test_{key}_rmse_physical_mean', f'test_{key}_rmse_physical_std',
                  f'Test RMSE{unit_label} — Physical ({key})',
                  f'{key}: Test RMSE{unit_label} vs Fraction (Physical)')

            _plot('test_r2_physical_vs_fraction.png',
                  f'test_{key}_r2_physical_mean', f'test_{key}_r2_physical_std',
                  f'Test R² — Physical ({key})',
                  f'{key}: Test R² vs Fraction (Physical)')

            _plot('test_mae_physical_trimmed_vs_fraction.png',
                  f'test_{key}_mae_physical_trimmed_mean', f'test_{key}_mae_physical_trimmed_std',
                  f'Test MAE{unit_label} — Physical Trimmed ({key})',
                  f'{key}: Test MAE{unit_label} vs Fraction (Physical, Trimmed ±0.5%)')

            # MRE (mean relative error)
            _plot('test_mre_physical_vs_fraction.png',
                  f'test_{key}_mre_physical_mean', f'test_{key}_mre_physical_std',
                  f'Test Mean Relative Error (%) ({key})',
                  f'{key}: Test MRE vs Fraction (Physical)',
                  baseline=baseline_mre)

            _plot('test_mre_physical_trimmed_vs_fraction.png',
                  f'test_{key}_mre_physical_trimmed_mean', f'test_{key}_mre_physical_trimmed_std',
                  f'Test MRE (%) — Trimmed ({key})',
                  f'{key}: Test MRE vs Fraction (Physical, Trimmed ±0.5%)',
                  baseline=baseline_mre_trimmed)

            # Weighted metrics
            _plot('test_mae_weighted_vs_fraction.png',
                  f'test_{key}_mae_weighted_mean', f'test_{key}_mae_weighted_std',
                  f'Test MAE — Weighted ({key})',
                  f'{key}: Test MAE (Weighted) vs Fraction')

            _plot('test_rmse_weighted_vs_fraction.png',
                  f'test_{key}_rmse_weighted_mean', f'test_{key}_rmse_weighted_std',
                  f'Test RMSE — Weighted ({key})',
                  f'{key}: Test RMSE (Weighted) vs Fraction')

            # Val metrics
            _plot('val_mae_physical_vs_fraction.png',
                  f'val_{key}_mae_physical_mean', f'val_{key}_mae_physical_std',
                  f'Val MAE{unit_label} — Physical ({key})',
                  f'{key}: Val MAE{unit_label} vs Fraction (Physical)')

            _plot('val_mae_physical_trimmed_vs_fraction.png',
                  f'val_{key}_mae_physical_trimmed_mean', f'val_{key}_mae_physical_trimmed_std',
                  f'Val MAE{unit_label} — Physical Trimmed ({key})',
                  f'{key}: Val MAE{unit_label} vs Fraction (Physical, Trimmed ±0.5%)')

            _plot('val_mae_weighted_vs_fraction.png',
                  f'val_{key}_mae_weighted_mean', f'val_{key}_mae_weighted_std',
                  f'Val MAE — Weighted ({key})',
                  f'{key}: Val MAE (Weighted) vs Fraction')

        # Test loss (combined)
        plot_metric_vs_fraction(
            df_agg, output_dir / 'test_loss_vs_fraction.png',
            mean_col='test_loss_mean', std_col='test_loss_std',
            ylabel='Test Loss',
            title='Test Loss vs Training Data Fraction')

        # --- final_plots/: one "higher-is-better" figure per task head ---
        # b-tag accuracy (%) + R² for each regression target.
        final_dir, events_map = _open_final_plots_dir(
            output_dir, input_dir, fractions, args.n_seeds, args.base_seed)
        if final_dir is not None:

            # Pretty labels for known regression targets (fallback: prettify key)
            TARGET_LABELS = {
                'leading_jet_pt': r'Leading-jet $p_T$',
                'leading_jet_m':  'Leading-jet Mass',
            }

            # 1) b-tag classification accuracy (higher better, %)
            if _has_column(df_agg, 'test_clf_accuracy_unweighted_mean'):
                plot_final_metric_vs_events(
                    df_agg, final_dir / 'test_btag_accuracy_vs_events.png',
                    mean_col='test_clf_accuracy_unweighted_mean',
                    std_col='test_clf_accuracy_unweighted_std',
                    ylabel='b-tag Test Accuracy', events_map=events_map,
                    y_as_percent=True,
                    title='b-tag Accuracy vs Training Data Size')

            # 2) MAE [physical units] for each regression target, with the y-axis
            #    inverted so "higher position = lower error = better" (consistent
            #    with the accuracy plots) while keeping real GeV values on the ticks.
            for key in multitask_keys:
                label = TARGET_LABELS.get(key, key.replace('_', ' ').title())
                # Resolve physical unit for this target (e.g. 'GeV')
                unit = ''
                unit_col = f'test_{key}_unit'
                if unit_col in df_agg.columns and df_agg[unit_col].notna().any():
                    unit = str(df_agg[unit_col].dropna().iloc[0])
                unit_label = f' [{unit}]' if unit else ''

                phys_col = f'test_{key}_mae_physical_mean'
                norm_col = f'test_{key}_mae_mean'
                col = phys_col if _has_column(df_agg, phys_col) else norm_col
                # Calo baseline only applies to leading-jet pT (physical-scale MAE)
                kw = {}
                if 'pt' in key and col == phys_col and baseline_mae is not None:
                    kw = dict(baseline=baseline_mae, baseline_label='Calo reco')
                if _has_column(df_agg, col):
                    plot_final_metric_vs_events(
                        df_agg, final_dir / f'test_{key}_mae_vs_events.png',
                        mean_col=col, std_col=col.replace('_mean', '_std'),
                        ylabel=f'{label} Test MAE{unit_label}', events_map=events_map,
                        title=f'{label} MAE vs Training Data Size',
                        invert_yaxis=True, **kw)

            # 3) MRE (%) for each regression target — same "lower-is-better"
            #    treatment (inverted axis) but scale-free, %-formatted ticks.
            for key in multitask_keys:
                label = TARGET_LABELS.get(key, key.replace('_', ' ').title())
                mre_col = f'test_{key}_mre_physical_mean'
                if not _has_column(df_agg, mre_col):
                    continue
                # Calo MRE baseline only applies to leading-jet pT
                kw = {}
                if 'pt' in key and baseline_mre is not None:
                    kw = dict(baseline=baseline_mre, baseline_label='Calo reco')
                plot_final_metric_vs_events(
                    df_agg, final_dir / f'test_{key}_mre_vs_events.png',
                    mean_col=mre_col, std_col=mre_col.replace('_mean', '_std'),
                    ylabel=f'{label} Test MRE', events_map=events_map,
                    y_as_percent=True, percent_xmax=100.0,
                    title=f'{label} MRE vs Training Data Size',
                    invert_yaxis=True, **kw)

    elif task_type == 'regression':
        # Unit suffix for physical-scale plots (empty when target_unit absent)
        target_unit = ''
        if 'target_unit' in df_agg.columns and df_agg['target_unit'].notna().any():
            target_unit = df_agg['target_unit'].dropna().iloc[0]
        unit_label = f' ({target_unit})' if target_unit else ''

        # Per-fraction summary plots. Specs whose mean_col is missing/all-nan
        # are silently skipped by _emit_plot_specs.
        REG_SUMMARY_SPECS = [
            dict(filename='val_mae_vs_fraction.png',
                 mean_col='best_val_mae_mean', ylabel='Best Validation MAE',
                 title='Validation MAE vs Training Data Fraction'),
            dict(filename='test_mae_vs_fraction.png',
                 mean_col='test_mae_mean', ylabel='Test MAE',
                 title='Test MAE vs Training Data Fraction'),
            dict(filename='test_r2_vs_fraction.png',
                 mean_col='test_r2_mean', ylabel='Test R²',
                 title='Test R² vs Training Data Fraction'),
            # Weighted
            dict(filename='test_mae_weighted_vs_fraction.png',
                 mean_col='test_mae_weighted_mean', ylabel='Test MAE (Weighted)',
                 title='Test MAE (Weighted) vs Training Data Fraction'),
            dict(filename='test_rmse_weighted_vs_fraction.png',
                 mean_col='test_rmse_weighted_mean', ylabel='Test RMSE (Weighted)',
                 title='Test RMSE (Weighted) vs Training Data Fraction'),
            # Physical-space
            dict(filename='test_mae_physical_vs_fraction.png',
                 mean_col='test_mae_physical_mean',
                 ylabel=f'Test MAE{unit_label} — Physical Scale',
                 title=f'Test MAE{unit_label} vs Training Data Fraction (Physical Scale)'),
            dict(filename='test_rmse_physical_vs_fraction.png',
                 mean_col='test_rmse_physical_mean',
                 ylabel=f'Test RMSE{unit_label} — Physical Scale',
                 title=f'Test RMSE{unit_label} vs Training Data Fraction (Physical Scale)'),
            dict(filename='test_r2_physical_vs_fraction.png',
                 mean_col='test_r2_physical_mean', ylabel='Test R² — Physical Scale',
                 title='Test R² vs Training Data Fraction (Physical Scale)'),
            dict(filename='test_mae_physical_trimmed_vs_fraction.png',
                 mean_col='test_mae_physical_trimmed_mean',
                 ylabel=f'Test MAE{unit_label} — Physical Scale (Trimmed ±0.5%)',
                 title=f'Test MAE{unit_label} vs Training Data Fraction (Physical Scale, Trimmed ±0.5%)'),
            dict(filename='test_mre_physical_vs_fraction.png',
                 mean_col='test_mre_physical_mean',
                 ylabel='Test Mean Relative Error (%)',
                 title='Test Mean Relative Error vs Training Data Fraction (Physical Scale)',
                 baseline=baseline_mre),
            dict(filename='test_mre_physical_trimmed_vs_fraction.png',
                 mean_col='test_mre_physical_trimmed_mean',
                 ylabel='Test Mean Relative Error (%) — Trimmed ±0.5%',
                 title='Test Mean Relative Error vs Training Data Fraction (Physical Scale, Trimmed ±0.5%)',
                 baseline=baseline_mre_trimmed),
            dict(filename='val_mae_physical_vs_fraction.png',
                 mean_col='val_mae_physical_mean',
                 ylabel=f'Val MAE{unit_label} — Physical Scale',
                 title=f'Val MAE{unit_label} vs Training Data Fraction (Physical Scale)'),
            dict(filename='val_mae_physical_trimmed_vs_fraction.png',
                 mean_col='val_mae_physical_trimmed_mean',
                 ylabel=f'Val MAE{unit_label} — Physical Scale (Trimmed ±0.5%)',
                 title=f'Val MAE{unit_label} vs Training Data Fraction (Physical Scale, Trimmed ±0.5%)'),
            dict(filename='val_mae_weighted_vs_fraction.png',
                 mean_col='val_mae_weighted_mean', ylabel='Val MAE (Weighted)',
                 title='Val MAE (Weighted) vs Training Data Fraction'),
        ]
        _emit_plot_specs(REG_SUMMARY_SPECS, df_agg, plot_metric_vs_fraction, output_dir)

        # --- final_plots/: publication-quality (events x-axis, error bands) ---
        final_dir, events_map = _open_final_plots_dir(
            output_dir, input_dir, fractions, args.n_seeds, args.base_seed)
        if final_dir is not None:

            # Re-derive unit label using bracket form for final plots
            unit_label_brk = f' [{target_unit}]' if target_unit else ''

            # Prefer physical-scale metrics; otherwise fall back to normalized
            if _has_column(df_agg, 'test_mae_physical_mean'):
                REG_FINAL_SPECS = [
                    dict(filename='test_mae_physical_vs_events.png',
                         mean_col='test_mae_physical_mean',
                         ylabel=f'Test MAE{unit_label_brk}',
                         title='Test MAE vs Training Data Size'),
                    dict(filename='test_mae_physical_trimmed_vs_events.png',
                         mean_col='test_mae_physical_trimmed_mean',
                         ylabel=f'Test MAE{unit_label_brk}',
                         title='Test MAE (Trimmed) vs Training Data Size'),
                    dict(filename='test_mre_physical_vs_events.png',
                         mean_col='test_mre_physical_mean',
                         ylabel='Test Mean Relative Error (%)',
                         title='Test MRE vs Training Data Size',
                         baseline=baseline_mre),
                    dict(filename='test_mre_physical_trimmed_vs_events.png',
                         mean_col='test_mre_physical_trimmed_mean',
                         ylabel='Test Mean Relative Error (%)',
                         title='Test MRE (Trimmed) vs Training Data Size',
                         baseline=baseline_mre_trimmed),
                    dict(filename='test_r2_physical_vs_events.png',
                         mean_col='test_r2_physical_mean', ylabel='Test R²',
                         title='Test R² vs Training Data Size'),
                ]
            else:
                # Normalized-scale fallback (e.g. binned regression like flooding):
                # MAE has no physical unit, so keep "higher-is-better" framing by
                # inverting its y-axis; bin_accuracy (when present) is a fraction.
                REG_FINAL_SPECS = [
                    dict(filename='test_bin_accuracy_vs_events.png',
                         mean_col='test_bin_accuracy_mean', ylabel='Test Bin Accuracy',
                         title='Test Bin Accuracy vs Training Data Size',
                         y_as_percent=True),
                    dict(filename='test_mae_vs_events.png',
                         mean_col='test_mae_mean', ylabel='Test MAE',
                         title='Test MAE vs Training Data Size',
                         invert_yaxis=True),
                    dict(filename='test_r2_vs_events.png',
                         mean_col='test_r2_mean', ylabel='Test R²',
                         title='Test R² vs Training Data Size'),
                ]
            _emit_plot_specs(REG_FINAL_SPECS, df_agg, plot_final_metric_vs_events,
                             final_dir, events_map=events_map)
    else:
        # vs-fraction summary plots
        CLF_SUMMARY_SPECS = [
            dict(filename='val_acc_vs_fraction.png',
                 mean_col='best_val_acc_mean', ylabel='Best Validation Accuracy',
                 title='Validation Accuracy vs Training Data Fraction'),
            dict(filename='test_acc_weighted_vs_fraction.png',
                 mean_col='test_acc_weighted_mean', ylabel='Test Accuracy (Weighted)',
                 title='Test Accuracy (Weighted) vs Training Data Fraction'),
            dict(filename='test_acc_unweighted_vs_fraction.png',
                 mean_col='test_acc_unweighted_mean', ylabel='Test Accuracy (Unweighted)',
                 title='Test Accuracy (Unweighted) vs Training Data Fraction'),
        ]
        _emit_plot_specs(CLF_SUMMARY_SPECS, df_agg, plot_metric_vs_fraction, output_dir)

        # --- final_plots/: publication-quality (events x-axis, error bands) ---
        final_dir, events_map = _open_final_plots_dir(
            output_dir, input_dir, fractions, args.n_seeds, args.base_seed)
        if final_dir is not None:

            subtitle = detect_classification_subtitle(
                input_dir, fractions, args.n_seeds, args.base_seed, args.eval_subdir)

            # Prefer test acc (unweighted); fall back to best val acc
            CLF_FINAL_SPECS = [
                dict(filename='test_acc_vs_events.png',
                     mean_col='test_acc_unweighted_mean', ylabel='Test Accuracy',
                     title='Test Accuracy vs Training Data Size'),
                dict(filename='val_acc_vs_events.png',
                     mean_col='best_val_acc_mean', ylabel='Validation Accuracy',
                     title='Validation Accuracy vs Training Data Size'),
            ]
            # Only the first available one is emitted (matches the prior elif logic)
            for spec in CLF_FINAL_SPECS:
                if _has_column(df_agg, spec['mean_col']):
                    _emit_plot_specs(
                        [spec], df_agg, plot_final_metric_vs_events, final_dir,
                        events_map=events_map, y_as_percent=True, subtitle=subtitle)
                    break

    # Loss / MAE vs epoch curves (shared: fx, ft, fs)
    print("\nLoading training logs for epoch curves...")
    logs = load_all_training_logs(input_dir, ['fx', 'ft', 'fs'],
                                  fractions, args.n_seeds, args.base_seed)

    plot_loss_vs_epoch(logs, fractions, output_dir / 'train_loss_vs_epoch.png',
                       loss_key='train_losses', ylabel='Loss',
                       title='Training Loss vs Epochs',
                       max_epochs=args.max_plot_epochs)

    plot_loss_vs_epoch(logs, fractions, output_dir / 'val_loss_vs_epoch.png',
                       loss_key='val_losses', ylabel='Loss',
                       title='Validation Loss vs Epochs',
                       max_epochs=args.max_plot_epochs)

    if task_type == 'regression':
        plot_loss_vs_epoch(logs, fractions, output_dir / 'val_mae_vs_epoch.png',
                           loss_key='val_maes', ylabel='MAE',
                           title='Validation MAE vs Epochs',
                           max_epochs=args.max_plot_epochs)

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == '__main__':
    main()
