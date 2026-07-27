#!/usr/bin/env python3
"""
Plot and summarize results from learning rate scan.

Generates:
1. summary.csv - All individual run results
2. summary_aggregated.csv - Mean ± std across seeds
3. {model_type}_lr_scan.png - Per-model LR scan plots (dual y-axis: loss & accuracy)

Usage:
    python scripts/lr_scan/plot.py \
        --input-dir runs/lr_scan/sm_mc_classification \
        --output-dir results/lr_scan/sm_mc_classification
"""

import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Model display names
MODEL_NAMES = {
    'fx': 'Linear Probe',
    'ft': 'Fine-tuned',
    'fs': 'From-scratch',
    'it': 'Randomly-Initialized',
}


def parse_args():
    parser = argparse.ArgumentParser(description='Plot LR scan results')
    parser.add_argument('--input-dir', type=str, required=True,
                        help='Input directory containing model results')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='Output directory for plots and summaries')
    parser.add_argument('--n-seeds', type=int, default=3,
                        help='Number of seeds per configuration')
    parser.add_argument('--base-seed', type=int, default=42,
                        help='Base random seed')
    return parser.parse_args()


def parse_lr_dir_name(dir_name: str, model_type: str) -> dict:
    """Parse LR directory name to extract parameters."""
    if model_type == 'ft':
        # Format: hlr_4e-02_ratio100
        match = re.match(r'hlr_([0-9.e+-]+)_ratio(\d+)', dir_name)
        if match:
            head_lr = float(match.group(1))
            ratio = int(match.group(2))
            return {'head_lr': head_lr, 'ratio': ratio}
    else:
        # Format: lr_5e-01
        match = re.match(r'lr_([0-9.e+-]+)', dir_name)
        if match:
            return {'head_lr': float(match.group(1)), 'ratio': 1}
    return None


def load_training_log(log_path: Path) -> dict:
    """Load training log JSON file."""
    if not log_path.exists():
        return None
    with open(log_path) as f:
        return json.load(f)


def collect_results(input_dir: Path, n_seeds: int, base_seed: int) -> pd.DataFrame:
    """Collect all results into a DataFrame."""
    records = []

    for model_type in ['fx', 'ft', 'fs', 'it']:
        model_dir = input_dir / model_type
        if not model_dir.exists():
            continue

        # Find all LR directories
        for lr_dir in sorted(model_dir.iterdir()):
            if not lr_dir.is_dir():
                continue

            lr_params = parse_lr_dir_name(lr_dir.name, model_type)
            if lr_params is None:
                print(f"WARNING: Could not parse LR dir: {lr_dir.name}")
                continue

            for i in range(n_seeds):
                seed = base_seed + i
                seed_dir = lr_dir / f"seed{seed}"
                if not seed_dir.exists():
                    print(f"WARNING: Seed directory not found: {seed_dir}")
                    continue

                # Load training log
                training_log_path = seed_dir / "training" / "training_log.json"
                training_log = load_training_log(training_log_path)

                record = {
                    'model': model_type,
                    'head_lr': lr_params['head_lr'],
                    'ratio': lr_params['ratio'],
                    'seed': seed,
                    'best_val_acc': None,
                    'best_val_loss': None,
                    'best_epoch': None,
                }

                if training_log:
                    record['best_val_acc'] = training_log.get('best_val_accuracy')
                    record['best_val_loss'] = training_log.get('best_val_loss')
                    record['best_epoch'] = training_log.get('best_epoch')

                records.append(record)

    return pd.DataFrame(records)


def aggregate_results(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate results by model, head_lr, and ratio (mean ± std across seeds)."""
    agg_records = []

    for model in df['model'].unique():
        model_df = df[df['model'] == model]

        for head_lr in model_df['head_lr'].unique():
            for ratio in model_df['ratio'].unique():
                subset = model_df[(model_df['head_lr'] == head_lr) &
                                  (model_df['ratio'] == ratio)]

                if len(subset) == 0:
                    continue

                record = {
                    'model': model,
                    'head_lr': head_lr,
                    'ratio': ratio,
                    'n_runs': len(subset),
                    'val_acc_mean': subset['best_val_acc'].mean(),
                    'val_acc_std': subset['best_val_acc'].std(),
                    'val_loss_mean': subset['best_val_loss'].mean(),
                    'val_loss_std': subset['best_val_loss'].std(),
                }
                agg_records.append(record)

    return pd.DataFrame(agg_records)


def plot_model_lr_scan(model_type: str, df_agg: pd.DataFrame, output_path: Path):
    """Plot LR scan results for a single model (dual y-axis)."""
    model_df = df_agg[df_agg['model'] == model_type].copy()

    if model_df.empty:
        print(f"WARNING: No data for {model_type}")
        return

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    # Colors for val loss (blue) and val acc (green)
    color_loss = 'tab:blue'
    color_acc = 'tab:green'

    if model_type == 'ft':
        # ft model: two groups (ratio=100 solid, ratio=10 dashed)
        linestyles = {100: '-', 10: '--'}
        markers = {100: 'o', 10: 's'}

        for ratio in [100, 10]:
            subset = model_df[model_df['ratio'] == ratio].sort_values('head_lr')
            if subset.empty:
                continue

            ls = linestyles[ratio]
            marker = markers[ratio]

            # Val Loss (left axis)
            ax1.errorbar(
                subset['head_lr'], subset['val_loss_mean'],
                yerr=subset['val_loss_std'],
                color=color_loss, linestyle=ls, marker=marker,
                linewidth=2, markersize=8, capsize=5, capthick=2,
                label=f'Val Loss (ratio={ratio})'
            )

            # Val Acc (right axis)
            ax2.errorbar(
                subset['head_lr'], subset['val_acc_mean'],
                yerr=subset['val_acc_std'],
                color=color_acc, linestyle=ls, marker=marker,
                linewidth=2, markersize=8, capsize=5, capthick=2,
                label=f'Val Acc (ratio={ratio})'
            )
    else:
        # Other models: single group
        subset = model_df.sort_values('head_lr')

        # Val Loss (left axis)
        ax1.errorbar(
            subset['head_lr'], subset['val_loss_mean'],
            yerr=subset['val_loss_std'],
            color=color_loss, linestyle='-', marker='o',
            linewidth=2, markersize=8, capsize=5, capthick=2,
            label='Val Loss'
        )

        # Val Acc (right axis)
        ax2.errorbar(
            subset['head_lr'], subset['val_acc_mean'],
            yerr=subset['val_acc_std'],
            color=color_acc, linestyle='-', marker='s',
            linewidth=2, markersize=8, capsize=5, capthick=2,
            label='Val Acc'
        )

    # Formatting
    ax1.set_xscale('log')
    ax1.set_xlabel('Learning Rate (Head)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Best Validation Loss', fontsize=14, fontweight='bold', color=color_loss)
    ax2.set_ylabel('Best Validation Accuracy', fontsize=14, fontweight='bold', color=color_acc)

    ax1.tick_params(axis='y', labelcolor=color_loss, labelsize=12)
    ax2.tick_params(axis='y', labelcolor=color_acc, labelsize=12)
    ax1.tick_params(axis='x', labelsize=12)

    # Title
    model_name = MODEL_NAMES.get(model_type, model_type)
    ax1.set_title(f'LR Scan: {model_name}', fontsize=16, fontweight='bold', pad=15)

    # Grid
    ax1.grid(True, alpha=0.3)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=11, framealpha=0.9)

    fig.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("LR Scan Results Summary")
    print("=" * 60)
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Seeds: {args.base_seed} to {args.base_seed + args.n_seeds - 1}")
    print("=" * 60)

    # Collect results
    print("\nCollecting results...")
    df = collect_results(input_dir, args.n_seeds, args.base_seed)

    if df.empty:
        print("ERROR: No results found!")
        return

    print(f"Found {len(df)} individual runs")

    # Save individual results
    summary_path = output_dir / 'summary.csv'
    df.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")

    # Aggregate results
    print("\nAggregating results...")
    df_agg = aggregate_results(df)

    # Save aggregated results
    agg_path = output_dir / 'summary_aggregated.csv'
    df_agg.to_csv(agg_path, index=False)
    print(f"Saved: {agg_path}")

    # Print summary table
    print("\n" + "=" * 60)
    print("Aggregated Results")
    print("=" * 60)
    for model in df_agg['model'].unique():
        model_df = df_agg[df_agg['model'] == model]
        print(f"\n{MODEL_NAMES.get(model, model)}:")
        print(model_df[['head_lr', 'ratio', 'val_loss_mean', 'val_loss_std',
                        'val_acc_mean', 'val_acc_std']].to_string(index=False))

    # Generate plots
    print("\n" + "=" * 60)
    print("Generating plots...")
    print("=" * 60)

    for model_type in df_agg['model'].unique():
        plot_path = output_dir / f'{model_type}_lr_scan.png'
        plot_model_lr_scan(model_type, df_agg, plot_path)

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == '__main__':
    main()
