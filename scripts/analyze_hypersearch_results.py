#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Analyze hyperparameter search results - simplified version.

Extracts training metrics from all runs and generates summary tables.

Usage:
    python scripts/analyze_hypersearch_results.py --stage 1
    python scripts/analyze_hypersearch_results.py --stage 2
    python scripts/analyze_hypersearch_results.py --stage 3
"""

import argparse
import json
import pandas as pd
from pathlib import Path
import yaml


def extract_results_from_run(run_dir):
    """Extract training metrics from a single run directory."""
    log_path = run_dir / 'training' / 'training_log.json'
    config_path = run_dir / 'config.yaml'

    if not log_path.exists() or not config_path.exists():
        return None

    try:
        # Load training log
        with open(log_path, 'r') as f:
            log = json.load(f)

        # Load config
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        # Extract key info
        result = {
            'run_name': run_dir.name,
            'config_name': config['name'],

            # Training parameters
            'learning_rate': config['training']['learning_rate'],
            'batch_size': config['training']['batch_size'],
            'seed': config['data']['random_seed'],

            # Model parameters
            'latent_dim': config['model']['latent_dim'],
            'encoder_layers': str(config['model']['encoder_layers']),
            'decoder_layers': str(config['model'].get('decoder_layers', config['model']['encoder_layers'][::-1])),
            'dropout': str(config['model']['dropout']),

            # Training metrics
            'best_train_loss': log.get('best_train_loss'),
            'best_val_loss': log.get('best_val_loss'),
            'best_epoch': log.get('best_epoch'),
            'total_epochs': len(log.get('train_losses', [])),
        }

        return result

    except Exception as e:
        print(f"⚠️  Error processing {run_dir.name}: {e}")
        return None


def analyze_stage(stage, runs_dir='runs/hypersearch'):
    """Analyze all runs for a given stage."""
    stage_patterns = {
        1: ['stage1_lr_scan', 'stage1_mixed'],
        2: ['stage2_architecture', 'stage2_mixed'],
        3: ['stage3_finetune', 'stage3_mixed']
    }

    runs_base = Path(runs_dir)
    all_run_dirs = []

    # Check all possible directories for this stage
    for pattern in stage_patterns[stage]:
        stage_dir = runs_base / pattern
        if stage_dir.exists():
            run_dirs = [d for d in stage_dir.iterdir() if d.is_dir() and (d / 'training').exists()]
            all_run_dirs.extend(run_dirs)
            if run_dirs:
                print(f"Found {len(run_dirs)} runs in {stage_dir}")

    if not all_run_dirs:
        print(f"❌ No training runs found for stage {stage}")
        print(f"   Checked directories: {', '.join(stage_patterns[stage])}")
        return None

    print(f"Total: {len(all_run_dirs)} runs for stage {stage}")

    # Extract results from each run
    results = []
    for run_dir in all_run_dirs:
        result = extract_results_from_run(run_dir)
        if result:
            results.append(result)

    if not results:
        print("❌ No valid results found")
        return None

    df = pd.DataFrame(results)

    # Sort by validation loss (ascending)
    df = df.sort_values('best_val_loss')

    return df


def compute_summary_stats(df):
    """Compute mean ± std across seeds for each configuration."""
    # Group by all config params except seed
    group_cols = [col for col in df.columns
                  if col not in ['run_name', 'config_name', 'seed',
                                'best_train_loss', 'best_val_loss',
                                'best_epoch', 'total_epochs']]

    if not group_cols:
        print("⚠️  No grouping columns found, returning full results")
        return df

    # Aggregate metrics
    summary = df.groupby(group_cols, as_index=False).agg({
        'best_train_loss': ['mean', 'std', 'count'],
        'best_val_loss': ['mean', 'std'],
        'best_epoch': ['mean', 'std'],
        'total_epochs': ['mean', 'std']
    })

    # Flatten column names - handle MultiIndex columns
    if isinstance(summary.columns, pd.MultiIndex):
        summary.columns = ['_'.join(str(col).strip() for col in cols if col != '').strip('_')
                          for cols in summary.columns.values]

    # Rename columns to ensure consistent naming
    rename_map = {}
    for col in summary.columns:
        if col.endswith('_mean') or col.endswith('_std') or col.endswith('_count'):
            continue
        # Keep non-aggregated columns as-is (these are the grouping columns)

    # Sort by mean validation loss
    if 'best_val_loss_mean' in summary.columns:
        summary = summary.sort_values('best_val_loss_mean')
    else:
        # Fallback if no aggregation happened (single seed per config)
        summary = summary.sort_values('best_val_loss')

    return summary


def save_results(df, summary, output_dir, stage):
    """Save results to CSV files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save full results
    full_path = output_dir / f'stage{stage}_full_results.csv'
    df.to_csv(full_path, index=False, float_format='%.6f')
    print(f"✓ Saved full results to {full_path}")

    # Save summary (mean ± std)
    summary_path = output_dir / f'stage{stage}_summary.csv'
    summary.to_csv(summary_path, index=False, float_format='%.6f')
    print(f"✓ Saved summary to {summary_path}")

    # Generate text report
    report_path = output_dir / f'stage{stage}_report.txt'
    with open(report_path, 'w') as f:
        f.write(f"STAGE {stage} HYPERPARAMETER SEARCH RESULTS\n")
        f.write(f"{'='*80}\n\n")
        f.write(f"Total configurations: {len(summary)}\n")
        f.write(f"Total runs: {len(df)}\n\n")
        f.write(f"TOP 10 CONFIGURATIONS (by mean validation loss):\n")
        f.write(f"{'-'*80}\n\n")

        for idx, row in summary.head(10).iterrows():
            f.write(f"Rank {idx + 1}:\n")
            if 'best_val_loss_mean' in row:
                f.write(f"  Val Loss: {row['best_val_loss_mean']:.6f} ± {row['best_val_loss_std']:.6f}\n")
                f.write(f"  Train Loss: {row['best_train_loss_mean']:.6f} ± {row['best_train_loss_std']:.6f}\n")
                f.write(f"  Best Epoch: {row['best_epoch_mean']:.1f} ± {row['best_epoch_std']:.1f}\n")
            else:
                f.write(f"  Val Loss: {row['best_val_loss']:.6f}\n")
                f.write(f"  Train Loss: {row['best_train_loss']:.6f}\n")
                f.write(f"  Best Epoch: {row['best_epoch']:.0f}\n")

            # Print all config params
            for col in row.index:
                if not col.endswith(('_mean', '_std', '_count')):
                    f.write(f"  {col}: {row[col]}\n")
            f.write("\n")

    print(f"✓ Saved report to {report_path}")


def print_summary(summary, n=10):
    """Print top N configurations to console."""
    print(f"\n{'='*80}")
    print(f"TOP {n} CONFIGURATIONS (sorted by validation loss)")
    print(f"{'='*80}\n")

    for idx, row in summary.head(n).iterrows():
        print(f"Rank {idx + 1}:")

        if 'best_val_loss_mean' in row:
            print(f"  Val Loss: {row['best_val_loss_mean']:.6f} ± {row['best_val_loss_std']:.6f}")
            print(f"  Train Loss: {row['best_train_loss_mean']:.6f} ± {row['best_train_loss_std']:.6f}")
            print(f"  Best Epoch: {row['best_epoch_mean']:.1f} ± {row['best_epoch_std']:.1f}")
            print(f"  Runs: {int(row['best_train_loss_count'])}")
        else:
            print(f"  Val Loss: {row['best_val_loss']:.6f}")
            print(f"  Train Loss: {row['best_train_loss']:.6f}")
            print(f"  Best Epoch: {row['best_epoch']:.0f}")

        # Print key parameters
        if 'learning_rate' in row:
            print(f"  LR: {row['learning_rate']}")
        if 'batch_size' in row:
            print(f"  Batch: {int(row['batch_size'])}")
        if 'encoder_layers' in row:
            print(f"  Encoder: {row['encoder_layers']}")
        if 'decoder_layers' in row:
            print(f"  Decoder: {row['decoder_layers']}")
        if 'latent_dim' in row:
            print(f"  Latent: {int(row['latent_dim'])}")

        print()


def main():
    parser = argparse.ArgumentParser(description="Analyze hyperparameter search results")
    parser.add_argument('--stage', type=int, required=True, choices=[1, 2, 3],
                       help='Stage number to analyze')
    parser.add_argument('--runs-dir', type=str, default='runs/hypersearch',
                       help='Directory containing training runs')
    parser.add_argument('--output-dir', type=str, default='results/hypersearch',
                       help='Directory to save analysis results')
    parser.add_argument('--top-n', type=int, default=10,
                       help='Number of top configurations to display')

    args = parser.parse_args()

    print(f"\n{'='*80}")
    print(f"ANALYZING STAGE {args.stage} RESULTS")
    print(f"{'='*80}\n")

    # Analyze runs
    df = analyze_stage(args.stage, args.runs_dir)

    if df is None:
        return

    print(f"Loaded {len(df)} runs")

    # Compute summary statistics across seeds
    summary = compute_summary_stats(df)

    # Save results
    save_results(df, summary, args.output_dir, args.stage)

    # Print top configs
    print_summary(summary, n=args.top_n)

    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*80}\n")
    print(f"Results saved to: {args.output_dir}")
    print(f"  - Full results: stage{args.stage}_full_results.csv")
    print(f"  - Summary: stage{args.stage}_summary.csv")
    print(f"  - Report: stage{args.stage}_report.txt")


if __name__ == '__main__':
    main()
