#!/usr/bin/env python
"""
Analyze downstream task hyperparameter search results.

Usage:
    python scripts/analyze_downstream_results.py \
        --search-dir runs/downstream_search \
        --output-dir results/downstream_search
"""

import argparse
import sys
import json
import pandas as pd
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))


def extract_params_from_config_name(config_name: str) -> dict:
    """Extract hyperparameters from config name."""
    parts = config_name.split('_')
    params = {}

    i = 0
    while i < len(parts):
        part = parts[i]

        if part in ['frozen', 'finetune']:
            params['freeze_encoder'] = (part == 'frozen')
            i += 1

        elif part == 'linear':
            params['head_arch'] = 'linear'
            i += 1

        elif part.startswith('mlp'):
            # Extract MLP architecture (e.g., 'mlp128' or 'mlp256_128')
            arch_parts = [part[3:]]  # Remove 'mlp' prefix
            while i + 1 < len(parts) and parts[i+1].isdigit():
                arch_parts.append(parts[i+1])
                i += 1
            params['head_arch'] = f"mlp_{'+'.join(arch_parts)}"
            i += 1

        elif part.startswith('hlr'):
            params['head_lr'] = float(part[3:])
            i += 1

        elif part.startswith('elr'):
            params['encoder_lr'] = float(part[3:])
            i += 1

        elif part.startswith('bs'):
            params['batch_size'] = int(part[2:])
            i += 1

        elif part == 'balanced':
            params['balance_classes'] = True
            i += 1

        elif part.startswith('drop'):
            params['dropout'] = float(part[4:])
            i += 1

        elif part.startswith('sub'):
            params['data_subset'] = int(part[3:])
            i += 1

        else:
            i += 1

    # Set defaults if not found
    params.setdefault('balance_classes', False)
    params.setdefault('dropout', 0.0)
    params.setdefault('encoder_lr', None)

    return params


def load_training_results(run_dir: Path) -> dict:
    """Load training results from run directory."""
    training_log = run_dir / 'training' / 'training_log.json'

    if not training_log.exists():
        return None

    with open(training_log, 'r') as f:
        log_data = json.load(f)

    # Extract best epoch metrics
    best_epoch = log_data.get('best_epoch', -1)

    results = {
        'best_epoch': best_epoch,
        'train_loss': log_data['epoch_losses']['train'][-1] if log_data['epoch_losses']['train'] else None,
        'val_loss': log_data['epoch_losses']['val'][-1] if log_data['epoch_losses']['val'] else None,
        'best_val_loss': log_data.get('best_val_loss', None),
    }

    # Extract accuracy if available
    if 'train' in log_data.get('epoch_metrics', {}):
        train_metrics = log_data['epoch_metrics']['train']
        if 'accuracy' in train_metrics and train_metrics['accuracy']:
            results['train_accuracy'] = train_metrics['accuracy'][-1]

    if 'val' in log_data.get('epoch_metrics', {}):
        val_metrics = log_data['epoch_metrics']['val']
        if 'accuracy' in val_metrics and val_metrics['accuracy']:
            results['val_accuracy'] = val_metrics['accuracy'][-1]
            # Get best validation accuracy
            if best_epoch > 0 and best_epoch <= len(val_metrics['accuracy']):
                results['best_val_accuracy'] = val_metrics['accuracy'][best_epoch - 1]

    return results


def load_evaluation_results(run_dir: Path) -> dict:
    """Load evaluation results from run directory."""
    eval_results_file = run_dir / 'evaluations' / 'evaluation_results.json'

    if not eval_results_file.exists():
        return None

    with open(eval_results_file, 'r') as f:
        eval_data = json.load(f)

    results = {
        'test_loss': eval_data.get('test_loss', None),
        'test_accuracy': eval_data.get('overall_accuracy', None),
    }

    # Extract per-class metrics averages
    if 'per_class_metrics' in eval_data:
        per_class = eval_data['per_class_metrics']

        # Calculate macro-averaged metrics
        if 'precision' in per_class:
            results['test_precision_macro'] = sum(per_class['precision'].values()) / len(per_class['precision'])
        if 'recall' in per_class:
            results['test_recall_macro'] = sum(per_class['recall'].values()) / len(per_class['recall'])
        if 'f1' in per_class:
            results['test_f1_macro'] = sum(per_class['f1'].values()) / len(per_class['f1'])

    return results


def analyze_downstream_results(search_dir: Path, output_dir: Path):
    """
    Analyze downstream task hyperparameter search results.

    Args:
        search_dir: Directory containing run subdirectories
        output_dir: Directory to save analysis results
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"Analyzing downstream search results from: {search_dir}")
    print(f"{'='*80}\n")

    # Find all run directories
    run_dirs = [d for d in search_dir.iterdir() if d.is_dir()]

    if not run_dirs:
        print(f"No run directories found in {search_dir}")
        return

    print(f"Found {len(run_dirs)} runs\n")

    # Collect all results
    all_results = []

    for run_dir in run_dirs:
        config_name = run_dir.name

        # Extract parameters from config name
        params = extract_params_from_config_name(config_name)

        # Load training results
        train_results = load_training_results(run_dir)
        if train_results is None:
            print(f"Warning: No training results found for {config_name}")
            continue

        # Load evaluation results
        eval_results = load_evaluation_results(run_dir)
        if eval_results is None:
            print(f"Warning: No evaluation results found for {config_name}")

        # Combine all results
        result = {
            'config_name': config_name,
            **params,
            **train_results,
            **(eval_results if eval_results else {})
        }

        all_results.append(result)

    if not all_results:
        print("No results to analyze")
        return

    # Convert to DataFrame
    df = pd.DataFrame(all_results)

    # Save full results
    full_results_file = output_dir / 'full_results.csv'
    df.to_csv(full_results_file, index=False)
    print(f"✓ Saved full results: {full_results_file}")

    # Group by configuration (excluding data_subset) and compute statistics
    group_cols = [col for col in df.columns if col not in [
        'config_name', 'data_subset', 'best_epoch', 'train_loss', 'val_loss', 'train_accuracy', 'val_accuracy',
        'best_val_loss', 'best_val_accuracy', 'test_loss', 'test_accuracy',
        'test_precision_macro', 'test_recall_macro', 'test_f1_macro'
    ]]

    if 'data_subset' in df.columns:
        # Group by hyperparameters and compute mean ± std across data subsets
        metric_cols = ['best_val_loss', 'best_val_accuracy', 'test_loss', 'test_accuracy',
                      'test_precision_macro', 'test_recall_macro', 'test_f1_macro']
        metric_cols = [col for col in metric_cols if col in df.columns]

        grouped = df.groupby(group_cols)[metric_cols].agg(['mean', 'std', 'count'])
        grouped.columns = ['_'.join(col).strip() for col in grouped.columns.values]
        grouped = grouped.reset_index()

        summary_file = output_dir / 'summary.csv'
        grouped.to_csv(summary_file, index=False)
        print(f"✓ Saved summary (mean±std across data subsets): {summary_file}")

        # Generate text report
        _generate_text_report(grouped, output_dir, metric_cols)

    else:
        print("No data_subset column found, skipping aggregation")

    print(f"\n{'='*80}")
    print(f"Analysis complete!")
    print(f"{'='*80}\n")


def _generate_text_report(summary_df: pd.DataFrame, output_dir: Path, metric_cols: list):
    """Generate human-readable text report with top configurations."""
    report_file = output_dir / 'report.txt'

    with open(report_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("Downstream Task Hyperparameter Search Results\n")
        f.write("=" * 80 + "\n\n")

        # Sort by test accuracy (if available) or validation loss
        if 'test_accuracy_mean' in summary_df.columns:
            sort_col = 'test_accuracy_mean'
            ascending = False
            f.write("Top 10 Configurations (by Test Accuracy)\n")
        else:
            sort_col = 'best_val_loss_mean'
            ascending = True
            f.write("Top 10 Configurations (by Validation Loss)\n")

        f.write("=" * 80 + "\n\n")

        top_configs = summary_df.sort_values(sort_col, ascending=ascending).head(10)

        for idx, row in top_configs.iterrows():
            f.write(f"Rank {idx + 1}\n")
            f.write("-" * 80 + "\n")

            # Configuration
            f.write("Configuration:\n")
            config_cols = [col for col in row.index if not any(
                col.endswith(suffix) for suffix in ['_mean', '_std', '_count']
            )]
            for col in config_cols:
                f.write(f"  {col}: {row[col]}\n")

            # Metrics
            f.write("\nMetrics:\n")
            for metric in metric_cols:
                mean_col = f"{metric}_mean"
                std_col = f"{metric}_std"
                if mean_col in row.index and std_col in row.index:
                    mean_val = row[mean_col]
                    std_val = row[std_col]
                    if pd.notna(mean_val) and pd.notna(std_val):
                        f.write(f"  {metric}: {mean_val:.6f} ± {std_val:.6f}\n")

            f.write("\n")

    print(f"✓ Saved text report: {report_file}")


def main():
    parser = argparse.ArgumentParser(description='Analyze downstream task hyperparameter search results')
    parser.add_argument('--search-dir', default='runs/downstream_search',
                       help='Directory containing run subdirectories')
    parser.add_argument('--output-dir', default='results/downstream_search',
                       help='Output directory for analysis results')

    args = parser.parse_args()

    search_dir = Path(args.search_dir)
    output_dir = Path(args.output_dir)

    if not search_dir.exists():
        print(f"Error: Search directory not found: {search_dir}")
        sys.exit(1)

    analyze_downstream_results(search_dir, output_dir)


if __name__ == '__main__':
    main()
