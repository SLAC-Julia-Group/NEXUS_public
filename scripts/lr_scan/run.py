#!/usr/bin/env python3
"""
Learning Rate Scan - Interactive Version

Scans learning rates for 4 model types (fx, ft, fs, it) using 4 GPUs with dynamic work queue.
Each model processes all (LR config x seed) tasks in parallel across 4 GPUs, maximizing
GPU utilization through automatic load balancing.

The downstream task is selected via --task <slug>; the config-template bundle for each
slug lives in src/utils/scan_utils/task_registry.py (shared with fraction_scan).

Usage:
    # fx linear-probe LR scan for sm_mc on the Transformer backbone:
    python scripts/lr_scan/run.py --task sm_mc --model-types fx --n-seeds 1 --hidden-layers linear --batch-size 4096 --train-fraction 0.3 --pretrained-run-dir runs/pretrain_scan/transformer_base_final/transformer_base_lr3.00e-04_seed43 --output-name sm_mc_transformer_base_fx

    python scripts/lr_scan/run.py
    python scripts/lr_scan/run.py --task sm_mc --model-types fx --n-seeds 1 --dry-run
    python scripts/lr_scan/run.py --output-name sm_mc_classification_3m_model_128_64_hidden_drop_0.1 --pretrained-run-dir pretrained_backbones/3.3M_unsym_backbone --hidden-layers 128,64 --head-dropout 0.1 --head-weight-decay 1e-3 --encoder-weight-decay 1e-3
"""

import argparse
import subprocess
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from typing import List, Dict, Tuple, Any
from multiprocessing import Manager

# Add src directory to path for shared utilities
src_dir = Path(__file__).parent.parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

# Import shared utilities
from utils.scan_utils.config_modifier import modify_downstream_config
from utils.scan_utils.task_registry import TASK_CONFIGS, DEFAULT_TASK
from utils.scan_utils.validators import (
    validate_model_types,
    validate_pretrained_paths,
    warn_if_config_mismatch
)


# ==============================================================================
# CONFIGURATION
# ==============================================================================

DEFAULT_N_SEEDS = 3
DEFAULT_BASE_SEED = 42
DEFAULT_TRAIN_FRACTION = 1.0
DEFAULT_OUTPUT_NAME = "sm_mc_classification_3m_model"
DEFAULT_MAX_EPOCHS = 500
DEFAULT_PRETRAINED_RUN_DIR = "runs/hypersearch/stage2_mixed/deep_encoder2_lat128_dropprogressive_seed42"
NUM_GPUS = 4

# Task -> config-template registry lives in utils.scan_utils.task_registry
# (shared with fraction_scan). Selected per-run via --task.

# Learning rate configurations
# fx/it: frozen encoder, only head_lr matters (encoder_lr will be set to same value)
# fs: fresh start, both lrs set to same value
# ft: fine-tuned, head_lr = ratio * encoder_lr
LR_CONFIGS = {
    'fx': {
        'head_lrs': [1e-1, 1e-2, 1e-3, 1e-4],
        'ratios': [1],  # encoder_lr = head_lr (although frozen)
    },
    'it': {
        'head_lrs': [5e-1, 1e-1, 5e-2, 1e-2, 1e-3, 1e-4],
        'ratios': [1],  # encoder_lr = head_lr (although frozen)
    },
    'fs': {
        'head_lrs': [1e-1, 5e-2, 1e-2, 5e-3, 1e-3, 1e-4],
        'ratios': [1],  # encoder_lr = head_lr (training from scratch)
    },
    'ft': {
        'head_lrs': [4e-2, 1e-2, 5e-3, 2.5e-3, 1e-3],
        'ratios': [100, 10],  # head_lr = ratio * encoder_lr
    },
}

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def format_lr(lr: float) -> str:
    """Format learning rate for directory naming (e.g., 5e-01, 1e-03)."""
    if lr >= 1:
        return f"{lr:.0e}".replace('+', '')
    else:
        return f"{lr:.0e}".replace('-0', '-')


def parse_hidden_layers(hidden_layers_arg: str) -> list:
    """
    Parse hidden_layers argument string.

    Args:
        hidden_layers_arg: String from command line. Options:
            - None or 'template': Keep template setting (return None)
            - '' or 'linear': Linear probe (return [])
            - '128,64': MLP with layers [128, 64]

    Returns:
        None (keep template), [] (linear probe), or list of ints
    """
    if hidden_layers_arg is None or hidden_layers_arg.lower() == 'template':
        return None  # Keep template setting
    if hidden_layers_arg == '' or hidden_layers_arg.lower() == 'linear':
        return []  # Linear probe
    # Parse comma-separated integers
    return [int(x.strip()) for x in hidden_layers_arg.split(',')]


def parse_head_dropout(dropout_arg: str):
    """
    Parse head_dropout argument string.

    Args:
        dropout_arg: String from command line. Options:
            - None or 'template': Keep template setting (return None)
            - '0.1': Single dropout rate for all layers
            - '0.1,0.2': Per-layer dropout rates

    Returns:
        None (keep template), float (uniform dropout), or list of floats (per-layer)
    """
    if dropout_arg is None or dropout_arg.lower() == 'template':
        return None  # Keep template setting
    # Check if it contains comma (list) or not (single value)
    if ',' in dropout_arg:
        return [float(x.strip()) for x in dropout_arg.split(',')]
    return float(dropout_arg)


def get_lr_configs_for_model(model_type: str) -> List[Dict[str, Any]]:
    """Get all LR configurations for a model type."""
    configs = []
    model_config = LR_CONFIGS[model_type]

    for head_lr in model_config['head_lrs']:
        for ratio in model_config['ratios']:
            encoder_lr = head_lr / ratio
            configs.append({
                'head_lr': head_lr,
                'encoder_lr': encoder_lr,
                'ratio': ratio,
            })
    return configs


def get_lr_dir_name(model_type: str, lr_config: Dict[str, Any]) -> str:
    """Get directory name for an LR configuration."""
    if model_type == 'ft':
        return f"hlr_{format_lr(lr_config['head_lr'])}_ratio{lr_config['ratio']}"
    else:
        return f"lr_{format_lr(lr_config['head_lr'])}"


# Config modification now handled by shared utility (scan_utils/config_modifier.py)
# This wrapper maintains backward compatibility
def modify_config_text(config_text: str, run_name: str, head_lr: float,
                       encoder_lr: float, train_fraction: float, seed: int,
                       max_epochs: int, pretrained_model: str, pretrained_config: str,
                       hidden_layers: list = None, head_dropout = None,
                       head_weight_decay: float = 0.0, encoder_weight_decay: float = 0.0,
                       batch_size: int = None) -> str:
    """Modify config text using shared utility."""
    return modify_downstream_config(
        config_text=config_text,
        run_name=run_name,
        seed=seed,
        pretrained_model_path=pretrained_model,
        pretrained_config_path=pretrained_config,
        train_data_fraction=train_fraction,
        head_learning_rate=head_lr,
        encoder_learning_rate=encoder_lr,
        epochs=max_epochs,
        hidden_layers=hidden_layers,
        head_dropout=head_dropout,
        head_weight_decay=head_weight_decay,
        encoder_weight_decay=encoder_weight_decay,
        batch_size=batch_size
    )


def run_single_lr_training(args_tuple: Tuple) -> Tuple[str, str, int, str]:
    """Run training for a single LR configuration and seed."""
    (model_type, lr_config, seed, gpu_id, base_output_dir,
     config_path, train_fraction, output_name, max_epochs,
     pretrained_model_path, pretrained_config_path, hidden_layers, head_dropout,
     head_weight_decay, encoder_weight_decay, batch_size, force) = args_tuple

    lr_dir_name = get_lr_dir_name(model_type, lr_config)

    # Create directories
    seed_dir = Path(base_output_dir) / model_type / lr_dir_name / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    # Skip-existing: a finished run already has its best_model.keras (unless --force).
    if not force and (seed_dir / "training" / "best_model.keras").exists():
        return (model_type, lr_dir_name, seed, "CACHED")

    # Create run-specific config
    config_filename = f"run_config_{model_type}_{lr_dir_name}_seed{seed}.yaml"
    run_config = seed_dir / config_filename
    run_name = f"lr_scan/{output_name}/{model_type}/{lr_dir_name}/seed{seed}"

    # Read original config
    with open(config_path, 'r') as f:
        config_text = f.read()

    # Modify config
    config_text = modify_config_text(
        config_text, run_name,
        lr_config['head_lr'], lr_config['encoder_lr'],
        train_fraction, seed, max_epochs,
        str(pretrained_model_path), str(pretrained_config_path),
        hidden_layers=hidden_layers,
        head_dropout=head_dropout,
        head_weight_decay=head_weight_decay,
        encoder_weight_decay=encoder_weight_decay,
        batch_size=batch_size
    )

    with open(run_config, 'w') as f:
        f.write(config_text)

    # Set environment
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    env['TF_CPP_MIN_LOG_LEVEL'] = '2'

    # Run training only (no evaluation as per user request)
    train_log = seed_dir / "train.log"
    try:
        with open(train_log, 'w') as log_f:
            result = subprocess.run(
                [sys.executable, "scripts/train_downstream.py", "--config", str(run_config)],
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                cwd=Path(__file__).parent.parent.parent,
            )
        if result.returncode != 0:
            return (model_type, lr_dir_name, seed, "TRAIN_FAILED")
    except Exception as e:
        return (model_type, lr_dir_name, seed, f"TRAIN_ERROR: {e}")

    return (model_type, lr_dir_name, seed, "SUCCESS")


def run_task_with_gpu_pool(args_tuple: Tuple) -> Tuple[str, str, int, str]:
    """
    Run a single training task with GPU from pool.
    Acquires GPU from queue, runs training, then returns GPU to queue.
    """
    (model_type, lr_config, seed, gpu_queue, base_output_dir,
     config_path, train_fraction, output_name, max_epochs,
     pretrained_model_path, pretrained_config_path, hidden_layers, head_dropout,
     head_weight_decay, encoder_weight_decay, batch_size, force) = args_tuple

    # Acquire GPU from pool (blocks until GPU available)
    gpu_id = gpu_queue.get()
    lr_dir_name = get_lr_dir_name(model_type, lr_config)

    try:
        print(f"    [GPU {gpu_id}] {lr_dir_name} seed{seed}...")

        # Run training
        result = run_single_lr_training((
            model_type, lr_config, seed, gpu_id, base_output_dir,
            config_path, train_fraction, output_name, max_epochs,
            pretrained_model_path, pretrained_config_path, hidden_layers, head_dropout,
            head_weight_decay, encoder_weight_decay, batch_size, force
        ))

        # Print completion status
        status = result[3]
        if status == "SUCCESS":
            print(f"    [GPU {gpu_id}] OK {lr_dir_name} seed{seed}")
        elif status == "CACHED":
            print(f"    [GPU {gpu_id}] CACHED {lr_dir_name} seed{seed} (skipped)")
        else:
            print(f"    [GPU {gpu_id}] FAIL {lr_dir_name} seed{seed}: {status}")

        return result
    finally:
        # Always return GPU to pool
        gpu_queue.put(gpu_id)


def run_model_lr_scan(model_type: str, n_seeds: int, base_seed: int,
                      base_output_dir: str, train_fraction: float,
                      output_name: str, max_epochs: int,
                      pretrained_model_path: str, pretrained_config_path: str,
                      config_templates: Dict[str, str],
                      hidden_layers: list = None, head_dropout = None,
                      head_weight_decay: float = 0.0, encoder_weight_decay: float = 0.0,
                      batch_size: int = None, force: bool = False) -> List[Tuple]:
    """Run LR scan for a single model type using dynamic GPU work queue."""
    config_path = config_templates[model_type]
    lr_configs = get_lr_configs_for_model(model_type)

    # Flatten workload: create all (lr_config, seed) task pairs
    all_tasks = []
    for lr_config in lr_configs:
        for seed_idx in range(n_seeds):
            seed = base_seed + seed_idx
            all_tasks.append((lr_config, seed))

    total_tasks = len(all_tasks)
    print(f"\n{'='*60}")
    print(f"Scanning {model_type.upper()}: {len(lr_configs)} LR configs x {n_seeds} seeds = {total_tasks} tasks")
    print(f"{'='*60}")

    # Create GPU queue manager
    manager = Manager()
    gpu_queue = manager.Queue()
    for gpu_id in range(NUM_GPUS):
        gpu_queue.put(gpu_id)

    all_results = []
    completed_tasks = 0

    # Submit all tasks to executor with dynamic GPU allocation
    with ProcessPoolExecutor(max_workers=NUM_GPUS) as executor:
        futures = {}
        for lr_config, seed in all_tasks:
            future = executor.submit(
                run_task_with_gpu_pool,
                (model_type, lr_config, seed, gpu_queue, base_output_dir,
                 config_path, train_fraction, output_name, max_epochs,
                 pretrained_model_path, pretrained_config_path, hidden_layers, head_dropout,
                 head_weight_decay, encoder_weight_decay, batch_size, force)
            )
            futures[future] = (lr_config, seed)

        # Collect results as they complete
        for future in as_completed(futures):
            lr_config, seed = futures[future]
            try:
                result = future.result()
                all_results.append(result)
                completed_tasks += 1
                print(f"    Progress: {completed_tasks}/{total_tasks} tasks completed")
            except Exception as e:
                lr_dir_name = get_lr_dir_name(model_type, lr_config)
                print(f"    Error with {lr_dir_name} seed{seed}: {e}")
                all_results.append((model_type, get_lr_dir_name(model_type, lr_config), seed, f"ERROR: {e}"))
                completed_tasks += 1

    return all_results


def print_summary(all_results: List[Tuple]):
    """Print summary of all results."""
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    success = sum(1 for r in all_results if r[3] == "SUCCESS")
    cached = sum(1 for r in all_results if r[3] == "CACHED")
    failed = len(all_results) - success - cached
    print(f"Total: {len(all_results)}, Success: {success}, Cached: {cached}, Failed: {failed}")

    if failed > 0:
        print("\nFailed runs:")
        for r in all_results:
            if r[3] not in ("SUCCESS", "CACHED"):
                print(f"  - {r[0]} {r[1]} seed{r[2]}: {r[3]}")


def main():
    parser = argparse.ArgumentParser(description="Run LR scan using 4 GPUs")
    parser.add_argument("--task", type=str, default=DEFAULT_TASK, choices=sorted(TASK_CONFIGS.keys()),
                        help=f"Downstream task slug — selects the config-template bundle "
                             f"(default: {DEFAULT_TASK}). Available: {sorted(TASK_CONFIGS.keys())}")
    parser.add_argument("--model-types", type=str, default="fx,ft,fs,it",
                        help="Comma-separated model types (default: fx,ft,fs,it)")
    parser.add_argument("--n-seeds", type=int, default=DEFAULT_N_SEEDS,
                        help="Number of seeds per LR config (default: 3)")
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED,
                        help="Base random seed (default: 42)")
    parser.add_argument("--train-fraction", type=float, default=DEFAULT_TRAIN_FRACTION,
                        help="Training data fraction (default: 1.0)")
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS,
                        help="Maximum training epochs (default: 300)")
    parser.add_argument("--output-name", type=str, default=DEFAULT_OUTPUT_NAME,
                        help="Output directory name (default: sm_mc_classification)")
    parser.add_argument("--pretrained-run-dir", type=str, default=DEFAULT_PRETRAINED_RUN_DIR,
                        help="Path to pretrained model run directory (default: deep_encoder2_lat128_dropprogressive_seed42)")
    parser.add_argument("--hidden-layers", type=str, default=None,
                        help="Classification head hidden layers. Options: "
                             "'template' (keep template setting), "
                             "'linear' or '' (linear probe, no hidden layers), "
                             "'128,64' (MLP with layers [128, 64]). Default: template")
    parser.add_argument("--head-dropout", type=str, default=None,
                        help="Classification head dropout rate(s). Options: "
                             "'template' (keep template setting), "
                             "'0.1' (uniform dropout for all layers), "
                             "'0.1,0.2' (per-layer dropout rates). Default: template")
    parser.add_argument("--head-weight-decay", type=float, default=0.0,
                        help="Weight decay (L2 regularization) for classification head. "
                             "Set to 0 to disable (default: 0.0). Typical values: 1e-5, 1e-4, 1e-3, 1e-2")
    parser.add_argument("--encoder-weight-decay", type=float, default=0.0,
                        help="Weight decay (L2 regularization) for encoder. "
                             "Set to 0 to disable (default: 0.0). Typical values: 1e-5, 1e-4, 1e-3, 1e-2")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override training batch_size in the template. The Transformer "
                             "backbone needs a smaller batch than the MLP (e.g. 4096) to fit "
                             "per-track sequence activations. Default: keep template setting.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would be run without executing")
    parser.add_argument("--force", action="store_true",
                        help="Force re-training even if best_model.keras already exists. "
                             "Default: skip any (model_type, lr, seed) already complete on disk.")
    args = parser.parse_args()

    # Parse model types
    model_types = [x.strip() for x in args.model_types.split(",")]

    # Select config-template bundle for the requested task
    config_templates = TASK_CONFIGS[args.task]

    # Validate model types using shared utility
    validate_model_types(model_types, config_templates)

    # Derive and validate pretrained paths using shared utility
    pretrained_run_dir = Path(args.pretrained_run_dir)
    pretrained_model_path, pretrained_config_path = validate_pretrained_paths(pretrained_run_dir)

    print(f"Pretrained model: {pretrained_run_dir.name}")

    # Warn if base config differs from CLI argument
    first_config = list(config_templates.values())[0]
    warn_if_config_mismatch(first_config, pretrained_model_path)

    # Parse hidden_layers argument
    hidden_layers = parse_hidden_layers(args.hidden_layers)

    # Parse head_dropout argument
    head_dropout = parse_head_dropout(args.head_dropout)

    # Setup directories
    base_output_dir = Path("runs/lr_scan") / args.output_name
    results_dir = Path("results/lr_scan") / args.output_name
    base_output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Print configuration
    print("=" * 60)
    print("Learning Rate Scan")
    print("=" * 60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Task:        {args.task}")
    print(f"Model types: {model_types}")
    print(f"Seeds: {args.base_seed} to {args.base_seed + args.n_seeds - 1}")
    print(f"Train fraction: {args.train_fraction}")
    print(f"Max epochs: {args.max_epochs}")
    print(f"Pretrained model: {pretrained_run_dir.name}")
    hidden_layers_str = "template" if hidden_layers is None else ("linear" if hidden_layers == [] else str(hidden_layers))
    print(f"Hidden layers: {hidden_layers_str}")
    head_dropout_str = "template" if head_dropout is None else str(head_dropout)
    print(f"Head dropout: {head_dropout_str}")
    print(f"Batch size: {'template' if args.batch_size is None else args.batch_size}")
    print(f"Head weight decay: {args.head_weight_decay:.2e}")
    print(f"Encoder weight decay: {args.encoder_weight_decay:.2e}")
    print(f"Mode: {'FORCE (re-train all)' if args.force else 'skip-existing (resume)'}")
    print(f"Output: {base_output_dir}")

    # Print LR configs
    for mt in model_types:
        configs = get_lr_configs_for_model(mt)
        print(f"\n  {mt}: {len(configs)} LR configs")
        for cfg in configs:
            if mt == 'ft':
                print(f"    head_lr={cfg['head_lr']:.2e}, encoder_lr={cfg['encoder_lr']:.2e} (ratio={cfg['ratio']})")
            else:
                print(f"    lr={cfg['head_lr']:.2e}")

    total_runs = sum(len(get_lr_configs_for_model(mt)) for mt in model_types) * args.n_seeds
    print(f"\nTotal runs: {total_runs}")
    print("=" * 60)

    if args.dry_run:
        print("\n[DRY RUN] Would run the above configurations.")
        sys.exit(0)

    # Run scans sequentially by model (4 GPUs in parallel within each model)
    all_results = []
    for mt in model_types:
        results = run_model_lr_scan(
            mt, args.n_seeds, args.base_seed,
            str(base_output_dir), args.train_fraction, args.output_name,
            args.max_epochs,
            str(pretrained_model_path), str(pretrained_config_path),
            config_templates,
            batch_size=args.batch_size,
            hidden_layers=hidden_layers,
            head_dropout=head_dropout,
            head_weight_decay=args.head_weight_decay,
            encoder_weight_decay=args.encoder_weight_decay,
            force=args.force
        )
        all_results.extend(results)

    # Summary
    print_summary(all_results)

    # Generate plots
    print("\n" + "=" * 60)
    print("Generating plots...")
    print("=" * 60)

    try:
        subprocess.run([
            sys.executable, "scripts/lr_scan/plot.py",
            "--input-dir", str(base_output_dir),
            "--output-dir", str(results_dir),
            "--n-seeds", str(args.n_seeds),
            "--base-seed", str(args.base_seed)
        ], check=True, cwd=Path(__file__).parent.parent.parent)
        print(f"Plots saved to: {results_dir}")
    except subprocess.CalledProcessError:
        print("Warning: Plot generation failed")
    except FileNotFoundError:
        print("Warning: plot.py not found, skipping plots")

    print("\n" + "=" * 60)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Results: {base_output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
