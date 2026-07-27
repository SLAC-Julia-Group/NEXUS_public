#!/usr/bin/env python3
"""
Fraction Scan - Interactive Version

Runs 4 model types (fx, ft, fs, it) in parallel on 4 GPUs with different
training data fractions and random seeds.

Task is selected via --task <slug>; available slugs are defined in TASK_CONFIGS
below (sm_mc, exotic_mc, gw, jet_multitask, jet_btag, jet_pt_regression,
met_regression, flooding_reg).
If --pretrained-run-dir is omitted, DEFAULT_PRETRAINED_RUN_DIR is used.

Usage:
    # SM MC classification
    python scripts/fraction_scan/run.py --task sm_mc --model-types fx,ft,fs --fractions 0.1,1,10,100 --n-seeds 10 --output-name sm_mc_classification_20M_backbone_final
    python scripts/fraction_scan/run.py --task jet_multitask --model-types fx,ft,fs --fractions 0.1,1,10,100 --n-seeds 10 --output-name leading_jet__multitask_20M_backbone_final
    # Exotic-signal classification
    python scripts/fraction_scan/run.py --task exotic_mc --model-types fx,ft,fs --fractions 0.1,1,10,100 --n-seeds 10 --output-name exotic_mc_classification_20M_backbone_final
    # GW 3-signal classification (background / BBH / unexpected)
    python scripts/fraction_scan/run.py --task gw --model-types fx,ft,fs,it --fractions 0.1,1,10,100 --n-seeds 10 --output-name GW_3signal_classification_20M_backbone_final
    # Flooding binned regression (final_plots -> test_mae / test_r2 vs events)
    python scripts/fraction_scan/run.py --task flooding_reg --model-types fx,ft,fs,it --fractions 0.1,1,10,100 --n-seeds 10 --output-name flooding_regression_20M_backbone_final

    # Other tasks
    python scripts/fraction_scan/run.py --task met_regression --n-seeds 5 \
        --output-name met_regression_20M_backbone_0_hidden
    python scripts/fraction_scan/run.py --task jet_btag --n-seeds 3 \
        --output-name leading_jet_btag_classification_20M_backbone_0_hidden
    python scripts/fraction_scan/run.py --task jet_pt_regression --n-seeds 3 \
        --output-name leading_jet_pt_regression_20M_backbone_0_hidden

    # Override pretrained backbone explicitly (e.g. to compare with the old one)
    python scripts/fraction_scan/run.py --task sm_mc \
        --pretrained-run-dir runs/hypersearch/stage2_mixed/deep_encoder2_lat128_dropprogressive_seed42 \
        --output-name sm_mc_classification_old_backbone
"""

import argparse
import subprocess
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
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

NUM_GPUS = 4  # Number of available GPUs

DEFAULT_FRACTIONS = [0.5, 1, 10, 30, 50, 80, 100]  # Percentages
# DEFAULT_FRACTIONS = [100]  # Percentages
DEFAULT_N_SEEDS = 3
DEFAULT_BASE_SEED = 42
DEFAULT_OUTPUT_NAME = "sm_mc_classification_3m_model_0layer"
DEFAULT_MAX_PLOT_EPOCHS = 300  # Maximum epochs to show in loss vs epoch plots (set to 0 for no limit)
DEFAULT_PRETRAINED_RUN_DIR = "pretrained_backbones/3.3M_unsym_backbone_20M_training_events"

# Task -> config-template registry lives in utils.scan_utils.task_registry
# (shared with lr_scan). Add a new task there once; both scans pick it up.


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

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


def run_single_training(args_tuple):
    """Run a single training + evaluation job. Designed for ProcessPoolExecutor.

    Skip-existing behavior (default):
      - If best_model.keras AND evaluation_results.json exist -> fully cached, skip both.
      - If best_model.keras exists but not the eval json -> skip training, re-run eval.
      - Otherwise -> train + eval.

    Modes:
      eval_only=True : never train; re-run eval (reuses existing run_config to
                       preserve the architecture used during training).
      force=True     : ignore caches; re-train + re-eval everything.
    """
    (model_type, frac_pct, seed, gpu_id, base_output_dir, config_path,
     pretrained_model, pretrained_config, hidden_layers, head_dropout,
     head_weight_decay, encoder_weight_decay, eval_only, force) = args_tuple

    frac_dec = frac_pct / 100.0
    frac_name = f"{frac_pct}p"

    seed_dir = Path(base_output_dir) / model_type / frac_name / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    config_filename = f"run_config_{model_type}_{frac_name}_seed{seed}.yaml"
    run_config = seed_dir / config_filename
    model_path = seed_dir / "training" / "best_model.keras"
    eval_results_path = seed_dir / "evaluations" / "evaluation_results.json"
    run_name = f"downstream_fraction_scan/{Path(base_output_dir).name}/{model_type}/{frac_name}/seed{seed}"

    # Determine skip flags
    if force:
        skip_training, skip_eval = False, False
    elif eval_only:
        skip_training, skip_eval = True, False
    else:
        skip_training = model_path.exists()
        skip_eval = skip_training and eval_results_path.exists()

    if skip_training and skip_eval:
        return (model_type, frac_pct, seed, "CACHED")

    # Generate run_config only when training (or when missing, e.g. eval_only on a
    # run that lost its config). Skipping regeneration preserves the architecture
    # used in the original training.
    if skip_training and run_config.exists():
        pass  # reuse existing config
    else:
        with open(config_path, 'r') as f:
            config_text = f.read()

        config_text = modify_downstream_config(
            config_text=config_text,
            run_name=run_name,
            seed=seed,
            pretrained_model_path=pretrained_model,
            pretrained_config_path=pretrained_config,
            train_data_fraction=frac_dec,
            hidden_layers=hidden_layers,
            head_dropout=head_dropout,
            head_weight_decay=head_weight_decay,
            encoder_weight_decay=encoder_weight_decay
        )

        with open(run_config, 'w') as f:
            f.write(config_text)

    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    env['TF_CPP_MIN_LOG_LEVEL'] = '2'

    cwd = Path(__file__).parent.parent.parent

    if not skip_training:
        train_log = seed_dir / "train.log"
        try:
            with open(train_log, 'w') as log_f:
                result = subprocess.run(
                    [sys.executable, "scripts/train_downstream.py", "--config", str(run_config)],
                    env=env, stdout=log_f, stderr=subprocess.STDOUT, cwd=cwd,
                )
            if result.returncode != 0:
                return (model_type, frac_pct, seed, "TRAIN_FAILED")
        except Exception as e:
            return (model_type, frac_pct, seed, f"TRAIN_ERROR: {e}")

    # Eval
    if skip_eval:
        return (model_type, frac_pct, seed, "SUCCESS")

    if not model_path.exists():
        return (model_type, frac_pct, seed, f"EVAL_SKIPPED (no model: {model_path})")

    eval_cmd = [sys.executable, "scripts/evaluate_downstream.py",
                "--config", str(run_config),
                "--model", str(model_path),
                "--output-dir", str(seed_dir / "evaluations")]
    eval_log = seed_dir / "eval.log"
    try:
        with open(eval_log, 'w') as log_f:
            result = subprocess.run(
                eval_cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, cwd=cwd,
            )
        if result.returncode != 0:
            return (model_type, frac_pct, seed, "EVAL_FAILED")
    except Exception as e:
        return (model_type, frac_pct, seed, f"EVAL_ERROR: {e}")

    return (model_type, frac_pct, seed, "SUCCESS")


def run_task_with_gpu_pool(args_tuple):
    """Run a single (fraction, seed) task with dynamic GPU allocation.

    Acquires GPU from shared queue, runs training/eval, then returns GPU to pool.

    Args:
        args_tuple: Tuple of (model_type, frac_pct, seed, gpu_queue,
                             base_output_dir, config_path,
                             pretrained_model, pretrained_config, hidden_layers, head_dropout,
                             head_weight_decay, encoder_weight_decay, eval_only)

    Returns:
        tuple: Result from run_single_training()
    """
    (model_type, frac_pct, seed, gpu_queue, base_output_dir, config_path,
     pretrained_model, pretrained_config, hidden_layers, head_dropout,
     head_weight_decay, encoder_weight_decay, eval_only, force) = args_tuple

    gpu_id = gpu_queue.get()
    try:
        result = run_single_training((
            model_type, frac_pct, seed, gpu_id, base_output_dir, config_path,
            pretrained_model, pretrained_config, hidden_layers, head_dropout,
            head_weight_decay, encoder_weight_decay, eval_only, force
        ))
        return result
    finally:
        gpu_queue.put(gpu_id)


def run_model_fraction_scan(
    model_type,
    fractions,
    n_seeds,
    base_seed,
    gpu_queue,
    base_output_dir,
    config_path,
    pretrained_model_path,
    pretrained_config_path,
    hidden_layers=None,
    head_dropout=None,
    head_weight_decay=0.0,
    encoder_weight_decay=0.0,
    eval_only=False,
    force=False,
):
    """Run fraction scan for a single model type with dynamic GPU allocation.

    Args:
        model_type: Model type identifier (fx, ft, fs, it)
        fractions: List of data fraction percentages to scan
        n_seeds: Number of random seeds to run per fraction
        base_seed: Starting seed value
        gpu_queue: Shared multiprocessing.Queue containing available GPU IDs
        base_output_dir: Base directory for outputs
        config_path: Path to config template
        pretrained_model_path: Path to pretrained model weights
        pretrained_config_path: Path to pretrained model config
        hidden_layers: Optional list of hidden layer sizes (None = use template)
        head_dropout: Optional dropout rate(s) for classification head (None = use template)
        head_weight_decay: Weight decay for classification head (default: 0.0)
        encoder_weight_decay: Weight decay for encoder (default: 0.0)
        eval_only: If True, skip training and only re-run evaluation (default: False)

    Returns:
        list: List of result tuples from all tasks
    """
    if force:
        mode = "FORCE-RETRAIN"
    elif eval_only:
        mode = "EVAL-ONLY"
    else:
        mode = "TRAIN+EVAL (skip-existing)"
    print(f"\n{'='*80}")
    print(f"Running fraction scan for model: {model_type}  [{mode}]")
    print(f"Fractions: {fractions}")
    print(f"Seeds: {n_seeds} (starting from {base_seed})")
    print(f"{'='*80}\n")

    all_tasks = []
    for frac_pct in fractions:
        for i in range(n_seeds):
            seed = base_seed + i
            all_tasks.append((
                model_type, frac_pct, seed, gpu_queue, base_output_dir, config_path,
                pretrained_model_path, pretrained_config_path, hidden_layers, head_dropout,
                head_weight_decay, encoder_weight_decay, eval_only, force
            ))

    total_tasks = len(all_tasks)
    print(f"Total tasks for {model_type}: {total_tasks}")
    print(f"Using dynamic GPU pool with {NUM_GPUS} GPUs\n")

    # 2. Execute tasks with dynamic GPU allocation
    # Use NUM_GPUS workers to maximize parallelism
    with ProcessPoolExecutor(max_workers=NUM_GPUS) as executor:
        futures = []
        for task in all_tasks:
            future = executor.submit(run_task_with_gpu_pool, task)
            futures.append(future)

        # 3. Collect results as they complete
        results = []
        completed_tasks = 0
        for future in as_completed(futures):
            try:
                result = future.result()
                results.append(result)
                completed_tasks += 1

                # Print progress
                model_type_res, frac_pct_res, seed_res, status = result
                if status == "SUCCESS":
                    print(f"  [{model_type}] ✓ Completed {frac_pct_res}% seed{seed_res}")
                elif status == "CACHED":
                    print(f"  [{model_type}] ⊝ Cached    {frac_pct_res}% seed{seed_res} (skipped)")
                else:
                    print(f"  [{model_type}] ✗ Failed {frac_pct_res}% seed{seed_res}: {status}")
                print(f"    Progress: {completed_tasks}/{total_tasks} tasks completed")
            except Exception as e:
                print(f"Task failed with error: {e}")
                # Still append failure result to maintain count
                results.append((model_type, 0, 0, f"EXCEPTION: {e}"))
                completed_tasks += 1
                print(f"    Progress: {completed_tasks}/{total_tasks} tasks completed")

    # 4. Print summary for this model
    total = len(results)
    successes = sum(1 for r in results if r[3] == "SUCCESS")
    cached = sum(1 for r in results if r[3] == "CACHED")
    print(f"\n{model_type} completed: {successes}/{total} ran, {cached} cached")

    return results


def main():
    parser = argparse.ArgumentParser(description="Run fraction scan on 4 GPUs")
    parser.add_argument("--fractions", type=str, default=",".join(map(str, DEFAULT_FRACTIONS)),
                        help="Comma-separated fractions in percent (default: 0.5,1,10,30,50,80,100)")
    parser.add_argument("--n-seeds", type=int, default=DEFAULT_N_SEEDS,
                        help="Number of seeds per fraction (default: 3)")
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED,
                        help="Base random seed (default: 42)")
    parser.add_argument("--output-name", type=str, default=DEFAULT_OUTPUT_NAME,
                        help="Output directory name (default: sm_mc_classification)")
    parser.add_argument("--task", type=str, default=DEFAULT_TASK, choices=sorted(TASK_CONFIGS.keys()),
                        help=f"Downstream task slug — selects the CONFIG_PATHS bundle (default: {DEFAULT_TASK}). "
                             f"Available: {sorted(TASK_CONFIGS.keys())}")
    parser.add_argument("--model-types", type=str, default="fx,ft,fs,it",
                        help="Comma-separated model types to run (default: fx,ft,fs,it)")
    parser.add_argument("--max-plot-epochs", type=int, default=DEFAULT_MAX_PLOT_EPOCHS,
                        help=f"Maximum epochs to show in loss vs epoch plots (default: {DEFAULT_MAX_PLOT_EPOCHS}, 0=no limit)")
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
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would be run without executing")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip training; re-run evaluation on existing models using the "
                             "current base configs (picks up new fields like target_preprocessing)")
    parser.add_argument("--force", action="store_true",
                        help="Force re-train and re-evaluate even if best_model.keras / "
                             "evaluation_results.json already exist. Default behavior is to "
                             "skip any (model_type, fraction, seed) combination that is "
                             "already complete on disk.")
    args = parser.parse_args()

    # Parse arguments
    fractions = [float(x) for x in args.fractions.split(",")]
    model_types = [x.strip() for x in args.model_types.split(",")]

    # Select CONFIG_PATHS for the requested task
    CONFIG_PATHS = TASK_CONFIGS[args.task]

    # Validate model types using shared utility
    validate_model_types(model_types, CONFIG_PATHS)

    # Derive and validate pretrained paths using shared utility
    pretrained_run_dir = Path(args.pretrained_run_dir)
    pretrained_model_path, pretrained_config_path = validate_pretrained_paths(pretrained_run_dir)

    print(f"Pretrained model: {pretrained_run_dir.name}")

    # Warn if base config differs from CLI argument
    first_config = list(CONFIG_PATHS.values())[0]
    warn_if_config_mismatch(first_config, pretrained_model_path)

    # Parse hidden_layers argument
    hidden_layers = parse_hidden_layers(args.hidden_layers)

    # Parse head_dropout argument
    head_dropout = parse_head_dropout(args.head_dropout)

    # Setup directories
    base_output_dir = Path("runs/downstream_fraction_scan") / args.output_name
    results_dir = Path("results/downstream_fraction_scan") / args.output_name
    base_output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Print configuration
    print("=" * 60)
    print("Fraction Scan - Interactive Mode")
    print("=" * 60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Task:        {args.task}")
    print(f"Model types: {model_types}")
    print(f"Fractions: {fractions}")
    print(f"Seeds: {args.base_seed} to {args.base_seed + args.n_seeds - 1}")
    print(f"Total runs per model: {len(fractions) * args.n_seeds}")
    print(f"Pretrained model: {pretrained_run_dir.name}")
    hidden_layers_str = "template" if hidden_layers is None else ("linear" if hidden_layers == [] else str(hidden_layers))
    print(f"Hidden layers: {hidden_layers_str}")
    head_dropout_str = "template" if head_dropout is None else str(head_dropout)
    print(f"Head dropout: {head_dropout_str}")
    print(f"Head weight decay: {args.head_weight_decay:.2e}")
    print(f"Encoder weight decay: {args.encoder_weight_decay:.2e}")
    print(f"Output: {base_output_dir}")
    if args.force:
        mode_str = "FORCE (re-train and re-eval everything)"
    elif args.eval_only:
        mode_str = "EVAL-ONLY (skip training)"
    else:
        mode_str = "TRAIN + EVAL (skip already-complete runs)"
    print(f"Mode:   {mode_str}")
    print("=" * 60)

    if args.dry_run:
        mode = "EVAL-ONLY" if args.eval_only else "TRAIN+EVAL"
        print(f"\n[DRY RUN] Would run the following ({mode}):")
        for mt in model_types:
            print(f"\n  {mt} (using dynamic GPU allocation):")
            for frac in fractions:
                for i in range(args.n_seeds):
                    print(f"    - {frac}% seed{args.base_seed + i}")
        print(f"\nGPU pool: {NUM_GPUS} GPUs (IDs: {list(range(NUM_GPUS))})")
        sys.exit(0)

    # Create GPU queue manager
    print(f"Setting up GPU queue with {NUM_GPUS} GPUs...")
    manager = Manager()
    gpu_queue = manager.Queue()
    for gpu_id in range(NUM_GPUS):
        gpu_queue.put(gpu_id)
    print(f"GPU queue initialized: {list(range(NUM_GPUS))}\n")

    # Run each model type sequentially (but tasks within each model run in parallel)
    print(f"Starting fraction scan for {len(model_types)} model type(s)...")
    print("Note: Models run sequentially, but tasks within each model use dynamic GPU allocation\n")

    all_results = []
    for mt in model_types:
        print(f"\n{'='*80}")
        print(f"Starting fraction scan for model: {mt}")
        print(f"{'='*80}")

        results = run_model_fraction_scan(
            model_type=mt,
            fractions=fractions,
            n_seeds=args.n_seeds,
            base_seed=args.base_seed,
            gpu_queue=gpu_queue,
            base_output_dir=str(base_output_dir),
            config_path=CONFIG_PATHS[mt],
            pretrained_model_path=str(pretrained_model_path),
            pretrained_config_path=str(pretrained_config_path),
            hidden_layers=hidden_layers,
            head_dropout=head_dropout,
            head_weight_decay=args.head_weight_decay,
            encoder_weight_decay=args.encoder_weight_decay,
            eval_only=args.eval_only,
            force=args.force,
        )

        all_results.extend(results)
        print(f"\n[{mt}] All runs completed!")

    # Summary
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
                print(f"  - {r[0]} {r[1]}% seed{r[2]}: {r[3]}")

    # Generate plots
    print("\n" + "=" * 60)
    print("Generating summary plots...")
    print("=" * 60)

    plot_cmd = [
        sys.executable, "scripts/fraction_scan/plot.py",
        "--input-dir", str(base_output_dir),
        "--output-dir", str(results_dir),
        "--fractions", args.fractions,
        "--n-seeds", str(args.n_seeds),
        "--base-seed", str(args.base_seed),
        "--max-plot-epochs", str(args.max_plot_epochs),
    ]
    # Auto-include a calo baseline if one was precomputed into the results dir.
    calo_baseline = results_dir / "calo_baseline.json"
    if calo_baseline.exists():
        plot_cmd += ["--baseline-file", str(calo_baseline)]
        print(f"Calo baseline detected -> {calo_baseline}")

    try:
        subprocess.run(plot_cmd, check=True, cwd=Path(__file__).parent.parent.parent)
        print(f"Plots saved to: {results_dir}")
    except subprocess.CalledProcessError:
        print("Warning: Plot generation failed")
    except FileNotFoundError:
        print("Warning: scripts/fraction_scan/plot.py not found, skipping plots")

    print("\n" + "=" * 60)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Results: {base_output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
