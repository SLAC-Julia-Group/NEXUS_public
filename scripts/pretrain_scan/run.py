#!/usr/bin/env python3
"""
Foundation Model Pretrain Scan

Runs foundation model pretraining with multiple architectures, learning rates,
and seeds in parallel on 4 GPUs using a dynamic GPU work queue.

Usage:
    python scripts/pretrain_scan/run.py
    python scripts/pretrain_scan/run.py --lrs 8e-4,5e-4 --n-seeds 3
    python scripts/pretrain_scan/run.py --architectures deep_encoder2 --n-seeds 4
    python scripts/pretrain_scan/run.py --dry-run

    # Transformer LR scan (single architecture, default LR grid):
    python scripts/pretrain_scan/run.py --architectures transformer_base --n-seeds 1
    # Fast LR scan on 25% of the data (val/test stay full):
    python scripts/pretrain_scan/run.py --architectures transformer_base --train-fraction 0.25 --n-seeds 1
"""

import argparse
import subprocess
import os
import sys
import yaml
import copy
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from multiprocessing import Manager


# ==============================================================================
# CONFIGURATION
# ==============================================================================

NUM_GPUS = 4
BASE_CONFIG_TEMPLATE = 'configs/foundation/foundation_model.yaml'
DEFAULT_OUTPUT_NAME = "pretrain_scan"
DEFAULT_N_SEEDS = 4
DEFAULT_BASE_SEED = 42

# Architecture definitions. Two types:
#   'autoencoder'             (MLP): encoder, latent_dim, decoder, dropout (per-layer list)
#   'transformer_autoencoder'      : d_model, num_layers, num_heads (must divide d_model),
#                                    ffn_dim, latent_dim, decoder, dropout (float),
#                                    positional_encoding ('none'|'learned'); pooling = masked-mean
# Optional 'training' dict overrides training fields (warmup/weight_decay/grad_clip/batch_size).
# Select with --architectures (no flag = run all).
ARCHITECTURES = {
    'deep_encoder2': {  # MLP backbone (AE final structure, ~3.3M)
        'type': 'autoencoder', 'encoder': [2048, 1024, 512], 'latent_dim': 128,
        'decoder': [128, 256, 512], 'dropout': [0.0, 0.05, 0.1],
    },
    'transformer_base': {  # Transformer backbone (~3.5M, matched capacity) — recommended
        'type': 'transformer_autoencoder',
        'd_model': 256, 'num_layers': 4, 'num_heads': 8, 'ffn_dim': 1024,
        'latent_dim': 128, 'decoder': [256, 512], 'dropout': 0.1,
        'positional_encoding': 'none',
        'training': {'epochs': 200, 'patience': 15, 'warmup_epochs': 10,
                     'weight_decay': 1e-4, 'grad_clip': 1.0,
                     'batch_size': 4096, 'mixed_precision': 'bfloat16'},
    },
}

# Default learning rates to scan (small transformer-friendly grid; override with --lrs)
DEFAULT_LRS = [2e-4, 3e-4, 5e-4, 8e-4]


# ==============================================================================
# CORE FUNCTIONS
# ==============================================================================

def load_base_config(template_path: str) -> dict:
    with open(template_path, 'r') as f:
        return yaml.safe_load(f)


def build_run_config(base_config: dict, arch_name: str, arch_spec: dict,
                     lr: float, seed: int, output_name: str,
                     train_fraction: float = 1.0) -> dict:
    """
    Build a modified config for a single (arch, lr, seed) run.

    Sets:
      - model backbone (MLP or Transformer, per arch_spec['type'])
      - training.learning_rate (+ optional per-arch training overrides)
      - data.random_seed
      - name (used as subdirectory under checkpoint_dir)
      - training.checkpoint_dir
    """
    config = copy.deepcopy(base_config)

    # Run name and checkpoint location
    run_name = f"{arch_name}_lr{lr:.2e}_seed{seed}"
    config['name'] = run_name
    config['training']['checkpoint_dir'] = f"runs/pretrain_scan/{output_name}"

    # Model backbone (shared fields, then type-specific)
    model_type = arch_spec.get('type', 'autoencoder')
    config['model']['type'] = model_type
    config['model']['latent_dim'] = arch_spec['latent_dim']
    config['model']['decoder_layers'] = arch_spec['decoder']
    config['model']['dropout'] = arch_spec['dropout']

    if model_type == 'transformer_autoencoder':
        for key in ('d_model', 'num_layers', 'num_heads', 'ffn_dim',
                    'pooling', 'positional_encoding', 'attention_dropout'):
            if key in arch_spec:
                config['model'][key] = arch_spec[key]
    else:
        config['model']['encoder_layers'] = arch_spec['encoder']

    # Training: scanned LR + optional per-arch overrides (warmup, decay, etc.)
    config['training']['learning_rate'] = float(lr)
    for key, value in arch_spec.get('training', {}).items():
        config['training'][key] = value

    # Seed (affects data shuffle + weight init)
    config['data']['random_seed'] = int(seed)

    # Optional train-set subsampling (fast scans without re-preparing data)
    config['data']['train_subsample'] = float(train_fraction)

    return config


def run_single_pretrain(args_tuple):
    """Run a single pretraining job on a fixed GPU. Called by worker processes."""
    (arch_name, arch_spec, lr, seed, gpu_id, output_name,
     base_config_path, project_root, train_fraction) = args_tuple

    project_root = Path(project_root)

    # Load and modify config
    base_config = load_base_config(str(project_root / base_config_path))
    config = build_run_config(base_config, arch_name, arch_spec, lr, seed,
                              output_name, train_fraction)
    run_name = config['name']

    # Write run-specific config next to the training output
    run_dir = project_root / "runs" / "pretrain_scan" / output_name / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / f"run_config_{run_name}.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    # Environment
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    env['TF_CPP_MIN_LOG_LEVEL'] = '2'

    # Run training
    train_log = run_dir / "train.log"
    try:
        with open(train_log, 'w') as log_f:
            result = subprocess.run(
                [sys.executable, "scripts/train.py", "--config", str(config_path)],
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                cwd=str(project_root),
            )
        if result.returncode != 0:
            return (arch_name, lr, seed, "TRAIN_FAILED")
    except Exception as e:
        return (arch_name, lr, seed, f"TRAIN_ERROR: {e}")

    return (arch_name, lr, seed, "SUCCESS")


def run_task_with_gpu_pool(args_tuple):
    """Acquire GPU from shared queue, run training, return GPU. Used by ProcessPoolExecutor."""
    (arch_name, arch_spec, lr, seed, gpu_queue, output_name,
     base_config_path, project_root, train_fraction) = args_tuple

    gpu_id = gpu_queue.get()
    try:
        return run_single_pretrain((
            arch_name, arch_spec, lr, seed, gpu_id, output_name,
            base_config_path, project_root, train_fraction
        ))
    finally:
        gpu_queue.put(gpu_id)


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    global NUM_GPUS  # may be overridden by --num-gpus below
    parser = argparse.ArgumentParser(
        description="Pretrain foundation models across architectures, LRs, and seeds on 4 GPUs"
    )
    parser.add_argument(
        "--config", type=str, default=BASE_CONFIG_TEMPLATE,
        help=f"Base config template (default: {BASE_CONFIG_TEMPLATE})"
    )
    parser.add_argument(
        "--architectures", type=str, default=None,
        help=(
            "Comma-separated architecture names to run. "
            f"Available: {', '.join(ARCHITECTURES.keys())}. "
            "Default: all defined in ARCHITECTURES dict."
        )
    )
    parser.add_argument(
        "--lrs", type=str, default=",".join(str(lr) for lr in DEFAULT_LRS),
        help=f"Comma-separated learning rates (default: {','.join(str(lr) for lr in DEFAULT_LRS)})"
    )
    parser.add_argument(
        "--n-seeds", type=int, default=DEFAULT_N_SEEDS,
        help=f"Number of random seeds per config (default: {DEFAULT_N_SEEDS})"
    )
    parser.add_argument(
        "--base-seed", type=int, default=DEFAULT_BASE_SEED,
        help=f"Starting seed value (default: {DEFAULT_BASE_SEED})"
    )
    parser.add_argument(
        "--output-name", type=str, default=DEFAULT_OUTPUT_NAME,
        help=f"Subdirectory name under runs/pretrain_scan/ (default: {DEFAULT_OUTPUT_NAME})"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print planned tasks without executing"
    )
    parser.add_argument(
        "--num-gpus", type=int, default=NUM_GPUS,
        help=(f"GPUs to use in parallel (default: {NUM_GPUS}). Set to the number "
              "actually available on your node to avoid oversubscribing a GPU (OOM).")
    )
    parser.add_argument(
        "--train-fraction", type=float, default=1.0,
        help="Fraction of train.npz to train on (default: 1.0). Use e.g. 0.25 for "
             "fast LR scans without re-preparing data; val/test stay full."
    )
    args = parser.parse_args()

    # Match the parallel pool to the GPUs actually requested.
    NUM_GPUS = args.num_gpus

    # Resolve architectures
    if args.architectures is None:
        selected_archs = list(ARCHITECTURES.items())
    else:
        names = [x.strip() for x in args.architectures.split(",")]
        missing = [n for n in names if n not in ARCHITECTURES]
        if missing:
            print(f"ERROR: Unknown architecture(s): {missing}")
            print(f"Available: {list(ARCHITECTURES.keys())}")
            sys.exit(1)
        selected_archs = [(n, ARCHITECTURES[n]) for n in names]

    # Parse LRs
    lrs = [float(x.strip()) for x in args.lrs.split(",")]

    # Seeds
    seeds = [args.base_seed + i for i in range(args.n_seeds)]

    # Build all tasks
    project_root = str(Path(__file__).parent.parent.parent)
    all_tasks = []
    for arch_name, arch_spec in selected_archs:
        for lr in lrs:
            for seed in seeds:
                all_tasks.append((
                    arch_name, arch_spec, lr, seed, None,  # gpu_queue filled later
                    args.output_name, args.config, project_root, args.train_fraction
                ))

    total = len(all_tasks)

    # Print summary
    print("=" * 60)
    print("Foundation Model Pretrain Scan")
    print("=" * 60)
    print(f"Start time:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Config template: {args.config}")
    print(f"Architectures:  {[n for n, _ in selected_archs]}")
    print(f"Learning rates: {lrs}")
    print(f"Seeds:          {seeds}")
    print(f"Total tasks:    {total}  ({len(selected_archs)} archs × {len(lrs)} LRs × {args.n_seeds} seeds)")
    print(f"GPUs:           {NUM_GPUS} (dynamic pool)")
    print(f"Output:         runs/pretrain_scan/{args.output_name}/")
    print("=" * 60)

    # Print architecture details (per backbone type)
    for arch_name, arch_spec in selected_archs:
        model_type = arch_spec.get('type', 'autoencoder')
        print(f"\n  [{arch_name}]  ({model_type})")
        if model_type == 'transformer_autoencoder':
            print(f"    d_model/layers/heads/ffn: "
                  f"{arch_spec['d_model']}/{arch_spec['num_layers']}/"
                  f"{arch_spec['num_heads']}/{arch_spec['ffn_dim']}")
        else:
            print(f"    encoder:    {arch_spec['encoder']}")
        print(f"    latent_dim: {arch_spec['latent_dim']}")
        print(f"    decoder:    {arch_spec['decoder']}")
        print(f"    dropout:    {arch_spec['dropout']}")

    if args.dry_run:
        print("\n[DRY RUN] Would run:")
        for arch_name, arch_spec, lr, seed, *_ in all_tasks:
            run_name = f"{arch_name}_lr{lr:.2e}_seed{seed}"
            print(f"  {run_name}")
        print(f"\nGPU pool: {NUM_GPUS} GPUs (IDs: {list(range(NUM_GPUS))})")
        sys.exit(0)

    # Set up shared GPU queue
    print(f"\nInitializing GPU queue with {NUM_GPUS} GPUs...")
    manager = Manager()
    gpu_queue = manager.Queue()
    for gpu_id in range(NUM_GPUS):
        gpu_queue.put(gpu_id)

    # Inject gpu_queue into tasks
    all_tasks_with_queue = [
        (arch_name, arch_spec, lr, seed, gpu_queue, output_name, config_path, root, trainfrac)
        for (arch_name, arch_spec, lr, seed, _, output_name, config_path, root, trainfrac) in all_tasks
    ]

    # Run all tasks with dynamic GPU allocation
    print(f"\nLaunching {total} tasks across {NUM_GPUS} GPUs...\n")
    results = []
    completed = 0

    with ProcessPoolExecutor(max_workers=NUM_GPUS) as executor:
        futures = {
            executor.submit(run_task_with_gpu_pool, task): task
            for task in all_tasks_with_queue
        }
        for future in as_completed(futures):
            try:
                arch_name, lr, seed, status = future.result()
                completed += 1
                run_name = f"{arch_name}_lr{lr:.2e}_seed{seed}"
                if status == "SUCCESS":
                    print(f"  [OK]   {run_name}  ({completed}/{total})")
                else:
                    print(f"  [FAIL] {run_name}: {status}  ({completed}/{total})")
                results.append((arch_name, lr, seed, status))
            except Exception as e:
                completed += 1
                print(f"  [ERR]  Task raised exception: {e}  ({completed}/{total})")
                results.append(("?", 0.0, 0, f"EXCEPTION: {e}"))

    # Final summary
    success = sum(1 for r in results if r[3] == "SUCCESS")
    failed = len(results) - success
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total:   {len(results)}")
    print(f"Success: {success}")
    print(f"Failed:  {failed}")
    if failed:
        print("\nFailed runs:")
        for arch_name, lr, seed, status in results:
            if status != "SUCCESS":
                print(f"  {arch_name}_lr{lr:.2e}_seed{seed}: {status}")
    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Results:  runs/pretrain_scan/{args.output_name}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
