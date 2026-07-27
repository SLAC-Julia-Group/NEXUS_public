#!/usr/bin/env python
"""
Generate downstream task hyperparameter search configurations.

Usage:
    python scripts/generate_downstream_configs.py \
        --task classification \
        --base-config configs/downstream/sm_mc_classification/downstream_classification.yaml \
        --scan-mode grid \
        --output-dir configs/downstream_search
"""

import argparse
import sys
from pathlib import Path
from itertools import product
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import Config


# ============================================================================
# Scan Configuration for Classification Task
# ============================================================================
CLASSIFICATION_SCAN = {
    'scan_mode': 'grid',  # 'grid' or 'separate'

    # Parameters to scan
    'freeze_encoder': [True],  # Linear probe vs fine-tuning

    'reinitialize_weights': [False, True],  # Use pretrained weights or architecture only

    'head_architectures': [
        None,           # Linear probe
        # [128],          # Single hidden layer
        # [256, 128],     # Two hidden layers
    ],

    'head_learning_rates': [0.0008, 0.0005, 0.001, 0.002, 0.005],
    'encoder_learning_rates': [0.00001],  # Only used when freeze_encoder=False

    'batch_sizes': [92160],

    'dropout_rates': [0.0, 0.1],  # Only used for MLP heads

    # Balance classes per split
    # Format 1 - Bool: Apply to train only (backward compatible)
    # Format 2 - Dict: {train: bool, val: bool, test: bool} for per-split control
    'balance_classes': [
        False,  # No balancing
        True,   # Balance train only (backward compatible with bool=True)
        {'train': True, 'val': False, 'test': False},  # Explicit dict (same as True)
        {'train': True, 'val': True, 'test': False},   # Balance train and val
        {'train': True, 'val': True, 'test': True},    # Balance all splits
    ],

    # Data subset ranges for statistical validation (instead of random seeds)
    # Applied uniformly to ALL datasets (unless per_dataset_sampling is specified)
    # Each range: (offset_fraction, limit_fraction)
    # Example: (0.0, 0.1) = first 10%, (0.1, 0.1) = next 10%, (0.2, 0.1) = next 10%
    #
    # NOTE: You can set this to [] if using per_dataset_sampling exclusively
    'data_subset_ranges': [
        (0.0, 0.1),   # First 10% of data
        (0.1, 0.1),   # Second 10% of data (offset 10%, limit 10%)
        (0.2, 0.1),   # Third 10% of data (offset 20%, limit 10%)
    ],

    # Per-dataset sampling (optional, takes precedence over global data_subset_ranges)
    # Use this when different datasets need different sampling strategies
    #
    # Format: {dataset_name: [ranges, ...]}
    # Each range can be:
    #   - (offset, limit)              → fraction defaults to 1.0
    #   - (offset, limit, fraction)    → full control
    #
    # Example 1 - Different ranges per dataset (2-tuple format):
    #   'per_dataset_sampling': {
    #       'background': [(0.0, 0.2), (0.2, 0.2), (0.4, 0.2)],      # 20% chunks, fraction=1.0
    #       'signal_zprime_tt': [(0.0, 0.5), (0.5, 0.5)],            # 50% chunks, fraction=1.0
    #       'signal_zprime_bb': [(0.0, 0.1), (0.1, 0.1)],            # 10% chunks, fraction=1.0
    #   }
    #
    # Example 2 - With custom fractions (3-tuple format):
    #   'per_dataset_sampling': {
    #       'background': [(0.0, 0.2, 0.5), (0.2, 0.2, 1.0)],        # First: 20% range use 50%, Second: 20% range use all
    #       'signal_zprime_tt': [(0.0, 0.5, 0.3)],                   # First 50%, use only 30%
    #   }
    #
    # Example 3 - Mixed formats:
    #   'per_dataset_sampling': {
    #       'background': [(0.0, 0.05)],                # 2-tuple: fraction defaults to 1.0
    #       'signal_zprime_tt': [(0.0, 0.1, 0.5)],      # 3-tuple: custom fraction
    #       # Other datasets use global data_subset_ranges
    #   }
    #
    # Set to None to use global data_subset_ranges for all datasets
    'per_dataset_sampling': None,

    # Training random seed (fixed across all configs for weight initialization)
    'training_random_seed': 42,
}


def generate_classification_configs(base_config_path: Path, output_dir: Path, scan_mode: str = 'grid'):
    """Generate classification task hyperparameter search configs."""
    base_config = Config.from_yaml(str(base_config_path))
    output_dir.mkdir(parents=True, exist_ok=True)

    scan_config = CLASSIFICATION_SCAN

    if scan_mode == 'grid':
        configs = _generate_grid_search(base_config, output_dir, scan_config)
    elif scan_mode == 'separate':
        configs = _generate_separate_search(base_config, output_dir, scan_config)
    else:
        raise ValueError(f"Unknown scan_mode: {scan_mode}")

    # Save config list
    config_list_file = output_dir / "config_list.txt"
    with open(config_list_file, 'w') as f:
        for config_path in configs:
            f.write(f"{config_path}\n")

    print(f"\n{'='*80}")
    print(f"Generated {len(configs)} configs in {output_dir}")
    print(f"Config list saved to: {config_list_file}")
    print(f"{'='*80}\n")

    return configs


def _generate_grid_search(base_config, output_dir: Path, scan_config: dict):
    """Generate configs for full grid search."""
    configs_generated = []

    # Build dataset sampling ranges
    # If per_dataset_sampling is specified, create configs for each per-dataset range combination
    # Otherwise, use global data_subset_ranges
    per_dataset = scan_config.get('per_dataset_sampling')

    if per_dataset:
        # Per-dataset mode: create all combinations of per-dataset ranges
        # Example: {'background': [(0.0, 0.2), (0.2, 0.2)], 'signal_ttH': [(0.0, 0.5)]}
        # → 2 configs (one for each background range)
        dataset_names = list(per_dataset.keys())
        dataset_ranges = [per_dataset[name] for name in dataset_names]

        # Generate all combinations of dataset ranges
        for range_combination in product(*dataset_ranges):
            # Create per_dataset_offsets dict for this combination
            per_dataset_offsets = dict(zip(dataset_names, range_combination))

            # Use first dataset's range for subset_id naming
            first_range = range_combination[0]
            if len(first_range) >= 2:
                data_offset, data_limit = first_range[0], first_range[1]
            else:
                data_offset, data_limit = 0.0, 1.0
            subset_id = int(data_offset * 100)

            # Generate configs for all hyperparameter combinations with this data configuration
            for params in product(
                scan_config['freeze_encoder'],
                scan_config['reinitialize_weights'],
                scan_config['head_architectures'],
                scan_config['head_learning_rates'],
                scan_config['encoder_learning_rates'],
                scan_config['batch_sizes'],
                scan_config['balance_classes'],
                scan_config['dropout_rates']
            ):
                freeze_enc, reinit, head_arch, head_lr, enc_lr, batch_size, balance_cls, dropout = params

                # Skip invalid combinations
                if head_arch is None and dropout > 0:
                    continue

                actual_enc_lr = enc_lr if not freeze_enc else None

                config_name = _get_config_name(
                    freeze_encoder=freeze_enc, reinit_weights=reinit, head_arch=head_arch,
                    head_lr=head_lr, encoder_lr=actual_enc_lr, batch_size=batch_size,
                    balance_cls=balance_cls, dropout=dropout, subset_id=subset_id
                )

                config_path = output_dir / f"{config_name}.yaml"
                _save_config(
                    base_config, config_path, config_name, freeze_enc, reinit, head_arch,
                    head_lr, actual_enc_lr, batch_size, balance_cls, dropout,
                    scan_config['training_random_seed'], data_offset, data_limit,
                    per_dataset_offsets=per_dataset_offsets
                )

                configs_generated.append(config_path)
    else:
        # Global mode: use data_subset_ranges for all datasets
        param_grid = product(
            scan_config['freeze_encoder'],
            scan_config['reinitialize_weights'],
            scan_config['head_architectures'],
            scan_config['head_learning_rates'],
            scan_config['encoder_learning_rates'],
            scan_config['batch_sizes'],
            scan_config['balance_classes'],
            scan_config['dropout_rates'],
            scan_config['data_subset_ranges']
        )

        training_seed = scan_config['training_random_seed']

        for params in param_grid:
            freeze_enc, reinit, head_arch, head_lr, enc_lr, batch_size, balance_cls, dropout, data_range = params

            # Skip invalid combinations
            if head_arch is None and dropout > 0:
                continue  # Linear probe doesn't use dropout

            actual_enc_lr = enc_lr if not freeze_enc else None
            data_offset, data_limit = data_range
            subset_id = int(data_offset * 100)

            config_name = _get_config_name(
                freeze_encoder=freeze_enc, reinit_weights=reinit, head_arch=head_arch,
                head_lr=head_lr, encoder_lr=actual_enc_lr, batch_size=batch_size,
                balance_cls=balance_cls, dropout=dropout, subset_id=subset_id
            )

            config_path = output_dir / f"{config_name}.yaml"
            _save_config(
                base_config, config_path, config_name, freeze_enc, reinit, head_arch,
                head_lr, actual_enc_lr, batch_size, balance_cls, dropout,
                training_seed, data_offset, data_limit
            )

            configs_generated.append(config_path)

    print(f"Generated {len(configs_generated)} configs (grid mode)")
    return configs_generated


def _generate_separate_search(base_config, output_dir: Path, scan_config: dict):
    """Generate configs for parameter-by-parameter search."""
    configs_generated = []

    # Defaults
    d_freeze = scan_config['freeze_encoder'][0]
    d_reinit = scan_config['reinitialize_weights'][0]
    d_arch = scan_config['head_architectures'][0]
    d_head_lr = scan_config['head_learning_rates'][1]
    d_enc_lr = scan_config['encoder_learning_rates'][1]
    d_batch = scan_config['batch_sizes'][1]
    d_dropout = scan_config['dropout_rates'][0]
    d_balance = scan_config['balance_classes'][0]
    training_seed = scan_config['training_random_seed']

    # Scan each parameter with all data subsets
    for data_offset, data_limit in scan_config['data_subset_ranges']:
        subset_id = int(data_offset * 100)

        # 1. Scan freeze_encoder
        for freeze in scan_config['freeze_encoder']:
            name, path = _make_config(
                base_config, output_dir, f"freeze_{freeze}_sub{subset_id}",
                freeze, d_reinit, d_arch, d_head_lr, d_enc_lr, d_batch, d_balance, d_dropout,
                training_seed, data_offset, data_limit
            )
            configs_generated.append(path)

        # 2. Scan reinitialize_weights
        for reinit in scan_config['reinitialize_weights']:
            name, path = _make_config(
                base_config, output_dir, f"reinit_{reinit}_sub{subset_id}",
                d_freeze, reinit, d_arch, d_head_lr, d_enc_lr, d_batch, d_balance, d_dropout,
                training_seed, data_offset, data_limit
            )
            configs_generated.append(path)

        # 3. Scan head architectures
        for arch in scan_config['head_architectures']:
            arch_str = 'linear' if arch is None else f"mlp{'_'.join(map(str, arch))}"
            name, path = _make_config(
                base_config, output_dir, f"head_{arch_str}_sub{subset_id}",
                d_freeze, d_reinit, arch, d_head_lr, d_enc_lr, d_batch, d_balance, d_dropout,
                training_seed, data_offset, data_limit
            )
            configs_generated.append(path)

        # 4. Scan head learning rates
        for head_lr in scan_config['head_learning_rates']:
            name, path = _make_config(
                base_config, output_dir, f"headlr_{head_lr:.0e}_sub{subset_id}",
                d_freeze, d_reinit, d_arch, head_lr, d_enc_lr, d_batch, d_balance, d_dropout,
                training_seed, data_offset, data_limit
            )
            configs_generated.append(path)

        # 5. Scan batch sizes
        for batch in scan_config['batch_sizes']:
            name, path = _make_config(
                base_config, output_dir, f"batch_{batch}_sub{subset_id}",
                d_freeze, d_reinit, d_arch, d_head_lr, d_enc_lr, batch, d_balance, d_dropout,
                training_seed, data_offset, data_limit
            )
            configs_generated.append(path)

        # 6. Scan class balancing
        for balance in scan_config['balance_classes']:
            # Generate name based on balance_classes format
            if isinstance(balance, bool):
                balance_name = str(balance)
            elif isinstance(balance, dict):
                # Format: trainTvalFtestF (T=True, F=False)
                balance_name = f"train{'T' if balance.get('train') else 'F'}_val{'T' if balance.get('val') else 'F'}_test{'T' if balance.get('test') else 'F'}"
            else:
                balance_name = "unknown"

            name, path = _make_config(
                base_config, output_dir, f"balance_{balance_name}_sub{subset_id}",
                d_freeze, d_reinit, d_arch, d_head_lr, d_enc_lr, d_batch, balance, d_dropout,
                training_seed, data_offset, data_limit
            )
            configs_generated.append(path)

    print(f"Generated {len(configs_generated)} configs (separate mode)")
    return configs_generated


def _make_config(base_config, output_dir, name, freeze, reinit, arch, head_lr, enc_lr,
                batch, balance, dropout, training_seed, data_offset, data_limit):
    """Helper to create a single config."""
    path = output_dir / f"{name}.yaml"
    _save_config(
        base_config, path, name, freeze, reinit, arch, head_lr, enc_lr,
        batch, balance, dropout, training_seed, data_offset, data_limit
    )
    return name, path


def _get_config_name(freeze_encoder, reinit_weights, head_arch, head_lr, batch_size,
                    balance_cls, dropout, subset_id, encoder_lr=None):
    """Generate unique config name."""
    parts = []

    parts.append('frozen' if freeze_encoder else 'finetune')
    parts.append('reinit' if reinit_weights else 'pretrained')

    if head_arch is None:
        parts.append('linear')
    else:
        parts.append(f"mlp{'_'.join(map(str, head_arch))}")

    parts.append(f"hlr{head_lr:.0e}")
    if encoder_lr is not None:
        parts.append(f"elr{encoder_lr:.0e}")

    parts.append(f"bs{batch_size}")

    if balance_cls:
        parts.append('balanced')

    if dropout > 0:
        parts.append(f"drop{dropout:.1f}")

    parts.append(f"sub{subset_id}")

    return '_'.join(parts)


def _save_config(base_config, config_path, config_name, freeze_encoder, reinit_weights,
                head_arch, head_lr, encoder_lr, batch_size, balance_cls, dropout,
                training_seed, data_offset, data_limit, per_dataset_offsets=None):
    """
    Save modified config to file.

    Args:
        per_dataset_offsets: Optional dict {dataset_name: (offset, limit)} for per-dataset sampling
    """
    with open(base_config.config_path, 'r') as f:
        config_dict = yaml.safe_load(f)

    config_dict['name'] = config_name

    # Pretrained settings
    config_dict['pretrained']['reinitialize_weights'] = reinit_weights

    # Model settings
    config_dict['model']['freeze_encoder'] = freeze_encoder
    config_dict['model']['head']['hidden_layers'] = head_arch
    config_dict['model']['head']['dropout'] = dropout

    # Training settings
    config_dict['training']['batch_size'] = batch_size
    config_dict['training']['head_learning_rate'] = head_lr
    if encoder_lr is not None:
        config_dict['training']['encoder_learning_rate'] = encoder_lr
    config_dict['training']['random_seed'] = training_seed

    # Data settings
    config_dict['data']['balance_classes'] = balance_cls

    # Data subset settings (per-dataset or global)
    for dataset in config_dict['data']['datasets']:
        dataset_name = dataset['name']

        # Use per-dataset sampling if specified, otherwise use global
        if per_dataset_offsets and dataset_name in per_dataset_offsets:
            # per_dataset_offsets[dataset_name] can be:
            #   - (offset, limit)           → 2-tuple, fraction defaults to 1.0
            #   - (offset, limit, fraction) → 3-tuple, full control
            range_spec = per_dataset_offsets[dataset_name]
            if len(range_spec) == 2:
                ds_offset, ds_limit = range_spec
                ds_fraction = 1.0
            elif len(range_spec) == 3:
                ds_offset, ds_limit, ds_fraction = range_spec
            else:
                raise ValueError(f"Invalid range spec for {dataset_name}: {range_spec}. "
                               f"Expected (offset, limit) or (offset, limit, fraction)")
        else:
            ds_offset, ds_limit = data_offset, data_limit
            ds_fraction = 1.0

        # Use new 'sampling' format (per-split)
        dataset['sampling'] = {
            'train': {'offset': ds_offset, 'limit': ds_limit, 'fraction': ds_fraction},
            'val': {'offset': ds_offset, 'limit': ds_limit, 'fraction': ds_fraction},
            'test': {'offset': ds_offset, 'limit': ds_limit, 'fraction': ds_fraction}
        }

        # Remove old format keys if they exist
        dataset.pop('data_offset', None)
        dataset.pop('data_limit', None)
        dataset.pop('fraction', None)

    with open(config_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False, width=120)


def main():
    parser = argparse.ArgumentParser(description='Generate downstream task hyperparameter search configs')
    parser.add_argument('--task', required=True, choices=['classification'],
                       help='Downstream task type')
    parser.add_argument('--base-config', required=True,
                       help='Path to base config template')
    parser.add_argument('--scan-mode', default='grid', choices=['grid', 'separate'],
                       help='Scan mode: grid (full search) or separate (parameter-by-parameter)')
    parser.add_argument('--output-dir', default='configs/downstream_search',
                       help='Output directory for generated configs')

    args = parser.parse_args()

    base_config_path = Path(args.base_config)
    output_dir = Path(args.output_dir)

    if not base_config_path.exists():
        print(f"Error: Base config not found: {base_config_path}")
        sys.exit(1)

    print(f"\n{'='*80}")
    print(f"Downstream Task Hyperparameter Search Config Generator")
    print(f"{'='*80}")
    print(f"Task: {args.task}")
    print(f"Base config: {base_config_path}")
    print(f"Scan mode: {args.scan_mode}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*80}\n")

    if args.task == 'classification':
        configs = generate_classification_configs(base_config_path, output_dir, args.scan_mode)
    else:
        raise ValueError(f"Unknown task: {args.task}")

    print(f"\n✓ Generated {len(configs)} configs")
    print(f"✓ Ready to submit jobs: sbatch jobs/submit_downstream_search.sh")


if __name__ == '__main__':
    main()
