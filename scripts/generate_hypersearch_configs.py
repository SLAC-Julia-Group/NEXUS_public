#!/usr/bin/env python
"""
Generate hyperparameter search configuration files.

Usage:
    python scripts/generate_hypersearch_configs.py --stage 1
    python scripts/generate_hypersearch_configs.py --stage 2 --best-lr 3e-4 --best-batch 512
    python scripts/generate_hypersearch_configs.py --stage 3 --best-lr 3e-4 --best-arch baseline
"""

import argparse
import yaml
import copy
from pathlib import Path
from itertools import product

# ============================================================================
# CONFIGURATION TEMPLATE
# ============================================================================
# IMPORTANT: This is the base configuration file that will be used as a template
# for all hyperparameter search configurations. Only the hyperparameters being
# scanned will be modified; all other settings remain unchanged.
BASE_CONFIG_TEMPLATE = 'configs/foundation/foundation_model.yaml'

# ============================================================================
# STAGE 1: Learning Rate & Batch Size Scan
# ============================================================================
STAGE1_CONFIG = {
    'learning_rate': [2e-4, 5e-4, 8e-4, 9e-4, 1e-3, 2e-3],
    'batch_size': [92160],  # Larger batches for better GPU utilization
    'seeds': [42, 43, 44],
    # Scan mode: 'separate' or 'mixed'
    # - 'separate': 6 LRs × 3 seeds = 18 configs (batch size fixed)
    # - 'mixed': 6 LRs × 1 batch × 3 seeds = 18 configs (same for single batch)
    #            For multiple batches: 6 LRs × 2 batches × 3 seeds = 36 configs
    'scan_mode': 'separate'
}

# ============================================================================
# STAGE 2: Architecture & Capacity Scan
# ============================================================================
# Architecture variants
# Format: 'name': {'encoder': [...], 'decoder': [...]} or 'name': [...] (symmetric)
# Symmetric format (decoder = reversed encoder): 'name': [layer_sizes]
# Asymmetric format: 'name': {'encoder': [sizes], 'decoder': [sizes]}
ARCHITECTURES = {
    # 'baseline': [384, 256, 192, 128, 96],           # Current (depth=5, ~530K params)
    # 'wide_shallow': [512, 256, 128],                # Depth=3, ~450K params (symmetric)
    # 'narrow_deep': [320, 256, 192, 160, 128, 96],   # Depth=6, ~500K params
    # 'very_deep': [384, 320, 256, 192, 160, 128, 96],# Depth=7, ~550K params
    'wide_baseline': [1024, 512, 256],              # Depth=3 (symmetric)
    'wide_base1': [2048, 1024, 512],  
    'wide_base2': [2048, 1024, 512, 512, 256],           
    # Example asymmetric architecture (deep encoder, shallow decoder):
    'deep_encoder': {'encoder': [1024, 512, 256], 'decoder': [128, 256, 512]},
    'deep_encoder2': {'encoder': [2048, 1024, 512], 'decoder': [128, 256, 512]},
    'deep_encoder3': {'encoder': [2048, 1024, 512, 512, 256], 'decoder': [128, 256, 512]},
    'deep_encoder4': {'encoder': [2048, 1024, 512], 'decoder': [96, 128, 256]},
    'deep_encoder5': {'encoder': [2048, 1024, 512, 512, 256], 'decoder': [96, 128, 256]},
}

LATENT_DIMS = [64, 96, 128, 150]

# Dropout strategies
# Set to empty dict {} to skip dropout scan (no configs generated)
DROPOUT_STRATEGIES = {
    # 'none': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    # 'uniform_moderate': [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
    # 'progressive': [0.0, 0.05, 0.05, 0.1, 0.1, 0.15, 0.15]
}

STAGE2_CONFIG = {
    'seeds': [42, 43, 44],
    # Scan mode: 'separate' or 'mixed'
    # - 'separate': Scan each parameter separately (2 archs + 5 latents + 2 dropouts = 2*3 + 5*3 + 2*3 configs)
    # - 'mixed': Full combinatorial scan (2 archs × 5 latents × 2 dropouts × 3 seeds = 60 configs)
    'scan_mode': 'mixed'
}

# ============================================================================
# STAGE 3: Fine-Tuning
# ============================================================================
STAGE3_CONFIG = {
    'lr_multipliers': [0.7, 1.0, 1.3],
    'lr_patience': [5, 10, 15],
    'lr_reduction_factor': [0.3, 0.5, 0.7],
    'early_stopping_patience': [30, 50, 75],
    'batch_norm': [False, True],
    'seeds': [42, 43, 44],
    # Scan mode: 'separate' or 'mixed'
    # - 'separate': 3 LR variants + 9 scheduler combos + 2 batch_norm = ~14 configs
    # - 'mixed': Full combinatorial (not recommended for Stage 3, too many configs)
    'scan_mode': 'separate'
}


def load_base_config(template_path=None):
    """
    Load base configuration template.

    This function loads the base config template and only modifies
    specific hyperparameters for the search. All other settings (data paths,
    preprocessing, etc.) remain unchanged.

    Args:
        template_path: Path to config template (default: BASE_CONFIG_TEMPLATE)
    """
    if template_path is None:
        template_path = BASE_CONFIG_TEMPLATE

    with open(template_path, 'r') as f:
        return yaml.safe_load(f)


def save_config(config, output_path):
    """Save configuration to YAML file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def parse_architecture(arch_spec):
    """
    Parse architecture specification (symmetric or asymmetric).

    Args:
        arch_spec: Either a list [layer_sizes] for symmetric architecture,
                   or dict {'encoder': [...], 'decoder': [...]} for asymmetric

    Returns:
        tuple: (encoder_layers, decoder_layers)
    """
    if isinstance(arch_spec, dict):
        # Asymmetric: explicit encoder and decoder
        return arch_spec['encoder'], arch_spec['decoder']
    else:
        # Symmetric: decoder is reversed encoder
        return arch_spec, arch_spec[::-1]


def get_progressive_dropout(num_layers):
    """
    Get progressive dropout values matching the number of layers.

    Progressive strategy: starts low (0%), gradually increases.
    Deeper layers get higher dropout for better regularization.

    Args:
        num_layers: Number of encoder layers

    Returns:
        List of dropout values matching num_layers
    """
    if num_layers == 3:
        return [0.0, 0.05, 0.1]
    elif num_layers == 5:
        return [0.0, 0.05, 0.05, 0.1, 0.1]
    elif num_layers == 6:
        return [0.0, 0.05, 0.05, 0.1, 0.1, 0.15]
    elif num_layers == 7:
        return [0.0, 0.05, 0.05, 0.1, 0.1, 0.15, 0.15]
    else:
        # Fallback: repeat pattern for arbitrary depth
        return ([0.0] + [0.05] * 2 + [0.1] * 2 + [0.15] * 2)[:num_layers]


def generate_stage1_configs(output_dir='configs/hypersearch/stage1'):
    """
    Generate Stage 1 configurations: LR and batch size scan.

    Supports two modes controlled by STAGE1_CONFIG['scan_mode']:
    - 'separate': Fixed batch size, scan LR only (since only 1 batch typically)
    - 'mixed': Full combinatorial LR × batch × seeds
    """
    scan_mode = STAGE1_CONFIG.get('scan_mode', 'separate')
    base = load_base_config()
    configs_generated = []
    lr_scheduler = 'reduce_on_plateau'

    # For Stage 1, separate and mixed are essentially the same
    # (full combinatorial of LR × batch × seeds)
    for lr, batch, seed in product(
        STAGE1_CONFIG['learning_rate'],
        STAGE1_CONFIG['batch_size'],
        STAGE1_CONFIG['seeds']
    ):
        config = copy.deepcopy(base)

        # Update config name
        config['name'] = f'lr{lr}_batch{batch}_seed{seed}'

        # Update training parameters
        config['training']['learning_rate'] = float(lr)
        config['training']['batch_size'] = int(batch)
        config['training']['lr_scheduler'] = lr_scheduler

        # Update seed
        config['data']['random_seed'] = int(seed)

        # Update checkpoint directory based on mode
        if scan_mode == 'mixed':
            config['training']['checkpoint_dir'] = 'runs/hypersearch/stage1_mixed'
        else:
            config['training']['checkpoint_dir'] = 'runs/hypersearch/stage1_lr_scan'

        # Save config
        output_path = f"{output_dir}/lr{lr}_batch{batch}_seed{seed}.yaml"
        save_config(config, output_path)
        configs_generated.append(output_path)

    return configs_generated


def generate_stage2_configs(best_lr, best_batch,
                           output_dir='configs/hypersearch/stage2'):
    """
    Generate Stage 2 configurations: Architecture scan.

    Supports two modes controlled by STAGE2_CONFIG['scan_mode']:
    - 'separate': Scan each parameter separately (default)
    - 'mixed': Full combinatorial scan of all parameters

    Args:
        best_lr: Best learning rate from Stage 1
        best_batch: Best batch size from Stage 1
    """
    scan_mode = STAGE2_CONFIG.get('scan_mode', 'separate')

    if scan_mode == 'mixed':
        return _generate_stage2_mixed(best_lr, best_batch, output_dir)
    else:
        return _generate_stage2_separate(best_lr, best_batch, output_dir)


def _generate_stage2_separate(best_lr, best_batch, output_dir):
    """Separate scan: each parameter scanned independently (original behavior)."""
    base = load_base_config()
    configs_generated = []

    # Test all architectures with best LR
    for arch_name, arch_spec in ARCHITECTURES.items():
        for seed in STAGE2_CONFIG['seeds']:
            config = copy.deepcopy(base)

            # Parse architecture (supports symmetric and asymmetric)
            encoder_layers, decoder_layers = parse_architecture(arch_spec)

            # Adjust dropout to match encoder layer count
            dropout = get_progressive_dropout(len(encoder_layers))

            config['name'] = f'arch_{arch_name}_seed{seed}'
            config['training']['learning_rate'] = float(best_lr)
            config['training']['batch_size'] = int(best_batch)
            config['training']['lr_scheduler'] = 'reduce_on_plateau'
            config['data']['random_seed'] = int(seed)

            # Update architecture
            config['model']['encoder_layers'] = encoder_layers
            config['model']['decoder_layers'] = decoder_layers
            config['model']['dropout'] = dropout

            config['training']['checkpoint_dir'] = 'runs/hypersearch/stage2_architecture'

            output_path = f"{output_dir}/arch_{arch_name}_seed{seed}.yaml"
            save_config(config, output_path)
            configs_generated.append(output_path)

    # Test latent dimensions with baseline architecture
    for latent_dim in LATENT_DIMS:
        if latent_dim == 64:  # Skip baseline (already tested above)
            continue
        for seed in STAGE2_CONFIG['seeds']:
            config = copy.deepcopy(base)

            config['name'] = f'latent{latent_dim}_seed{seed}'
            config['training']['learning_rate'] = float(best_lr)
            config['training']['batch_size'] = int(best_batch)
            config['training']['lr_scheduler'] = 'reduce_on_plateau'
            config['data']['random_seed'] = int(seed)

            config['model']['latent_dim'] = int(latent_dim)
            config['training']['checkpoint_dir'] = 'runs/hypersearch/stage2_architecture'

            output_path = f"{output_dir}/latent{latent_dim}_seed{seed}.yaml"
            save_config(config, output_path)
            configs_generated.append(output_path)

    # Test dropout strategies with baseline architecture
    for dropout_name, dropout_values in DROPOUT_STRATEGIES.items():
        if dropout_name == 'progressive':  # Skip baseline (similar to current)
            continue
        for seed in STAGE2_CONFIG['seeds']:
            config = copy.deepcopy(base)

            config['name'] = f'dropout_{dropout_name}_seed{seed}'
            config['training']['learning_rate'] = float(best_lr)
            config['training']['batch_size'] = int(best_batch)
            config['training']['lr_scheduler'] = 'reduce_on_plateau'
            config['data']['random_seed'] = int(seed)

            # Adjust dropout list to match encoder layers
            num_layers = len(config['model']['encoder_layers'])
            config['model']['dropout'] = dropout_values[:num_layers]

            config['training']['checkpoint_dir'] = 'runs/hypersearch/stage2_architecture'

            output_path = f"{output_dir}/dropout_{dropout_name}_seed{seed}.yaml"
            save_config(config, output_path)
            configs_generated.append(output_path)

    return configs_generated


def _generate_stage2_mixed(best_lr, best_batch, output_dir):
    """Mixed scan: full combinatorial scan of architectures × latent_dims × dropout × seeds."""
    base = load_base_config()
    configs_generated = []

    # Use default values if no variants specified
    archs = list(ARCHITECTURES.items()) if ARCHITECTURES else [('baseline', base['model']['encoder_layers'])]
    latents = LATENT_DIMS if LATENT_DIMS else [base['model']['latent_dim']]
    dropouts = list(DROPOUT_STRATEGIES.items()) if DROPOUT_STRATEGIES else [('progressive', None)]

    # Full combinatorial scan
    for (arch_name, arch_spec), latent_dim, (dropout_name, dropout_values), seed in product(
        archs, latents, dropouts, STAGE2_CONFIG['seeds']
    ):
        config = copy.deepcopy(base)

        # Parse architecture
        encoder_layers, decoder_layers = parse_architecture(arch_spec)

        # Set dropout
        if dropout_values is None:
            # Auto-generate progressive dropout
            dropout = get_progressive_dropout(len(encoder_layers))
            dropout_name = 'progressive'
        else:
            # Use specified dropout, adjusted to encoder length
            dropout = dropout_values[:len(encoder_layers)]

        # Config name
        config['name'] = f'{arch_name}_lat{latent_dim}_drop{dropout_name}_seed{seed}'

        # Training params
        config['training']['learning_rate'] = float(best_lr)
        config['training']['batch_size'] = int(best_batch)
        config['training']['lr_scheduler'] = 'reduce_on_plateau'
        config['data']['random_seed'] = int(seed)

        # Model architecture
        config['model']['encoder_layers'] = encoder_layers
        config['model']['decoder_layers'] = decoder_layers
        config['model']['latent_dim'] = int(latent_dim)
        config['model']['dropout'] = dropout

        config['training']['checkpoint_dir'] = 'runs/hypersearch/stage2_mixed'

        output_path = f"{output_dir}/{config['name']}.yaml"
        save_config(config, output_path)
        configs_generated.append(output_path)

    return configs_generated


def generate_stage3_configs(best_lr, best_batch, best_arch, best_latent, best_dropout,
                           output_dir='configs/hypersearch/stage3'):
    """
    Generate Stage 3 configurations: Fine-tuning.

    Supports two modes controlled by STAGE3_CONFIG['scan_mode']:
    - 'separate': Scan each parameter group separately (default)
    - 'mixed': Full combinatorial scan (not recommended, generates many configs)

    Args:
        best_lr: Best learning rate from Stage 2
        best_batch: Best batch size
        best_arch: Best architecture name (e.g., 'baseline')
        best_latent: Best latent dimension
        best_dropout: Best dropout strategy name
    """
    scan_mode = STAGE3_CONFIG.get('scan_mode', 'separate')

    if scan_mode == 'mixed':
        return _generate_stage3_mixed(best_lr, best_batch, best_arch, best_latent, best_dropout, output_dir)
    else:
        return _generate_stage3_separate(best_lr, best_batch, best_arch, best_latent, best_dropout, output_dir)


def _generate_stage3_separate(best_lr, best_batch, best_arch, best_latent, best_dropout, output_dir):
    """Separate scan: each parameter group scanned independently (original behavior)."""
    base = load_base_config()
    configs_generated = []

    # Get best architecture details
    arch_spec = ARCHITECTURES.get(best_arch, base['model']['encoder_layers'])
    encoder_layers, decoder_layers = parse_architecture(arch_spec)
    num_layers = len(encoder_layers)

    # Get dropout values
    if best_dropout and DROPOUT_STRATEGIES:
        dropout_values = DROPOUT_STRATEGIES.get(best_dropout, get_progressive_dropout(num_layers))
    else:
        dropout_values = get_progressive_dropout(num_layers)

    # Fine-tune learning rate
    for lr_mult in STAGE3_CONFIG['lr_multipliers']:
        for seed in STAGE3_CONFIG['seeds']:
            config = copy.deepcopy(base)

            tuned_lr = best_lr * lr_mult
            config['name'] = f'lr{tuned_lr}_seed{seed}'
            config['training']['learning_rate'] = float(tuned_lr)
            config['training']['batch_size'] = int(best_batch)
            config['training']['lr_scheduler'] = 'reduce_on_plateau'
            config['data']['random_seed'] = int(seed)

            # Apply best architecture
            config['model']['encoder_layers'] = encoder_layers
            config['model']['decoder_layers'] = decoder_layers
            config['model']['latent_dim'] = int(best_latent)
            config['model']['dropout'] = dropout_values[:num_layers]

            config['training']['checkpoint_dir'] = 'runs/hypersearch/stage3_finetune'

            output_path = f"{output_dir}/lr{tuned_lr}_seed{seed}.yaml"
            save_config(config, output_path)
            configs_generated.append(output_path)

    # Fine-tune scheduler parameters (only need 1 seed for quick test)
    for patience, factor in product(
        STAGE3_CONFIG['lr_patience'],
        STAGE3_CONFIG['lr_reduction_factor']
    ):
        for seed in [42]:  # Only 1 seed for scheduler params
            config = copy.deepcopy(base)

            config['name'] = f'sched_p{patience}_f{factor}_seed{seed}'
            config['training']['learning_rate'] = float(best_lr)
            config['training']['batch_size'] = int(best_batch)
            config['training']['lr_scheduler'] = 'reduce_on_plateau'
            config['training']['lr_patience'] = int(patience)
            config['training']['lr_reduction_factor'] = float(factor)
            config['data']['random_seed'] = int(seed)

            config['model']['encoder_layers'] = encoder_layers
            config['model']['decoder_layers'] = decoder_layers
            config['model']['latent_dim'] = int(best_latent)
            config['model']['dropout'] = dropout_values[:num_layers]

            config['training']['checkpoint_dir'] = 'runs/hypersearch/stage3_finetune'

            output_path = f"{output_dir}/sched_p{patience}_f{factor}_seed{seed}.yaml"
            save_config(config, output_path)
            configs_generated.append(output_path)

    # Test batch normalization (only 1 seed)
    for batch_norm in STAGE3_CONFIG['batch_norm']:
        for seed in [42]:
            config = copy.deepcopy(base)

            bn_str = 'bn' if batch_norm else 'nobn'
            config['name'] = f'{bn_str}_seed{seed}'
            config['training']['learning_rate'] = float(best_lr)
            config['training']['batch_size'] = int(best_batch)
            config['training']['lr_scheduler'] = 'reduce_on_plateau'
            config['data']['random_seed'] = int(seed)

            config['model']['encoder_layers'] = encoder_layers
            config['model']['decoder_layers'] = decoder_layers
            config['model']['latent_dim'] = int(best_latent)
            config['model']['dropout'] = dropout_values[:num_layers]
            config['model']['batch_norm'] = batch_norm

            config['training']['checkpoint_dir'] = 'runs/hypersearch/stage3_finetune'

            output_path = f"{output_dir}/{bn_str}_seed{seed}.yaml"
            save_config(config, output_path)
            configs_generated.append(output_path)

    return configs_generated


def _generate_stage3_mixed(best_lr, best_batch, best_arch, best_latent, best_dropout, output_dir):
    """Mixed scan: full combinatorial scan of all Stage 3 parameters."""
    base = load_base_config()
    configs_generated = []

    # Get best architecture details
    arch_spec = ARCHITECTURES.get(best_arch, base['model']['encoder_layers'])
    encoder_layers, decoder_layers = parse_architecture(arch_spec)
    num_layers = len(encoder_layers)

    # Get dropout values
    if best_dropout and DROPOUT_STRATEGIES:
        dropout_values = DROPOUT_STRATEGIES.get(best_dropout, get_progressive_dropout(num_layers))
    else:
        dropout_values = get_progressive_dropout(num_layers)

    # Full combinatorial: LR × patience × factor × batch_norm × seeds
    for lr_mult, patience, factor, batch_norm, seed in product(
        STAGE3_CONFIG['lr_multipliers'],
        STAGE3_CONFIG['lr_patience'],
        STAGE3_CONFIG['lr_reduction_factor'],
        STAGE3_CONFIG['batch_norm'],
        STAGE3_CONFIG['seeds']
    ):
        config = copy.deepcopy(base)

        tuned_lr = best_lr * lr_mult
        bn_str = 'bn' if batch_norm else 'nobn'
        config['name'] = f'lr{lr_mult}x_p{patience}_f{factor}_{bn_str}_seed{seed}'

        # Training params
        config['training']['learning_rate'] = float(tuned_lr)
        config['training']['batch_size'] = int(best_batch)
        config['training']['lr_scheduler'] = 'reduce_on_plateau'
        config['training']['lr_patience'] = int(patience)
        config['training']['lr_reduction_factor'] = float(factor)
        config['data']['random_seed'] = int(seed)

        # Model architecture
        config['model']['encoder_layers'] = encoder_layers
        config['model']['decoder_layers'] = decoder_layers
        config['model']['latent_dim'] = int(best_latent)
        config['model']['dropout'] = dropout_values[:num_layers]
        config['model']['batch_norm'] = batch_norm

        config['training']['checkpoint_dir'] = 'runs/hypersearch/stage3_mixed'

        output_path = f"{output_dir}/{config['name']}.yaml"
        save_config(config, output_path)
        configs_generated.append(output_path)

    return configs_generated


def main():
    parser = argparse.ArgumentParser(description="Generate hyperparameter search configs")
    parser.add_argument('--stage', type=int, required=True, choices=[1, 2, 3],
                       help='Stage number (1, 2, or 3)')

    # Stage 2 arguments
    parser.add_argument('--best-lr', type=float, help='Best LR from Stage 1 (for Stage 2)')
    parser.add_argument('--best-batch', type=int, help='Best batch size from Stage 1 (for Stage 2)')

    # Stage 3 arguments
    parser.add_argument('--best-arch', type=str, choices=list(ARCHITECTURES.keys()),
                       help='Best architecture from Stage 2 (for Stage 3)')
    parser.add_argument('--best-latent', type=int, help='Best latent dim from Stage 2 (for Stage 3)')
    parser.add_argument('--best-dropout', type=str, choices=list(DROPOUT_STRATEGIES.keys()),
                       help='Best dropout strategy from Stage 2 (for Stage 3)')

    args = parser.parse_args()

    if args.stage == 1:
        print("Generating Stage 1 configurations...")
        configs = generate_stage1_configs()
        print(f"Generated {len(configs)} configs in configs/hypersearch/stage1/")
        print(f"\nBreakdown: {len(STAGE1_CONFIG['learning_rate'])} LRs × "
              f"{len(STAGE1_CONFIG['batch_size'])} batches × "
              f"{len(STAGE1_CONFIG['seeds'])} seeds = {len(configs)} configs")

    elif args.stage == 2:
        if args.best_lr is None or args.best_batch is None:
            parser.error("Stage 2 requires --best-lr and --best-batch")

        scan_mode = STAGE2_CONFIG.get('scan_mode', 'separate')
        print(f"Generating Stage 2 configurations (scan_mode='{scan_mode}')...")
        configs = generate_stage2_configs(args.best_lr, args.best_batch)
        print(f"Generated {len(configs)} configs in configs/hypersearch/stage2/")
        print(f"\nBreakdown:")

        if scan_mode == 'mixed':
            # Mixed mode: full combinatorial
            n_archs = len(ARCHITECTURES) if ARCHITECTURES else 1
            n_latents = len(LATENT_DIMS) if LATENT_DIMS else 1
            n_dropouts = len(DROPOUT_STRATEGIES) if DROPOUT_STRATEGIES else 1
            n_seeds = len(STAGE2_CONFIG['seeds'])
            total = n_archs * n_latents * n_dropouts * n_seeds

            print(f"  Mixed scan (combinatorial):")
            print(f"    {n_archs} architectures × {n_latents} latent dims × {n_dropouts} dropout strategies × {n_seeds} seeds = {total}")
        else:
            # Separate mode: each parameter scanned independently
            arch_count = len(ARCHITECTURES) * 3 if ARCHITECTURES else 0
            print(f"  - {len(ARCHITECTURES)} architectures × 3 seeds = {arch_count}")

            latent_count = max(0, (len(LATENT_DIMS) - 1) * 3)
            print(f"  - {max(0, len(LATENT_DIMS)-1)} latent dims × 3 seeds = {latent_count}")

            dropout_count = max(0, (len(DROPOUT_STRATEGIES) - 1) * 3) if DROPOUT_STRATEGIES else 0
            print(f"  - {max(0, len(DROPOUT_STRATEGIES)-1)} dropout strategies × 3 seeds = {dropout_count}")

    elif args.stage == 3:
        required = ['best_lr', 'best_batch', 'best_arch', 'best_latent', 'best_dropout']
        if not all(getattr(args, arg) for arg in required):
            required_flags = ', '.join([f"--{arg.replace('_', '-')}" for arg in required])
            parser.error(f"Stage 3 requires: {required_flags}")

        print("Generating Stage 3 configurations...")
        configs = generate_stage3_configs(
            args.best_lr, args.best_batch, args.best_arch,
            args.best_latent, args.best_dropout
        )
        print(f"Generated {len(configs)} configs in configs/hypersearch/stage3/")
        print(f"\nBreakdown:")
        print(f"  - {len(STAGE3_CONFIG['lr_multipliers'])} LR variants × 3 seeds = {len(STAGE3_CONFIG['lr_multipliers']) * 3}")
        print(f"  - {len(STAGE3_CONFIG['lr_patience']) * len(STAGE3_CONFIG['lr_reduction_factor'])} scheduler combos × 1 seed")
        print(f"  - {len(STAGE3_CONFIG['batch_norm'])} batch_norm variants × 1 seed")

    print("\n✓ Configuration generation complete!")
    print(f"\nNext steps:")
    if args.stage == 1:
        print("  1. Review configs in configs/hypersearch/stage1/")
        print("  2. Submit jobs: sbatch jobs/submit_hypersearch_stage1.sh")
        print("  3. Analyze results: python scripts/analyze_hypersearch_results.py --stage 1")
    elif args.stage == 2:
        print("  1. Review configs in configs/hypersearch/stage2/")
        print("  2. Submit jobs: sbatch jobs/submit_hypersearch_stage2.sh")
        print("  3. Analyze results: python scripts/analyze_hypersearch_results.py --stage 2")
    else:
        print("  1. Review configs in configs/hypersearch/stage3/")
        print("  2. Submit jobs: sbatch jobs/submit_hypersearch_stage3.sh")
        print("  3. Analyze results: python scripts/analyze_hypersearch_results.py --stage 3")


if __name__ == '__main__':
    main()
