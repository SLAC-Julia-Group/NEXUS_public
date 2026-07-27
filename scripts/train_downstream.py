#!/usr/bin/env python3
"""
Train downstream task model (classification or regression) using pretrained encoder.

Usage:
    python scripts/train_downstream.py --config configs/downstream/sm_mc_classification/downstream_classification.yaml
    python scripts/train_downstream.py --config configs/downstream/regression/downstream_regression.yaml
"""

import argparse
import sys
from pathlib import Path

import tensorflow as tf

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import Config
from src.models.downstream import (
    extract_encoder_from_autoencoder,
    encoder_latent_dim,
    ClassificationModel,
    RegressionModel,
    MultiTaskModel,
)
from src.data.multi_dataset_loader import (
    load_and_prepare_multi_dataset,
    load_and_prepare_regression_dataset,
    load_and_prepare_multitask_dataset,
)
from src.training.downstream_trainer import DownstreamTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train downstream task model")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to downstream config file")
    return parser.parse_args()


def main():
    args = parse_args()

    config = Config.from_yaml(args.config)
    task_type = getattr(config, 'type', 'classification')

    print(f"\n{'='*80}")
    print(f"DOWNSTREAM TASK: {task_type.upper()}")
    print(f"{'='*80}\n")

    # ========== Pretrained Encoder ==========
    print(f"Loading config from: {args.config}")
    pretrained_config = Config.from_yaml(config.pretrained_config_path)
    encoder = extract_encoder_from_autoencoder(
        autoencoder_path=config.pretrained_model_path,
        config=pretrained_config,
        reinitialize_weights=config.pretrained_reinitialize_weights
    )
    print(f"Encoder: {encoder.count_params():,} params  |  latent_dim={encoder_latent_dim(encoder)}")

    head_config = {
        'hidden_layers': config.head_hidden_layers,
        'activation':    getattr(config, 'head_activation', 'relu'),
        'dropout':       getattr(config, 'head_dropout', 0.0),
        'batch_norm':    getattr(config, 'head_batch_norm', False),
    }

    # ========== Data + Model (dispatched by type) ==========
    print(f"\n{'='*80}")
    print("LOADING DATA")
    print(f"{'='*80}\n")

    if not hasattr(config, 'datasets') or not config.datasets:
        raise ValueError("Config must specify 'datasets' list.")

    if task_type == 'multitask':
        datasets = load_and_prepare_multitask_dataset(config=config)
        model = MultiTaskModel(
            config=config,
            encoder=encoder,
            num_regression_targets=len(config.regression_target_keys),
            num_classes=config.num_classes,
            freeze_encoder=config.freeze_encoder,
            head_config=head_config,
            name="multitask_model"
        )
    elif task_type == 'regression':
        datasets = load_and_prepare_regression_dataset(config=config)
        model = RegressionModel(
            config=config,
            encoder=encoder,
            freeze_encoder=config.freeze_encoder,
            head_config=head_config,
            name="regression_model"
        )
    else:
        # Default: classification
        datasets = load_and_prepare_multi_dataset(config=config)
        model = ClassificationModel(
            config=config,
            encoder=encoder,
            num_classes=config.num_classes,
            freeze_encoder=config.freeze_encoder,
            head_config=head_config,
            name="classification_model"
        )

    train_dataset = datasets['train']

    # Initialize model with one dummy batch
    for batch in train_dataset.take(1):
        _ = model((batch[0], batch[1]), training=False)
        break

    print("\nModel initialized successfully")

    # ========== Train ==========
    print(f"\n{'='*80}")
    print("INITIALIZING TRAINER")
    print(f"{'='*80}\n")

    trainer = DownstreamTrainer(model=model, config=config)
    trainer.train(train_data=train_dataset, val_data=datasets['val'])

    print(f"\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}\n")
    print(f"Best model: {trainer.run_dir / 'best_model.keras'}")
    print(f"Logs:       {trainer.run_dir / 'training_log.json'}")
    print(f"\nTo evaluate: python scripts/evaluate_downstream.py --config {args.config}")


if __name__ == "__main__":
    main()
