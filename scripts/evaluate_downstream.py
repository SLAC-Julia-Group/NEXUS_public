#!/usr/bin/env python3
"""
Evaluate trained downstream task model (classification or regression).

Usage:
    python scripts/evaluate_downstream.py --config configs/downstream/sm_mc_classification/downstream_classification.yaml
    python scripts/evaluate_downstream.py --config configs/downstream/regression/downstream_regression.yaml
    python scripts/evaluate_downstream.py --config ... --model runs/my_run/training/best_model.keras
"""

import argparse
import sys
from pathlib import Path

import tensorflow as tf

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import Config
from src.models.downstream import (
    ClassificationModel,
    RegressionModel,
    MultiTaskModel,
    extract_encoder_from_autoencoder,
)
from src.data.multi_dataset_loader import (
    load_and_prepare_multi_dataset,
    load_and_prepare_regression_dataset,
    load_and_prepare_multitask_dataset,
    load_regression_dataset,
    create_regression_dataset,
    load_multitask_dataset,
    create_multitask_dataset,
)
from src.evaluation.classification_evaluator import ClassificationEvaluator
from src.evaluation.regression_evaluator import RegressionEvaluator
from src.evaluation.multitask_evaluator import MultiTaskEvaluator


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate downstream task model")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to downstream config file")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to model weights (default: runs/{name}/training/best_model.keras)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Override evaluation output directory (default: runs/{name}/evaluations)")
    return parser.parse_args()


def _build_encoder(config, pretrained_config):
    return extract_encoder_from_autoencoder(
        autoencoder_path=config.pretrained_model_path,
        config=pretrained_config,
        reinitialize_weights=False
    )


def main():
    args = parse_args()

    config = Config.from_yaml(args.config)
    task_type = getattr(config, 'type', 'classification')

    print(f"\n{'='*80}")
    print(f"DOWNSTREAM TASK EVALUATION: {task_type.upper()}")
    print(f"{'='*80}\n")

    if not hasattr(config, 'datasets') or not config.datasets:
        raise ValueError("Config must specify 'datasets' list.")

    # ========== Data ==========
    print(f"\n{'='*80}")
    print("LOADING TEST DATA")
    print(f"{'='*80}\n")

    if task_type == 'multitask':
        datasets = load_and_prepare_multitask_dataset(config=config, splits=['val', 'test'])
    elif task_type == 'regression':
        # val needed for per-val evaluation after test; skip train
        datasets = load_and_prepare_regression_dataset(config=config, splits=['val', 'test'])
    else:
        datasets = load_and_prepare_multi_dataset(config=config, splits=['test'])

    test_dataset = datasets['test']

    # ========== Rebuild Model ==========
    print(f"\n{'='*80}")
    print("LOADING TRAINED MODEL")
    print(f"{'='*80}\n")

    if args.model is not None:
        model_path = Path(args.model)
    else:
        model_path = Path('runs') / config.name / 'training' / 'best_model.keras'

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Please train the model first using train_downstream.py"
        )

    pretrained_config = Config.from_yaml(config.pretrained_config_path)
    encoder = _build_encoder(config, pretrained_config)

    head_config = {
        'hidden_layers': config.head_hidden_layers,
        'activation':    getattr(config, 'head_activation', 'relu'),
        'dropout':       getattr(config, 'head_dropout', 0.0),
        'batch_norm':    getattr(config, 'head_batch_norm', False),
    }

    if task_type == 'multitask':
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
        model = RegressionModel(
            config=config,
            encoder=encoder,
            freeze_encoder=config.freeze_encoder,
            head_config=head_config,
            name="regression_model"
        )
    else:
        model = ClassificationModel(
            config=config,
            encoder=encoder,
            num_classes=config.num_classes,
            freeze_encoder=config.freeze_encoder,
            head_config=head_config,
            name="classification_model"
        )

    # Initialize with one dummy batch, then load weights
    for batch in test_dataset.take(1):
        _ = model((batch[0], batch[1]), training=False)
        break
    model.load_weights(str(model_path))
    print(f"Loaded weights from: {model_path}")

    # ========== Evaluate ==========
    print(f"\n{'='*80}")
    print("EVALUATING")
    print(f"{'='*80}\n")

    eval_output_dir = Path(args.output_dir) if args.output_dir else None

    if task_type == 'multitask':
        evaluator = MultiTaskEvaluator(model=model, config=config,
                                       output_dir=eval_output_dir)
        results, predictions = evaluator.evaluate(test_dataset)

        # Also evaluate on val set
        print(f"\n--- Evaluating VAL set ---")
        val_evaluator = MultiTaskEvaluator(
            model=model, config=config,
            output_dir=evaluator.output_dir / 'val'
        )
        val_evaluator.evaluate(datasets['val'])

        # Per-source evaluation
        if len(config.datasets) >= 1:
            print(f"\n{'='*80}")
            print("PER-SOURCE EVALUATION")
            print(f"{'='*80}")
            random_seed = getattr(config, 'random_seed', 42)
            sampling_mode = getattr(config, 'sampling_mode',
                                    getattr(config, 'dsid_sampling_mode', None))
            for ds_cfg in config.datasets:
                source_name = ds_cfg['name']
                print(f"\n  Evaluating source: {source_name}")
                tracks_s, masks_s, reg_s, clf_s, weights_s = load_multitask_dataset(
                    dataset_configs=[ds_cfg],
                    split='test',
                    regression_target_keys=config.regression_target_keys,
                    classification_label_key=config.classification_label_key,
                    num_classes=config.num_classes,
                    random_seed=random_seed,
                    load_weights=True,
                    train_data_fraction=1.0,
                    sampling_mode=sampling_mode,
                )
                source_test_ds = create_multitask_dataset(
                    tracks=tracks_s, masks=masks_s,
                    regression_targets=reg_s,
                    classification_labels=clf_s,
                    batch_size=config.batch_size,
                    shuffle=False,
                    random_seed=random_seed,
                    weights=weights_s,
                )
                source_out_dir = evaluator.output_dir / 'per_source' / source_name
                source_evaluator = MultiTaskEvaluator(
                    model=model, config=config, output_dir=source_out_dir
                )
                source_evaluator.evaluate(source_test_ds)
                print(f"    → {source_out_dir}")

        print(f"\nResults: {evaluator.output_dir}")

    elif task_type == 'regression':
        evaluator = RegressionEvaluator(model=model, config=config,
                                        output_dir=eval_output_dir)
        results, _ = evaluator.evaluate(test_dataset)

        # Also evaluate on val set → saves to evaluations/val/ for fraction-scan plots
        print(f"\n--- Evaluating VAL set ---")
        val_evaluator = RegressionEvaluator(
            model=model, config=config,
            output_dir=evaluator.output_dir / 'val'
        )
        val_evaluator.evaluate(datasets['val'])

        print(f"\n{'='*80}")
        print("EVALUATION RESULTS SUMMARY")
        print(f"{'='*80}\n")
        print(f"Test Loss: {results['test_loss']:.6f}")
        print(f"MAE:       {results['mae']:.4f}")
        print(f"RMSE:      {results['rmse']:.4f}")
        print(f"R²:        {results['r2']:.4f}")
        print(f"Pearson:   {results['pearson']:.4f}")
        if results.get('regression_mode') == 'binned':
            print(f"Bin Acc:   {results.get('bin_accuracy', 'N/A'):.4f}")
        if results.get('has_weights'):
            print(f"MAE (weighted):  {results['mae_weighted']:.4f}")
            print(f"RMSE (weighted): {results['rmse_weighted']:.4f}")

        print(f"\nResults: {evaluator.output_dir}")

        # Per-source evaluation (one set of plots per dataset)
        if len(config.datasets) >= 1:
            print(f"\n{'='*80}")
            print("PER-SOURCE EVALUATION")
            print(f"{'='*80}")
            random_seed = getattr(config, 'random_seed', 42)
            for ds_cfg in config.datasets:
                source_name = ds_cfg['name']
                print(f"\n  Evaluating source: {source_name}")
                tracks_s, masks_s, targets_s, weights_s = load_regression_dataset(
                    dataset_configs=[ds_cfg],
                    split='test',
                    random_seed=random_seed,
                    load_weights=True,
                    train_data_fraction=1.0,
                )
                source_test_ds = create_regression_dataset(
                    tracks=tracks_s, masks=masks_s, targets=targets_s,
                    batch_size=config.batch_size, shuffle=False,
                    random_seed=random_seed, weights=weights_s,
                )
                source_out_dir = evaluator.output_dir / 'per_source' / source_name
                source_evaluator = RegressionEvaluator(
                    model=model, config=config, output_dir=source_out_dir
                )
                source_evaluator.evaluate(source_test_ds)
                print(f"    → {source_out_dir}")

    else:
        class_names = getattr(config, 'eval_class_names', None)
        evaluator = ClassificationEvaluator(model=model, config=config, class_names=class_names,
                                            output_dir=eval_output_dir)
        results, predictions = evaluator.evaluate(test_dataset)

        print(f"\n{'='*80}")
        print("EVALUATION RESULTS SUMMARY")
        print(f"{'='*80}\n")
        print(f"Test Loss: {results['test_loss']:.6f}")

        if results.get('has_weights', False):
            print(f"\nWeighted Metrics:")
            print(f"  Accuracy:  {results['overall_accuracy_weighted']:.4f}")
            print(f"  Precision: {results['macro_precision_weighted']:.4f}")
            print(f"  Recall:    {results['macro_recall_weighted']:.4f}")
            print(f"  F1 Score:  {results['macro_f1_weighted']:.4f}")
            print(f"\nUnweighted Metrics:")
            print(f"  Accuracy:  {results['overall_accuracy_unweighted']:.4f}")
            print(f"  Precision: {results['macro_precision_unweighted']:.4f}")
            print(f"  Recall:    {results['macro_recall_unweighted']:.4f}")
            print(f"  F1 Score:  {results['macro_f1_unweighted']:.4f}")
        else:
            print(f"\nAccuracy:  {results['overall_accuracy_unweighted']:.4f}")
            print(f"Precision: {results['macro_precision_unweighted']:.4f}")
            print(f"Recall:    {results['macro_recall_unweighted']:.4f}")
            print(f"F1 Score:  {results['macro_f1_unweighted']:.4f}")

        print(f"\nResults: {evaluator.output_dir}")


if __name__ == "__main__":
    main()
