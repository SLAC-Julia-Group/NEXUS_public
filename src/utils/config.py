"""
Simplified configuration management.
"""

import yaml
import json
from typing import List, Optional, Any
from pathlib import Path


class Cut:
    """Feature cut."""
    def __init__(self, feature: str, min: float = None, max: float = None):
        self.feature = feature
        self.min = min
        self.max = max

    def apply(self, values):
        """Apply cut to array."""
        import numpy as np
        mask = np.ones(len(values), dtype=bool)
        if self.min is not None:
            mask &= (values >= self.min)
        if self.max is not None:
            mask &= (values <= self.max)
        return mask


class Config:
    """Main configuration - all settings in one place."""

    def __init__(self, **kwargs):
        # Store all as attributes
        for k, v in kwargs.items():
            setattr(self, k, v)
        # Store config path for reference
        self.config_path = kwargs.get('config_path', None)

    @classmethod
    def from_dict(cls, cfg_dict: dict, config_path: str = None) -> 'Config':
        """
        Load from dictionary (flexible loader for different config types).

        This method intelligently detects config type and loads accordingly:
        - Foundation model configs: standard structure with data/model/training
        - Downstream task configs: pretrained/data/model/training structure
        """
        # Flatten nested dict to kwargs
        kwargs = {'name': cfg_dict['name'], 'config_path': config_path}

        # Detect config type
        is_downstream = 'pretrained' in cfg_dict

        if is_downstream:
            # DOWNSTREAM TASK CONFIG
            # Store entire sections as nested dicts
            if 'pretrained' in cfg_dict:
                for k, v in cfg_dict['pretrained'].items():
                    kwargs[f'pretrained_{k}'] = v

            if 'data' in cfg_dict:
                for k, v in cfg_dict['data'].items():
                    kwargs[k] = v

            if 'model' in cfg_dict:
                for k, v in cfg_dict['model'].items():
                    if k == 'head' and isinstance(v, dict):
                        # Flatten head config
                        for hk, hv in v.items():
                            kwargs[f'head_{hk}'] = hv
                    else:
                        kwargs[k] = v

            if 'training' in cfg_dict:
                for k, v in cfg_dict['training'].items():
                    kwargs[k] = v

            if 'evaluation' in cfg_dict:
                for k, v in cfg_dict['evaluation'].items():
                    # Handle nested plots config
                    if k == 'plots' and isinstance(v, dict):
                        # Flatten plots.confusion_matrix config
                        if 'confusion_matrix' in v and isinstance(v['confusion_matrix'], dict):
                            for cm_key, cm_val in v['confusion_matrix'].items():
                                kwargs[f'confusion_matrix_{cm_key}'] = cm_val
                        # Keep full plots dict for other uses
                        kwargs[f'eval_{k}'] = v
                    elif k == 'class_mapping':
                        # Store class mapping directly (evaluation-time class remapping)
                        # Format: {'eval_class_name': [original_class_indices]}
                        kwargs['eval_class_mapping'] = v
                    else:
                        kwargs[f'eval_{k}'] = v

            return cls(**kwargs)

        else:
            # FOUNDATION MODEL CONFIG (original behavior)
            return cls._from_foundation_dict(cfg_dict, config_path)

    @classmethod
    def _from_foundation_dict(cls, cfg: dict, config_path: str = None) -> 'Config':
        """Load foundation model config (original logic)."""
        # Parse cuts
        track_cuts = [Cut(**c) for c in cfg['data'].get('track_cuts', [])]
        jet_cuts = [Cut(**c) for c in cfg['data'].get('jet_cuts', [])]
        electron_cuts = [Cut(**c) for c in cfg['data'].get('electron_cuts', [])]

        return cls(
            name=cfg['name'],
            config_path=config_path,
            # Data
            data_path=cfg['data']['data_path'],
            run_numbers=cfg['data']['run_numbers'],
            signal_keys=cfg['data'].get('signal_keys', []),
            # SM MC fields (NEW)
            sm_mc_dsids=cfg['data'].get('sm_mc_dsids', []),
            sm_mc_release=cfg['data'].get('sm_mc_release', '2024r-pp'),
            sm_mc_skim=cfg['data'].get('sm_mc_skim', ''),
            # Negative weight filtering (per split) - DEPRECATED, moved to downstream
            filter_negative_weights=cfg['data'].get('filter_negative_weights', {}),
            # Three-level event limits (SM MC)
            event_limit=cfg['data'].get('event_limit'),
            events_per_dsid_limit=cfg['data'].get('events_per_dsid_limit'),
            catalog_limit=cfg['data'].get('catalog_limit'),
            track_features=cfg['data']['track_features'],
            track_cuts=track_cuts,
            max_tracks=cfg['data']['max_tracks'],
            sort_by=cfg['data'].get('sort_by', 'pt'),
            model_input_features=cfg['data'].get('model_input_features', cfg['data']['track_features']),
            jet_features=cfg['data'].get('jet_features', []),
            jet_cuts=jet_cuts,
            max_jets=cfg['data'].get('max_jets', 10),
            electron_features=cfg['data'].get('electron_features', []),
            electron_cuts=electron_cuts,
            max_electrons=cfg['data'].get('max_electrons', 5),
            padding_value=cfg['data'].get('padding_value', 0.0),
            track_preprocessing=cfg['data'].get('track_preprocessing', {}),
            jet_preprocessing=cfg['data'].get('jet_preprocessing', {}),
            electron_preprocessing=cfg['data'].get('electron_preprocessing', {}),
            train_fraction=cfg['data'].get('train_fraction', 0.7),
            val_fraction=cfg['data'].get('val_fraction', 0.15),
            test_fraction=cfg['data'].get('test_fraction', 0.15),
            # Fraction of the already-prepared train.npz to actually train on
            # (1.0 = all). Lets scans run on a subset without re-preparing data.
            train_subsample=cfg['data'].get('train_subsample', 1.0),
            shuffle=cfg['data'].get('shuffle', True),
            random_seed=cfg['data'].get('random_seed', 42),
            output_dir=cfg['data'].get('output_dir', 'processed_data'),
            save_plots=cfg['data'].get('save_plots', True),
            plot_config=cfg['data'].get('plot_config', {}),
            regression_targets=cfg['data'].get('regression_targets', None),
            # Model
            model_type=cfg['model']['type'],
            # MLP autoencoder params (optional for transformer backbone)
            encoder_layers=cfg['model'].get('encoder_layers'),
            latent_dim=cfg['model']['latent_dim'],
            decoder_layers=cfg['model'].get('decoder_layers'),
            activation=cfg['model'].get('activation', 'relu'),
            dropout=cfg['model'].get('dropout', 0.1),
            batch_norm=cfg['model'].get('batch_norm', True),
            loss=cfg['model'].get('loss', 'mse'),
            use_variational=cfg['model'].get('use_variational', False),
            beta=cfg['model'].get('beta', 1.0),
            # Transformer backbone params (only used when type='transformer_autoencoder')
            d_model=cfg['model'].get('d_model', 128),
            num_layers=cfg['model'].get('num_layers', 3),
            num_heads=cfg['model'].get('num_heads', 4),
            ffn_dim=cfg['model'].get('ffn_dim', 256),
            attention_dropout=cfg['model'].get('attention_dropout', 0.0),
            positional_encoding=cfg['model'].get('positional_encoding', 'none'),
            # Training
            batch_size=cfg['training']['batch_size'],
            epochs=cfg['training']['epochs'],
            learning_rate=cfg['training']['learning_rate'],
            mixed_precision=cfg['training'].get('mixed_precision'),  # e.g. 'bfloat16'
            weight_decay=cfg['training'].get('weight_decay', 0.00001),
            lr_scheduler=cfg['training'].get('lr_scheduler'),
            warmup_epochs=cfg['training'].get('warmup_epochs', 5),
            grad_clip=cfg['training'].get('grad_clip'),
            checkpoint_dir=cfg['training'].get('checkpoint_dir', 'checkpoints'),
            save_every=cfg['training'].get('save_every', 10),
            keep_best=cfg['training'].get('keep_best', True),
            log_every=cfg['training'].get('log_every', 100),
            eval_every=cfg['training'].get('eval_every', 1),
            device=cfg['training'].get('device', 'cuda'),
            num_workers=cfg['training'].get('num_workers', 4),
            patience=cfg['training'].get('patience'),
            # Evaluation
            evaluation=cfg.get('evaluation', {})
        )

    @classmethod
    def from_yaml(cls, path: str) -> 'Config':
        """Load from YAML file (supports both foundation and downstream configs)."""
        with open(path) as f:
            cfg = yaml.safe_load(f)

        # Use the flexible from_dict loader
        return cls.from_dict(cfg, config_path=path)


def parse_run_numbers(run_spec: Any, atlas_index_path: str = None) -> List[str]:
    """
    Parse run_numbers specification.

    Examples:
        "all" -> all runs
        ["311481", "311473"] -> specific runs
        "first:10" -> first 10
        "last:5" -> last 5
        "random:20" -> random 20
    """
    if atlas_index_path is None:
        atlas_index_path = "atlas_data/atlas_index.json"

    with open(atlas_index_path) as f:
        all_runs = sorted(json.load(f)['catalog_counts'].keys())

    if isinstance(run_spec, list):
        return run_spec

    if run_spec == "all":
        return all_runs

    if isinstance(run_spec, str) and ":" in run_spec:
        mode, count = run_spec.split(":")
        count = int(count)

        if mode == "first":
            return all_runs[:count]
        elif mode == "last":
            return all_runs[-count:]
        elif mode == "random":
            import random
            random.seed(42)
            return random.sample(all_runs, min(count, len(all_runs)))

    raise ValueError(f"Invalid run_numbers: {run_spec}")
