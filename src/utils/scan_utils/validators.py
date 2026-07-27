"""
Validation utilities for parameter scan scripts.

Provides common validation logic for model types, config paths,
and pretrained model paths.
"""

import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple


def validate_model_types(model_types: List[str], config_map: Dict[str, str]) -> None:
    """
    Validate that all model types are known and have existing config files.

    Args:
        model_types: List of model type names (e.g., ['fx', 'ft'])
        config_map: Dict mapping model type -> config file path

    Raises:
        SystemExit: If validation fails
    """
    for mt in model_types:
        if mt not in config_map:
            print(f"Error: Unknown model type '{mt}'. Valid: {list(config_map.keys())}")
            sys.exit(1)
        if not Path(config_map[mt]).exists():
            print(f"Error: Config not found: {config_map[mt]}")
            sys.exit(1)


def validate_pretrained_paths(pretrained_run_dir: Path) -> Tuple[Path, Path]:
    """
    Validate pretrained model and config paths exist.

    Args:
        pretrained_run_dir: Path to pretrained model run directory

    Returns:
        Tuple of (model_path, config_path)

    Raises:
        SystemExit: If validation fails
    """
    pretrained_model_path = pretrained_run_dir / "training/best_model.keras"
    pretrained_config_path = pretrained_run_dir / "config.yaml"

    if not pretrained_model_path.exists():
        print(f"Error: Pretrained model not found: {pretrained_model_path}")
        sys.exit(1)
    if not pretrained_config_path.exists():
        print(f"Error: Pretrained config not found: {pretrained_config_path}")
        sys.exit(1)

    return pretrained_model_path, pretrained_config_path


def warn_if_config_mismatch(first_config_path: str, pretrained_model_path: Path) -> None:
    """
    Warn if base config file references different pretrained model than CLI argument.

    Args:
        first_config_path: Path to first config template file
        pretrained_model_path: Pretrained model path from CLI argument
    """
    with open(first_config_path, 'r') as f:
        base_text = f.read()
        match = re.search(r'^\s*model_path:\s*"?([^"\n]+)"?', base_text, re.MULTILINE)
        if match:
            base_path = match.group(1).strip()
            if base_path != str(pretrained_model_path):
                print(f"Warning: Base config has different pretrained model ({base_path})")
                print(f"         Using CLI argument: {pretrained_model_path}")
