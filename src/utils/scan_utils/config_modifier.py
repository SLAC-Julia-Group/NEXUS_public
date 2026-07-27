"""
Shared configuration modification utilities for parameter scans.

Provides unified YAML config text modification via regex substitution,
used by both fraction_scan and lr_scan scripts.
"""

import re
from typing import Optional, Union, List


def modify_downstream_config(
    config_text: str,
    run_name: str,
    seed: int,
    pretrained_model_path: str,
    pretrained_config_path: str,
    train_data_fraction: Optional[float] = None,
    head_learning_rate: Optional[float] = None,
    encoder_learning_rate: Optional[float] = None,
    epochs: Optional[int] = None,
    hidden_layers: Optional[list] = None,
    head_dropout: Optional[Union[float, List[float]]] = None,
    head_weight_decay: Optional[float] = None,
    encoder_weight_decay: Optional[float] = None,
    batch_size: Optional[int] = None,
) -> str:
    """
    Modify downstream task config text using regex substitution.

    Preserves YAML structure while updating specific fields. Handles:
    - name field
    - random seeds (in both data and training sections)
    - train_data_fraction
    - head_learning_rate, encoder_learning_rate
    - head_weight_decay, encoder_weight_decay
    - epochs
    - pretrained model/config paths
    - hidden_layers (classification head architecture)
    - head_dropout (single value or per-layer list)

    Args:
        config_text: Original YAML config as string
        run_name: New name for the run
        seed: Random seed to use in both data and training sections
        pretrained_model_path: Path to pretrained model.keras
        pretrained_config_path: Path to pretrained config.yaml
        train_data_fraction: Optional training data fraction
        head_learning_rate: Optional head learning rate
        encoder_learning_rate: Optional encoder learning rate
        epochs: Optional number of epochs
        hidden_layers: Optional list of hidden layer sizes for classification head
                       None = keep template setting, [] = linear probe
        head_dropout: Optional dropout rate(s) for classification head
                      None = keep template setting
                      float = same dropout for all hidden layers
                      List[float] = per-layer dropout rates
        head_weight_decay: Optional weight decay for head optimizer
                           None = keep template setting
        encoder_weight_decay: Optional weight decay for encoder optimizer
                              None = keep template setting

    Returns:
        Modified config text
    """
    # 1. Update name field
    config_text = re.sub(
        r'^name:.*$',
        f'name: {run_name}',
        config_text,
        flags=re.MULTILINE
    )

    # 2. Update train_data_fraction (if provided)
    # This supports BOTH dsid_sampling mode AND sampling mode:
    # - For dsid_sampling mode: train_data_fraction scales DSID counts
    # - For sampling mode: we also update sampling.train.fraction
    if train_data_fraction is not None:
        # Update train_data_fraction field (for dsid_sampling mode)
        config_text = re.sub(
            r'^(\s*)train_data_fraction:.*$',
            f'\\1train_data_fraction: {train_data_fraction}',
            config_text,
            flags=re.MULTILINE
        )

        # Update sampling.train.fraction field (for sampling mode)
        # Pattern matches: train: {offset: X, limit: Y, fraction: Z}
        # Replaces fraction value while preserving offset and limit
        config_text = re.sub(
            r'(train:\s*\{[^}]*fraction:\s*)[\d.]+([^}]*\})',
            f'\\g<1>{train_data_fraction}\\2',
            config_text
        )

    # 3. Update head_learning_rate (if provided)
    if head_learning_rate is not None:
        config_text = re.sub(
            r'^(\s*)head_learning_rate:.*$',
            f'\\1head_learning_rate: {head_learning_rate:.10f}'.rstrip('0').rstrip('.'),
            config_text,
            flags=re.MULTILINE
        )

    # 4. Update encoder_learning_rate (if provided)
    if encoder_learning_rate is not None:
        config_text = re.sub(
            r'^(\s*)encoder_learning_rate:.*$',
            f'\\1encoder_learning_rate: {encoder_learning_rate:.10f}'.rstrip('0').rstrip('.'),
            config_text,
            flags=re.MULTILINE
        )

    # 5. Update epochs (if provided)
    if epochs is not None:
        config_text = re.sub(
            r'^(\s*)epochs:.*$',
            f'\\1epochs: {epochs}',
            config_text,
            flags=re.MULTILINE
        )

    # 6. Update head_weight_decay (if provided)
    if head_weight_decay is not None:
        config_text = re.sub(
            r'^(\s*)head_weight_decay:.*$',
            f'\\1head_weight_decay: {head_weight_decay:.10f}'.rstrip('0').rstrip('.'),
            config_text,
            flags=re.MULTILINE
        )

    # 7. Update encoder_weight_decay (if provided)
    if encoder_weight_decay is not None:
        config_text = re.sub(
            r'^(\s*)encoder_weight_decay:.*$',
            f'\\1encoder_weight_decay: {encoder_weight_decay:.10f}'.rstrip('0').rstrip('.'),
            config_text,
            flags=re.MULTILINE
        )

    # 7b. Update batch_size (if provided) — e.g. the Transformer backbone needs a
    # smaller downstream batch than the MLP to fit per-track sequence activations.
    if batch_size is not None:
        config_text = re.sub(
            r'^(\s*)batch_size:.*$',
            f'\\1batch_size: {batch_size}',
            config_text,
            flags=re.MULTILINE
        )

    # 8. Update random seeds in both data and training sections
    config_text = _update_seeds_in_sections(config_text, seed)

    # 9. Replace pretrained paths
    config_text = re.sub(
        r'^(\s*)model_path:.*$',
        f'\\1model_path: "{pretrained_model_path}"',
        config_text,
        flags=re.MULTILINE
    )
    config_text = re.sub(
        r'^(\s*)config_path:.*$',
        f'\\1config_path: "{pretrained_config_path}"',
        config_text,
        flags=re.MULTILINE
    )

    # 10. Update hidden_layers (if provided, including empty list for linear probe)
    if hidden_layers is not None:
        config_text = _update_hidden_layers(config_text, hidden_layers)

    # 11. Update head_dropout (if provided)
    if head_dropout is not None:
        config_text = _update_head_dropout(config_text, head_dropout)

    return config_text


def _update_seeds_in_sections(config_text: str, new_seed: int) -> str:
    """
    Update random_seed fields in both data and training sections.

    Uses section tracking to ensure seeds are updated in correct context.
    This is necessary because downstream configs have separate seeds for
    data sampling vs. training dynamics.

    Args:
        config_text: YAML config text
        new_seed: Seed value to use

    Returns:
        Modified config text with updated seeds
    """
    lines = config_text.split('\n')
    new_lines = []
    in_data_section = False
    in_training_section = False
    data_seed_updated = False
    training_seed_updated = False

    for line in lines:
        # Track which section we're in
        if re.match(r'^data:', line):
            in_data_section = True
            in_training_section = False
        elif re.match(r'^training:', line):
            in_training_section = True
            in_data_section = False
        elif re.match(r'^[a-z]', line) and ':' in line:
            # Top-level section (not indented)
            if not line.startswith('  '):
                in_data_section = False
                in_training_section = False

        # Update random_seed in the appropriate section
        if in_data_section and not data_seed_updated and re.match(r'^  random_seed:', line):
            line = f'  random_seed: {new_seed}'
            data_seed_updated = True
        elif in_training_section and not training_seed_updated and re.match(r'^  random_seed:', line):
            line = f'  random_seed: {new_seed}'
            training_seed_updated = True

        new_lines.append(line)

    return '\n'.join(new_lines)


def _update_hidden_layers(config_text: str, hidden_layers: list) -> str:
    """
    Update hidden_layers field in the model.head section.

    Args:
        config_text: YAML config text
        hidden_layers: List of hidden layer sizes, or empty list for linear probe

    Returns:
        Modified config text with updated hidden_layers
    """
    # Format the hidden_layers value
    if len(hidden_layers) == 0:
        # Empty list = linear probe, use null for cleaner YAML
        hidden_layers_str = "null"
    else:
        # Format as YAML list: [128, 64]
        hidden_layers_str = str(hidden_layers)

    # Replace the hidden_layers line
    config_text = re.sub(
        r'^(\s*)hidden_layers:.*$',
        f'\\1hidden_layers: {hidden_layers_str}',
        config_text,
        flags=re.MULTILINE
    )

    return config_text


def _update_head_dropout(config_text: str, head_dropout: Union[float, List[float]]) -> str:
    """
    Update dropout field in the model.head section.

    Args:
        config_text: YAML config text
        head_dropout: Dropout rate(s) - single float or list of floats

    Returns:
        Modified config text with updated dropout
    """
    # Format the dropout value
    if isinstance(head_dropout, (int, float)):
        # Single value
        dropout_str = str(float(head_dropout))
    else:
        # List of values: [0.1, 0.2]
        dropout_str = str([float(d) for d in head_dropout])

    # Replace the dropout line in head section
    # Match "dropout:" with proper indentation (inside head section)
    config_text = re.sub(
        r'^(\s+)dropout:.*$',
        f'\\1dropout: {dropout_str}',
        config_text,
        flags=re.MULTILINE
    )

    return config_text
