"""
GW Challenge: Gravitational Wave Anomaly Detection

Transfer learning from ATLAS particle physics foundation model to GW anomaly detection.

Core modules:
- gw_transform: Vectorized GW to track transformation
- utils: Shared utilities (SimpleConfig, apply_preprocessing)
"""

__version__ = '0.1.0'

from .gw_transform import (
    transform_gw_batch,
    process_gw_dataset,
    get_feature_statistics,
    print_feature_statistics,
)
from .utils import SimpleConfig, apply_preprocessing

__all__ = [
    'transform_gw_batch',
    'process_gw_dataset',
    'apply_preprocessing',
    'get_feature_statistics',
    'print_feature_statistics',
    'SimpleConfig',
]
