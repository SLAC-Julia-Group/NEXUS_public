"""
Flooding Challenge - Coastal Flooding Prediction using Transfer Learning

Transform sea level time series to track-like format for foundation model compatibility.
"""

from .flooding_transform import (
    transform_flooding_batch,
    process_flooding_dataset,
)

from .utils import (
    SimpleConfig,
    apply_preprocessing,
    get_feature_statistics,
    print_feature_statistics,
)

__all__ = [
    'transform_flooding_batch',
    'process_flooding_dataset',
    'SimpleConfig',
    'apply_preprocessing',
    'get_feature_statistics',
    'print_feature_statistics',
]
