"""
Evaluation module for model assessment.
"""

from src.evaluation.evaluator import Evaluator
from src.evaluation.plots import (
    plot_feature_histograms,
    plot_track_comparison,
    plot_event_features,
    compute_event_features
)

__all__ = [
    'Evaluator',
    'plot_feature_histograms',
    'plot_track_comparison',
    'plot_event_features',
    'compute_event_features'
]
