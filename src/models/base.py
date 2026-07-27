"""
Base model class for all models.
"""

import tensorflow as tf
from tensorflow import keras
from typing import Dict
from abc import ABC, abstractmethod


class BaseModel(keras.Model, ABC):
    """
    Abstract base class for all models.

    All models should inherit from this class and implement:
    - call(): Forward pass
    - compute_loss(): Loss computation with masking
    """

    def __init__(self, config, name: str = "base_model"):
        """
        Initialize base model.

        Args:
            config: Config object with model configuration
            name: Model name
        """
        super().__init__(name=name)
        self.config = config

    @abstractmethod
    def call(self, inputs, training=False):
        """
        Forward pass - must be implemented by subclass.

        Args:
            inputs: Model inputs
            training: Whether in training mode

        Returns:
            Dictionary with model outputs
        """
        pass

    @abstractmethod
    def compute_loss(self, predictions, targets, mask):
        """
        Compute masked loss - must be implemented by subclass.

        Args:
            predictions: Model predictions
            targets: Ground truth targets
            mask: Boolean mask for valid elements

        Returns:
            Scalar loss value
        """
        pass

    @abstractmethod
    def get_model_info(self) -> Dict:
        """
        Get model information for logging.

        Returns:
            Dictionary with model information
        """
        pass

    def _masked_reconstruction_loss(self, predictions, targets, mask):
        """Masked element-wise reconstruction loss.

        Averages ``self.loss_fn`` over valid (non-padded) elements only, so
        padded tracks contribute neither to the loss nor to gradients. Shared
        by all reconstruction backbones (MLP / Transformer autoencoders).

        Args:
            predictions: (batch, tracks, features)
            targets:     (batch, tracks, features)
            mask:        (batch, tracks) boolean

        Returns:
            Scalar loss value.
        """
        # Compute the loss in float32 for numerical stability — under mixed
        # precision the reconstruction is bfloat16, and a large masked reduction
        # accumulates error in low precision.
        predictions = tf.cast(predictions, tf.float32)
        targets = tf.cast(targets, tf.float32)
        loss_per_element = self.loss_fn(targets, predictions)
        mask_expanded = tf.expand_dims(tf.cast(mask, tf.float32), axis=-1)
        masked_loss = loss_per_element * mask_expanded
        num_valid = tf.reduce_sum(mask_expanded)
        return tf.reduce_sum(masked_loss) / (num_valid + 1e-8)

    def _get_loss_function(self, loss_name: str):
        """
        Get element-wise loss function for masking.

        We use custom element-wise losses (instead of Keras built-ins) because:
        - Keras losses reduce over the last dimension by default
        - We need element-wise [batch, tracks, features] for proper masking
        - This ensures masked (padded) tracks don't contribute to loss

        Available: 'mse', 'mae', 'huber'
        """
        loss_map = {
            'mse': lambda y_true, y_pred: tf.square(y_true - y_pred),
            'mae': lambda y_true, y_pred: tf.abs(y_true - y_pred),
            'huber': lambda y_true, y_pred: tf.where(
                tf.abs(y_true - y_pred) <= 1.0,
                0.5 * tf.square(y_true - y_pred),
                tf.abs(y_true - y_pred) - 0.5
            )
        }
        if loss_name not in loss_map:
            raise ValueError(f"Unknown loss: {loss_name}. Available: {list(loss_map.keys())}")
        return loss_map[loss_name]

    def _build_mlp_block(self, units: int, layer_idx: int, prefix: str = "mlp",
                         activation: str = 'relu', dropout: float = 0.0,
                         batch_norm: bool = True):
        """
        Build a standard MLP block: Dense -> BatchNorm -> Activation -> Dropout.

        This is a reusable building block for encoder/decoder architectures.

        Args:
            units: Number of units in dense layer
            layer_idx: Layer index for naming
            prefix: Prefix for layer names (e.g., 'encoder', 'decoder')
            activation: Activation function name
            dropout: Dropout rate (0 = no dropout)
            batch_norm: Whether to use batch normalization

        Returns:
            List of Keras layers
        """
        layers = []

        # Dense layer
        layers.append(keras.layers.Dense(units, name=f'{prefix}_dense_{layer_idx}'))

        # Batch normalization
        if batch_norm:
            layers.append(keras.layers.BatchNormalization(name=f'{prefix}_bn_{layer_idx}'))

        # Activation
        layers.append(keras.layers.Activation(activation, name=f'{prefix}_act_{layer_idx}'))

        # Dropout
        if dropout > 0:
            layers.append(keras.layers.Dropout(dropout, name=f'{prefix}_dropout_{layer_idx}'))

        return layers
