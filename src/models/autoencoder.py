"""
Autoencoder model for track reconstruction using TensorFlow/Keras.
"""

import tensorflow as tf
from tensorflow import keras
from typing import Dict, List, Optional

from .base import BaseModel


class Autoencoder(BaseModel):
    """
    Autoencoder for track data reconstruction.

    Architecture:
    - Input: (batch, max_tracks * n_features) - flattened
    - Encoder: MLP layers with configurable architecture
    - Latent: bottleneck representation
    - Decoder: MLP layers (symmetric to encoder)
    - Output: (batch, max_tracks * n_features)

    The model handles masking internally during loss computation.
    """

    def __init__(self, config, input_dim: int, name: str = "autoencoder"):
        """
        Initialize autoencoder.

        Args:
            config: Config object with model configuration
            input_dim: Total input dimension (max_tracks * n_features)
            name: Model name
        """
        super().__init__(config, name=name)

        self.input_dim = input_dim
        self.max_tracks = config.max_tracks
        self.n_features = len(config.model_input_features)

        # Model hyperparameters
        self.encoder_layers_dims = config.encoder_layers
        self.latent_dim = config.latent_dim
        self.decoder_layers_dims = config.decoder_layers
        self.activation = config.activation
        self.use_batch_norm = config.batch_norm

        # Dropout rates - support both single value and per-layer list
        if isinstance(config.dropout, (list, tuple)):
            self.dropout_rates = config.dropout
        else:
            # Single dropout value - apply to all layers
            self.dropout_rates = [config.dropout] * len(config.encoder_layers)

        # Build encoder
        self.encoder = self._build_encoder()

        # Build decoder
        self.decoder = self._build_decoder()

        # Loss function
        self.loss_fn = self._get_loss_function(config.loss)

    def _build_encoder(self) -> keras.Sequential:
        """Build encoder network using reusable MLP blocks."""
        layers = []

        for i, units in enumerate(self.encoder_layers_dims):
            dropout = self.dropout_rates[i] if i < len(self.dropout_rates) else 0.0
            layers.extend(
                self._build_mlp_block(
                    units=units,
                    layer_idx=i,
                    prefix='encoder',
                    activation=self.activation,
                    dropout=dropout,
                    batch_norm=self.use_batch_norm
                )
            )

        # Latent layer (no activation/dropout)
        layers.append(keras.layers.Dense(self.latent_dim, name='latent'))

        return keras.Sequential(layers, name='encoder')

    def _build_decoder(self) -> keras.Sequential:
        """Build decoder network using reusable MLP blocks."""
        layers = []

        for i, units in enumerate(self.decoder_layers_dims):
            dropout = self.dropout_rates[i] if i < len(self.dropout_rates) else 0.0
            layers.extend(
                self._build_mlp_block(
                    units=units,
                    layer_idx=i,
                    prefix='decoder',
                    activation=self.activation,
                    dropout=dropout,
                    batch_norm=self.use_batch_norm
                )
            )

        # Output layer (no activation/dropout)
        layers.append(keras.layers.Dense(self.input_dim, name='output'))

        return keras.Sequential(layers, name='decoder')

    def call(self, inputs, training=False):
        """
        Forward pass.

        Args:
            inputs: Tuple of (x, mask)
                x: Input tensor, shape (batch, max_tracks, n_features)
                mask: Mask tensor, shape (batch, max_tracks)
            training: Whether in training mode

        Returns:
            Dictionary with:
                - reconstruction: Reconstructed output
                - latent: Latent representation
        """
        x, mask = inputs

        # Flatten input: (batch, max_tracks * n_features)
        batch_size = tf.shape(x)[0]
        x_flat = tf.reshape(x, [batch_size, -1])

        # Encode
        latent = self.encoder(x_flat, training=training)

        # Decode
        recon_flat = self.decoder(latent, training=training)

        # Reshape output: (batch, max_tracks, n_features)
        reconstruction = tf.reshape(recon_flat, [batch_size, self.max_tracks, self.n_features])

        return {'reconstruction': reconstruction, 'latent': latent}

    def compute_loss(self, x, y, mask):
        """
        Compute masked reconstruction loss.

        Args:
            x: Predicted output, shape (batch, max_tracks, n_features)
            y: Target output, shape (batch, max_tracks, n_features)
            mask: Mask tensor, shape (batch, max_tracks)

        Returns:
            Scalar loss value
        """
        return self._masked_reconstruction_loss(x, y, mask)

    def get_model_info(self) -> Dict:
        """Get model information for logging."""
        # Count parameters from encoder and decoder
        try:
            total_params = self.encoder.count_params() + self.decoder.count_params()
        except ValueError:
            # If not built yet, return 0
            total_params = 0

        return {
            'type': 'autoencoder',
            'input_dim': self.input_dim,
            'max_tracks': self.max_tracks,
            'n_features': self.n_features,
            'encoder_layers': self.encoder_layers_dims,
            'latent_dim': self.latent_dim,
            'decoder_layers': self.decoder_layers_dims,
            'activation': self.activation,
            'dropout': self.dropout_rates if len(set(self.dropout_rates)) > 1 else self.dropout_rates[0],
            'batch_norm': self.use_batch_norm,
            'loss': self.config.loss,
            'total_parameters': total_params
        }

    def get_config(self):
        """Get model config for serialization (suppresses TensorFlow warnings)."""
        return {
            'input_dim': self.input_dim,
            'encoder_layers': self.encoder_layers_dims,
            'latent_dim': self.latent_dim,
            'decoder_layers': self.decoder_layers_dims,
            'activation': self.activation,
            'dropout': self.dropout_rates,
            'batch_norm': self.use_batch_norm
        }


def build_model(config) -> Autoencoder:
    """
    Build model from configuration.

    Args:
        config: Config object with model and data configuration

    Returns:
        Initialized Keras model

    Example:
        >>> config = Config.from_yaml('configs/foundation/foundation_model.yaml')
        >>> model = build_model(config)
        >>> model.summary()
    """
    # Calculate input dimension
    max_tracks = config.max_tracks
    n_features = len(config.model_input_features)
    input_dim = max_tracks * n_features

    # Get model type
    model_type = config.model_type

    if model_type == 'autoencoder':
        model = Autoencoder(config, input_dim)
    elif model_type == 'transformer_autoencoder':
        # Imported lazily to avoid a circular import at module load time.
        from .transformer_autoencoder import TransformerAutoencoder
        model = TransformerAutoencoder(config)
    else:
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Supported: ['autoencoder', 'transformer_autoencoder']"
        )

    return model
