"""
Transformer-based autoencoder for track reconstruction (TensorFlow/Keras).

Same self-supervised objective as the MLP `Autoencoder` (reconstruct the masked
track features), but the backbone is a set-Transformer over track tokens:

    (B, T, F) --per-track embed--> (B, T, d_model)
              --N pre-LN self-attention blocks (key-padding masked)-->
              --masked-mean pool--> latent (B, latent_dim)
              --MLP decoder--> (B, T*F) --reshape--> (B, T, F)

The encoder pools track tokens into a single fixed-size event latent, so the
downstream transfer interface is identical to the MLP encoder.
"""

import tensorflow as tf
from tensorflow import keras
from typing import Dict

from .base import BaseModel


class TransformerEncoderBlock(keras.layers.Layer):
    """Pre-LN Transformer block: multi-head self-attention + feed-forward.

    Pre-LN (LayerNorm before each sublayer) is more stable to train than
    post-LN and usually removes the need for a learning-rate warmup babysitter.
    """

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int,
                 dropout: float = 0.1, attention_dropout: float = 0.0,
                 activation: str = 'gelu', **kwargs):
        super().__init__(**kwargs)
        self.norm1 = keras.layers.LayerNormalization(epsilon=1e-6, name='norm1')
        self.attn = keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads,
            dropout=attention_dropout, name='mhsa')
        self.drop1 = keras.layers.Dropout(dropout)
        self.norm2 = keras.layers.LayerNormalization(epsilon=1e-6, name='norm2')
        self.ffn = keras.Sequential([
            keras.layers.Dense(ffn_dim, activation=activation, name='ffn_in'),
            keras.layers.Dense(d_model, name='ffn_out'),
        ], name='ffn')
        self.drop2 = keras.layers.Dropout(dropout)

    def call(self, x, attention_mask=None, training=False):
        h = self.norm1(x)
        h = self.attn(h, h, attention_mask=attention_mask, training=training)
        x = x + self.drop1(h, training=training)

        h = self.norm2(x)
        h = self.ffn(h, training=training)
        x = x + self.drop2(h, training=training)
        return x


class TransformerEncoder(keras.Model):
    """Track-set encoder producing a single event latent.

    Exposes the downstream-transfer contract shared with the MLP encoder:
      - ``latent_dim``      : output dimension
      - ``expects_sequence``: True → call with ``(x, mask)`` instead of flat input
    """

    expects_sequence = True

    def __init__(self, max_tracks: int, d_model: int, num_layers: int,
                 num_heads: int, ffn_dim: int, latent_dim: int,
                 dropout: float = 0.1, attention_dropout: float = 0.0,
                 activation: str = 'gelu', positional_encoding: str = 'none',
                 name: str = 'encoder', **kwargs):
        super().__init__(name=name, **kwargs)
        self.latent_dim = latent_dim  # read by downstream encoder_latent_dim()

        self.embed = keras.layers.Dense(d_model, name='track_embed')
        self.blocks = [
            TransformerEncoderBlock(
                d_model, num_heads, ffn_dim, dropout, attention_dropout,
                activation, name=f'block_{i}')
            for i in range(num_layers)
        ]
        self.norm = keras.layers.LayerNormalization(epsilon=1e-6, name='final_norm')
        self.to_latent = keras.layers.Dense(latent_dim, name='latent')

        # Learned positional embedding (tracks are pT-sorted; default 'none'
        # treats them as a permutation-invariant set).
        if positional_encoding == 'learned':
            self.pos_embed = self.add_weight(
                name='pos_embed', shape=(1, max_tracks, d_model),
                initializer='random_normal', trainable=True)
        else:
            self.pos_embed = None

    def call(self, inputs, training=False):
        x, mask = inputs                                    # (B, T, F), (B, T)

        h = self.embed(x)                                   # (B, T, d_model)
        if self.pos_embed is not None:
            h = h + tf.cast(self.pos_embed, h.dtype)        # match compute dtype (bf16)

        # Key-padding mask: queries may attend only to real tracks.
        # (B, 1, T) broadcasts over the query axis.
        attn_mask = mask[:, tf.newaxis, :]
        for block in self.blocks:
            h = block(h, attention_mask=attn_mask, training=training)
        h = self.norm(h)

        # Masked mean pooling over real tracks only. Cast mask to the activation
        # dtype so this works under both float32 and mixed-precision (bf16).
        m = tf.cast(mask, h.dtype)[..., tf.newaxis]         # (B, T, 1)
        pooled = tf.reduce_sum(h * m, axis=1) / (tf.reduce_sum(m, axis=1) + 1e-8)
        return self.to_latent(pooled)                       # (B, latent_dim)


class TransformerAutoencoder(BaseModel):
    """Transformer encoder + MLP decoder, trained to reconstruct track features."""

    def __init__(self, config, name: str = "transformer_autoencoder"):
        super().__init__(config, name=name)

        self.max_tracks = config.max_tracks
        self.n_features = len(config.model_input_features)
        self.input_dim = self.max_tracks * self.n_features
        self.latent_dim = config.latent_dim
        self.activation = config.activation

        self.encoder = TransformerEncoder(
            max_tracks=self.max_tracks,
            d_model=config.d_model,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            ffn_dim=config.ffn_dim,
            latent_dim=self.latent_dim,
            dropout=config.dropout if isinstance(config.dropout, (int, float)) else 0.1,
            attention_dropout=getattr(config, 'attention_dropout', 0.0),
            activation=self.activation,
            positional_encoding=getattr(config, 'positional_encoding', 'none'),
        )
        self.decoder = self._build_decoder(config)
        self.loss_fn = self._get_loss_function(config.loss)

    def _build_decoder(self, config) -> keras.Sequential:
        """MLP decoder: latent → flat reconstruction (mirrors `Autoencoder`)."""
        dropout = config.dropout if isinstance(config.dropout, (int, float)) else 0.0
        batch_norm = getattr(config, 'batch_norm', False)

        layers = []
        for i, units in enumerate(config.decoder_layers or []):
            layers.extend(self._build_mlp_block(
                units=units, layer_idx=i, prefix='decoder',
                activation=self.activation, dropout=dropout, batch_norm=batch_norm))
        layers.append(keras.layers.Dense(self.input_dim, name='output'))
        return keras.Sequential(layers, name='decoder')

    def call(self, inputs, training=False):
        x, mask = inputs
        batch_size = tf.shape(x)[0]

        latent = self.encoder((x, mask), training=training)
        recon_flat = self.decoder(latent, training=training)
        reconstruction = tf.reshape(
            recon_flat, [batch_size, self.max_tracks, self.n_features])

        return {'reconstruction': reconstruction, 'latent': latent}

    def compute_loss(self, x, y, mask):
        """Masked element-wise reconstruction loss (shared with `Autoencoder`)."""
        return self._masked_reconstruction_loss(x, y, mask)

    def get_model_info(self) -> Dict:
        try:
            total_params = self.encoder.count_params() + self.decoder.count_params()
        except ValueError:
            total_params = 0

        return {
            'type': 'transformer_autoencoder',
            'input_dim': self.input_dim,
            'max_tracks': self.max_tracks,
            'n_features': self.n_features,
            'd_model': self.config.d_model,
            'num_layers': self.config.num_layers,
            'num_heads': self.config.num_heads,
            'ffn_dim': self.config.ffn_dim,
            'latent_dim': self.latent_dim,
            'pooling': 'masked_mean',
            'positional_encoding': getattr(self.config, 'positional_encoding', 'none'),
            'decoder_layers': self.config.decoder_layers,
            'activation': self.activation,
            'loss': self.config.loss,
            'total_parameters': total_params,
        }

    def get_config(self):
        return {
            'input_dim': self.input_dim,
            'd_model': self.config.d_model,
            'num_layers': self.config.num_layers,
            'num_heads': self.config.num_heads,
            'ffn_dim': self.config.ffn_dim,
            'latent_dim': self.latent_dim,
            'decoder_layers': self.config.decoder_layers,
            'activation': self.activation,
        }
