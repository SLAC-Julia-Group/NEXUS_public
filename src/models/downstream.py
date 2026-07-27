"""
Downstream task models that build on pretrained foundation model encoders.

This module provides:
- DownstreamModel: Abstract base class for all downstream tasks
- ClassificationModel: Multi-class event classification
- RegressionModel: Event-level regression (unbinned or binned)
- MultiTaskModel: Combined regression + classification (shared encoder)
- Utilities for encoder extraction, weight handling, and head construction
"""

import tensorflow as tf
from tensorflow import keras
from typing import Dict, List, Optional, Union
from abc import abstractmethod

from .base import BaseModel
from .autoencoder import Autoencoder


def encoder_latent_dim(encoder) -> int:
    """Latent dimension of an extracted encoder.

    Works for both backbones: Transformer encoders expose ``latent_dim``
    directly; MLP (`keras.Sequential`) encoders end in a Dense latent layer.
    """
    latent_dim = getattr(encoder, 'latent_dim', None)
    return latent_dim if latent_dim is not None else encoder.layers[-1].units


def encode_latent(encoder, x, mask, training):
    """Encode an event into a latent vector, dispatching on backbone type.

    Sequence encoders (Transformer) consume ``(x, mask)`` and handle padding
    via attention masking; MLP encoders consume the flattened track tensor.
    """
    if getattr(encoder, 'expects_sequence', False):
        return encoder((x, mask), training=training)
    batch_size = tf.shape(x)[0]
    return encoder(tf.reshape(x, [batch_size, -1]), training=training)


def extract_encoder_from_autoencoder(
    autoencoder_path: str,
    config,
    reinitialize_weights: bool = False
) -> keras.Sequential:
    """
    Extract encoder from a trained autoencoder model.

    Args:
        autoencoder_path: Path to saved autoencoder weights (.keras file)
        config: Config object with model architecture specification
        reinitialize_weights: If True, reinitialize all encoder weights

    Returns:
        Standalone encoder as keras.Sequential

    Example:
        >>> encoder = extract_encoder_from_autoencoder(
        ...     "runs/foundation_model/training/best_model.keras",
        ...     config,
        ...     reinitialize_weights=False
        ... )
    """
    # Calculate input dimension
    max_tracks = config.max_tracks
    n_features = len(config.model_input_features)
    input_dim = max_tracks * n_features

    # Build the matching autoencoder architecture (MLP or Transformer)
    model_type = getattr(config, 'model_type', 'autoencoder')
    if model_type == 'transformer_autoencoder':
        from .transformer_autoencoder import TransformerAutoencoder
        autoencoder = TransformerAutoencoder(config)
    else:
        autoencoder = Autoencoder(config, input_dim)

    # Initialize model with a dummy forward pass
    dummy_x = tf.zeros((1, max_tracks, n_features))
    dummy_mask = tf.ones((1, max_tracks), dtype=tf.bool)
    _ = autoencoder((dummy_x, dummy_mask), training=False)

    # Load trained weights
    autoencoder.load_weights(autoencoder_path)
    print(f"✓ Loaded pretrained autoencoder from: {autoencoder_path}")

    # Extract encoder
    encoder = autoencoder.encoder

    # Optionally reinitialize weights
    if reinitialize_weights:
        print("⚠️  REINITIALIZING all encoder weights (architecture only, no pretrained weights)")

        # Store statistics before reinit for verification
        first_layer_weight_before = None
        first_layer_stats_before = None
        for layer in encoder.layers:
            if hasattr(layer, 'kernel'):
                weights = layer.kernel.numpy().flatten()
                first_layer_weight_before = weights[:5].copy()
                first_layer_stats_before = {
                    'mean': float(weights.mean()),
                    'std': float(weights.std()),
                    'min': float(weights.min()),
                    'max': float(weights.max())
                }
                break

        # Reinitialize all weights (recurse into nested submodules, e.g.
        # Dense layers inside Transformer blocks, not just top-level layers)
        for layer in encoder.submodules:
            if hasattr(layer, 'kernel_initializer') and hasattr(layer, 'kernel'):
                # Reinitialize kernel
                layer.kernel.assign(
                    layer.kernel_initializer(tf.shape(layer.kernel))
                )
            if hasattr(layer, 'bias_initializer') and hasattr(layer, 'bias'):
                # Reinitialize bias
                layer.bias.assign(
                    layer.bias_initializer(tf.shape(layer.bias))
                )

        # Verify reinit by checking first layer weights changed
        if first_layer_weight_before is not None and first_layer_stats_before is not None:
            for layer in encoder.layers:
                if hasattr(layer, 'kernel'):
                    weights_after = layer.kernel.numpy().flatten()
                    first_layer_weight_after = weights_after[:5]
                    first_layer_stats_after = {
                        'mean': float(weights_after.mean()),
                        'std': float(weights_after.std()),
                        'min': float(weights_after.min()),
                        'max': float(weights_after.max())
                    }

                    weights_changed = not tf.reduce_all(tf.equal(first_layer_weight_before, first_layer_weight_after))
                    if weights_changed:
                        print(f"  ✓ Verification: Encoder weights successfully reinitialized")
                        print(f"    Sample weights before: {first_layer_weight_before}")
                        print(f"    Sample weights after:  {first_layer_weight_after}")
                        print(f"    Statistics before: mean={first_layer_stats_before['mean']:.6f}, std={first_layer_stats_before['std']:.6f}")
                        print(f"    Statistics after:  mean={first_layer_stats_after['mean']:.6f}, std={first_layer_stats_after['std']:.6f}")
                    else:
                        print(f"  ⚠️  Warning: Weights may not have changed")
                    break
    else:
        # Using pretrained weights - print a sample and statistics for verification
        print("✓ Using PRETRAINED encoder weights (transfer learning)")
        for layer in encoder.layers:
            if hasattr(layer, 'kernel'):
                weights = layer.kernel.numpy().flatten()
                sample_weights = weights[:5]
                stats = {
                    'mean': float(weights.mean()),
                    'std': float(weights.std()),
                    'min': float(weights.min()),
                    'max': float(weights.max())
                }
                print(f"  Sample weights from first layer: {sample_weights}")
                print(f"  Weight statistics: mean={stats['mean']:.6f}, std={stats['std']:.6f}, range=[{stats['min']:.6f}, {stats['max']:.6f}]")
                break

    return encoder


def build_classification_head(
    input_dim: int,
    num_classes: int,
    hidden_layers: Optional[List[int]] = None,
    activation: str = 'relu',
    dropout: Union[float, List[float]] = 0.0,
    batch_norm: bool = False,
    name: str = "classification_head"
) -> keras.Sequential:
    """
    Build a configurable classification head.

    Default configuration is a linear probe (single Dense layer, no activation).

    Args:
        input_dim: Input dimension (latent dimension from encoder)
        num_classes: Number of output classes
        hidden_layers: List of hidden layer dimensions (None = linear probe)
        activation: Activation function for hidden layers
        dropout: Dropout rate(s) for hidden layers. Can be:
            - float: Same dropout rate for all hidden layers
            - List[float]: Per-layer dropout rates (must match len(hidden_layers))
        batch_norm: Whether to use batch normalization
        name: Name for the Sequential model

    Returns:
        keras.Sequential classification head

    Example:
        Linear probe:
        >>> head = build_classification_head(64, 10)

        MLP head with uniform dropout:
        >>> head = build_classification_head(
        ...     64, 10,
        ...     hidden_layers=[128, 64],
        ...     activation='relu',
        ...     dropout=0.3,
        ...     batch_norm=True
        ... )

        MLP head with per-layer dropout:
        >>> head = build_classification_head(
        ...     64, 10,
        ...     hidden_layers=[128, 64],
        ...     activation='relu',
        ...     dropout=[0.1, 0.2],  # Different dropout for each layer
        ...     batch_norm=True
        ... )
    """
    layers = []

    if hidden_layers is None or len(hidden_layers) == 0:
        # Linear probe: single layer, no activation
        layers.append(keras.layers.Dense(num_classes, name='output'))
    else:
        # Handle dropout: convert to list if single value
        if isinstance(dropout, (int, float)):
            dropout_rates = [float(dropout)] * len(hidden_layers)
        else:
            dropout_rates = list(dropout)
            if len(dropout_rates) != len(hidden_layers):
                raise ValueError(
                    f"dropout list length ({len(dropout_rates)}) must match "
                    f"hidden_layers length ({len(hidden_layers)})"
                )

        # MLP head with hidden layers
        for i, units in enumerate(hidden_layers):
            layers.append(keras.layers.Dense(units, name=f'hidden_{i}'))

            if batch_norm:
                layers.append(keras.layers.BatchNormalization(name=f'bn_{i}'))

            layers.append(keras.layers.Activation(activation, name=f'act_{i}'))

            if dropout_rates[i] > 0:
                layers.append(keras.layers.Dropout(dropout_rates[i], name=f'dropout_{i}'))

        # Output layer
        layers.append(keras.layers.Dense(num_classes, name='output'))

    return keras.Sequential(layers, name=name)


def build_regression_head(
    input_dim: int,
    output_dim: int = 1,
    hidden_layers: Optional[List[int]] = None,
    activation: str = 'relu',
    dropout: Union[float, List[float]] = 0.0,
    batch_norm: bool = False,
    output_activation: Optional[str] = None,
    name: str = "regression_head"
) -> keras.Sequential:
    """
    Build a configurable regression head.

    Args:
        input_dim: Input dimension (latent dimension from encoder)
        output_dim: Output units — 1 for unbinned, n_bins for binned
        hidden_layers: List of hidden layer sizes (None = linear probe)
        activation: Activation for hidden layers
        dropout: Dropout rate(s) for hidden layers
        batch_norm: Whether to use batch normalization
        output_activation: Optional activation applied to the output layer
            (e.g. 'relu' to enforce non-negative outputs, 'softplus' for
            smooth non-negative, 'sigmoid' for [0,1] range). None = linear.
        name: Name for the Sequential model

    Returns:
        keras.Sequential regression head
    """
    # Reuse classification head builder (identical architecture, different semantics)
    head = build_classification_head(
        input_dim=input_dim,
        num_classes=output_dim,
        hidden_layers=hidden_layers,
        activation=activation,
        dropout=dropout,
        batch_norm=batch_norm,
        name=name
    )
    if output_activation:
        head.add(keras.layers.Activation(output_activation, name='output_activation'))
    return head


class DownstreamModel(BaseModel):
    """
    Abstract base class for downstream task models.

    All downstream models:
    1. Use a pretrained encoder (frozen or fine-tunable)
    2. Add a task-specific head
    3. Implement task-specific loss computation
    """

    def __init__(
        self,
        config,
        encoder: keras.Sequential,
        freeze_encoder: bool = True,
        name: str = "downstream_model"
    ):
        """
        Initialize downstream model.

        Args:
            config: Config object with model configuration
            encoder: Pretrained encoder (keras.Sequential)
            freeze_encoder: If True, freeze encoder weights during training
            name: Model name
        """
        super().__init__(config, name=name)

        self.encoder = encoder
        self.freeze_encoder = freeze_encoder

        # Freeze encoder if requested
        if self.freeze_encoder:
            self.encoder.trainable = False
            trainable_count = sum([tf.size(v).numpy() for v in self.encoder.trainable_variables])
            total_count = self.encoder.count_params()
            print(f"\n{'='*60}")
            print(f"ENCODER STATUS: FROZEN (Linear Probe Mode)")
            print(f"{'='*60}")
            print(f"  Total encoder parameters: {total_count:,}")
            print(f"  Trainable parameters: {trainable_count:,}")
            print(f"  ✓ Encoder weights will NOT be updated during training")
            print(f"{'='*60}\n")
        else:
            self.encoder.trainable = True
            trainable_count = sum([tf.size(v).numpy() for v in self.encoder.trainable_variables])
            total_count = self.encoder.count_params()
            print(f"\n{'='*60}")
            print(f"ENCODER STATUS: TRAINABLE (Fine-tuning Mode)")
            print(f"{'='*60}")
            print(f"  Total encoder parameters: {total_count:,}")
            print(f"  Trainable parameters: {trainable_count:,}")
            print(f"  ⚠️  Encoder weights WILL be updated during training")
            print(f"{'='*60}\n")

    def get_encoder_variables(self) -> List[tf.Variable]:
        """Get list of encoder trainable variables."""
        if self.freeze_encoder:
            return []
        return self.encoder.trainable_variables

    def get_head_variables(self) -> List[tf.Variable]:
        """Get list of head trainable variables (task-specific)."""
        # To be implemented by subclasses
        raise NotImplementedError

    def get_config(self):
        """
        Get config for model serialization.

        Returns minimal config to satisfy Keras serialization requirements.
        Note: Full model reconstruction requires original config file.
        """
        return {
            'name': self.name,
            'freeze_encoder': self.freeze_encoder
        }

    @abstractmethod
    def call(self, inputs, training=False):
        """Forward pass - must be implemented by subclass."""
        pass

    @abstractmethod
    def compute_loss(self, predictions, targets, mask):
        """Compute loss - must be implemented by subclass."""
        pass

    def compute_metrics(self, predictions, targets, mask=None):
        """
        Compute task-specific metrics (optional, override in subclass).

        Default implementation returns empty dict (no metrics).
        Classification models should override to return {'accuracy': ...}.
        Regression models might return {'mae': ..., 'r2': ...}, etc.

        Args:
            predictions: Model predictions
            targets: Ground truth targets
            mask: Optional mask

        Returns:
            Dictionary with metric name -> value
        """
        return {}  # No metrics by default


class ClassificationModel(DownstreamModel):
    """
    Multi-class event classification model.

    Architecture:
    - Pretrained encoder (frozen or fine-tunable)
    - Configurable classification head
    - Softmax output for class probabilities

    Handles event-level classification from track-level inputs.
    """

    def __init__(
        self,
        config,
        encoder: keras.Sequential,
        num_classes: int,
        freeze_encoder: bool = True,
        head_config: Optional[Dict] = None,
        name: str = "classification_model"
    ):
        """
        Initialize classification model.

        Args:
            config: Config object with model configuration
            encoder: Pretrained encoder
            num_classes: Number of output classes
            freeze_encoder: If True, freeze encoder weights
            head_config: Dict with head architecture:
                - hidden_layers: List[int] or None (None = linear probe)
                - activation: str (default: 'relu')
                - dropout: float (default: 0.0)
                - batch_norm: bool (default: False)
            name: Model name
        """
        super().__init__(config, encoder, freeze_encoder, name)

        self.num_classes = num_classes
        # Get max_tracks and n_features from config if available, otherwise None
        # These are only needed for some internal bookkeeping
        self.max_tracks = getattr(config, 'max_tracks', None)
        self.n_features = len(config.model_input_features) if hasattr(config, 'model_input_features') else None

        # Parse head configuration
        head_config = head_config or {}
        self.head_hidden_layers = head_config.get('hidden_layers', None)
        self.head_activation = head_config.get('activation', 'relu')
        # Support both single float and list of floats for dropout
        self.head_dropout = head_config.get('dropout', 0.0)
        self.head_batch_norm = head_config.get('batch_norm', False)

        # Latent dimension from encoder (MLP Dense latent or Transformer pool)
        self.latent_dim = encoder_latent_dim(self.encoder)

        # Build classification head
        self.classification_head = build_classification_head(
            input_dim=self.latent_dim,
            num_classes=num_classes,
            hidden_layers=self.head_hidden_layers,
            activation=self.head_activation,
            dropout=self.head_dropout,
            batch_norm=self.head_batch_norm,
            name="classification_head"
        )

        # Build the classification head to enable parameter counting
        # Input shape: (batch_size, latent_dim)
        self.classification_head.build((None, self.latent_dim))

        # Loss function (categorical crossentropy is standard for classification)
        # Support optional loss configuration from config
        loss_type = getattr(config, 'loss', 'categorical_crossentropy')
        if loss_type == 'categorical_crossentropy':
            self.loss_fn = keras.losses.CategoricalCrossentropy(
                from_logits=True,
                reduction=tf.keras.losses.Reduction.NONE  # Return per-sample loss
            )
        elif loss_type == 'focal_loss':
            # Focal loss for handling class imbalance (future extension)
            # For now, use categorical crossentropy
            print("Warning: focal_loss not yet implemented, using categorical_crossentropy")
            self.loss_fn = keras.losses.CategoricalCrossentropy(
                from_logits=True,
                reduction=tf.keras.losses.Reduction.NONE
            )
        else:
            raise ValueError(f"Unknown loss type: {loss_type}. Use 'categorical_crossentropy'")

        print(f"\nClassification head: {self.classification_head.count_params():,} parameters")
        print(f"Total trainable: {sum([tf.size(v).numpy() for v in self.trainable_variables]):,} parameters")

    def get_head_variables(self) -> List[tf.Variable]:
        """Get list of classification head trainable variables."""
        return self.classification_head.trainable_variables

    def call(self, inputs, training=False):
        """
        Forward pass.

        Args:
            inputs: Tuple of (x, mask)
                x: Input tensor, shape (batch, max_tracks, n_features)
                mask: Mask tensor, shape (batch, max_tracks) - unused for classification
            training: Whether in training mode

        Returns:
            Dictionary with:
                - logits: Raw logits, shape (batch, num_classes)
                - probabilities: Softmax probabilities, shape (batch, num_classes)
                - latent: Encoder latent representation, shape (batch, latent_dim)
        """
        x, mask = inputs

        # Encode (frozen or fine-tunable); backbone-aware (flat MLP vs sequence)
        latent = encode_latent(
            self.encoder, x, mask, training=training and not self.freeze_encoder)

        # Classification head
        logits = self.classification_head(latent, training=training)

        # Softmax probabilities
        probabilities = tf.nn.softmax(logits, axis=-1)

        return {
            'logits': logits,
            'probabilities': probabilities,
            'latent': latent
        }

    def compute_loss(self, predictions, targets, mask=None):
        """
        Compute categorical crossentropy loss.

        Args:
            predictions: Model predictions (dict with 'logits' key)
            targets: One-hot encoded labels, shape (batch, num_classes)
            mask: Not used for event-level classification

        Returns:
            Scalar loss value
        """
        logits = predictions['logits']

        # Compute per-sample loss
        loss_per_sample = self.loss_fn(targets, logits)

        # Return mean loss
        return tf.reduce_mean(loss_per_sample)

    def compute_metrics(self, predictions, targets, mask=None):
        """
        Compute task-specific metrics (accuracy for classification).

        Args:
            predictions: Model predictions (dict with 'probabilities' key)
            targets: One-hot encoded labels, shape (batch, num_classes)
            mask: Not used for event-level classification

        Returns:
            Dictionary with metric values
        """
        probabilities = predictions['probabilities']
        pred_classes = tf.argmax(probabilities, axis=-1)
        true_classes = tf.argmax(targets, axis=-1)
        accuracy = tf.reduce_mean(tf.cast(tf.equal(pred_classes, true_classes), tf.float32))

        return {'accuracy': accuracy}

    def get_config(self):
        """
        Get config for model serialization.

        Returns classification-specific config to satisfy Keras serialization requirements.
        Note: Full model reconstruction requires original config file.
        """
        base_config = super().get_config()
        base_config.update({
            'num_classes': self.num_classes,
            'latent_dim': self.latent_dim,
            'head_hidden_layers': self.head_hidden_layers,
            'head_activation': self.head_activation,
            'head_dropout': self.head_dropout,
            'head_batch_norm': self.head_batch_norm
        })
        return base_config

    def get_model_info(self) -> Dict:
        """Get model information for logging."""
        total_params = sum([tf.size(v).numpy() for v in self.variables])
        trainable_params = sum([tf.size(v).numpy() for v in self.trainable_variables])

        return {
            'type': 'classification',
            'num_classes': self.num_classes,
            'latent_dim': self.latent_dim,
            'encoder_frozen': self.freeze_encoder,
            'encoder_params': self.encoder.count_params(),
            'head_architecture': {
                'hidden_layers': self.head_hidden_layers,
                'activation': self.head_activation,
                'dropout': self.head_dropout,
                'batch_norm': self.head_batch_norm
            },
            'head_params': self.classification_head.count_params(),
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'frozen_parameters': total_params - trainable_params
        }


class RegressionModel(DownstreamModel):
    """
    Event-level regression model with two modes:
    - 'unbinned': predict a continuous scalar (MSE / MAE / Huber loss)
    - 'binned':   predict a probability distribution over user-defined bins
                  (softmax output, cross-entropy loss)

    Config fields used (after flattening):
        regression_mode  : 'unbinned' (default) or 'binned'
        target_key       : key stored in NPZ as  targets_{target_key}
        loss             : 'mse' | 'mae' | 'huber'  (unbinned only; binned always CE)
        bin_edges        : list of N+1 edge values → N bins  (binned only)
        freeze_encoder   : bool
        head_hidden_layers, head_activation, head_dropout, head_batch_norm
    """

    def __init__(
        self,
        config,
        encoder: keras.Sequential,
        freeze_encoder: bool = True,
        head_config: Optional[Dict] = None,
        name: str = "regression_model"
    ):
        super().__init__(config, encoder, freeze_encoder, name)

        self.regression_mode = getattr(config, 'regression_mode', 'unbinned')
        self.target_key = getattr(config, 'target_key', None)
        self.latent_dim = encoder_latent_dim(self.encoder)

        # Head configuration
        head_config = head_config or {}
        self.head_hidden_layers = head_config.get('hidden_layers', None)
        self.head_activation = head_config.get('activation', 'relu')
        self.head_dropout = head_config.get('dropout', 0.0)
        self.head_batch_norm = head_config.get('batch_norm', False)
        self.head_output_activation = head_config.get('output_activation', None)

        if self.regression_mode == 'binned':
            bin_edges = getattr(config, 'bin_edges', None)
            if bin_edges is None:
                raise ValueError("'bin_edges' required in config for regression_mode='binned'")
            self.bin_edges = tf.constant(bin_edges, dtype=tf.float32)
            self.n_bins = len(bin_edges) - 1
            # Python list of interior edges for tf.raw_ops.Bucketize
            self._bin_boundaries = list(bin_edges[1:-1])
            # Bin centers for expected-value decoding
            edges = tf.cast(self.bin_edges, tf.float32)
            self.bin_centers = (edges[:-1] + edges[1:]) / 2.0
            output_dim = self.n_bins

            loss_type = getattr(config, 'loss', 'ce')
            if loss_type == 'focal':
                gamma = float(getattr(config, 'focal_gamma', 2.0))
                self.loss_fn = self._make_focal_loss(gamma)
                print(f"  Binned loss: focal cross-entropy (γ={gamma})")
            else:
                self.loss_fn = keras.losses.CategoricalCrossentropy(
                    from_logits=True, reduction=tf.keras.losses.Reduction.NONE)
                print(f"  Binned loss: categorical cross-entropy")
        else:
            # unbinned
            output_dim = 1
            loss_type = getattr(config, 'loss', 'mse')
            if loss_type == 'mse':
                self.loss_fn = lambda pred, tgt: tf.square(pred - tgt)
            elif loss_type == 'mae':
                self.loss_fn = lambda pred, tgt: tf.abs(pred - tgt)
            elif loss_type == 'huber':
                huber = keras.losses.Huber(reduction=tf.keras.losses.Reduction.NONE)
                self.loss_fn = lambda pred, tgt: huber(tgt, pred)
            else:
                hint = " (focal loss is only valid for regression_mode='binned')" \
                    if loss_type == 'focal' else ""
                raise ValueError(
                    f"Unsupported unbinned regression loss '{loss_type}'. "
                    f"Use mse/mae/huber.{hint}"
                )

        self.regression_head = build_regression_head(
            input_dim=self.latent_dim,
            output_dim=output_dim,
            hidden_layers=self.head_hidden_layers,
            activation=self.head_activation,
            dropout=self.head_dropout,
            batch_norm=self.head_batch_norm,
            output_activation=self.head_output_activation,
            name="regression_head"
        )
        self.regression_head.build((None, self.latent_dim))

        print(f"\nRegression head ({self.regression_mode}): "
              f"{self.regression_head.count_params():,} parameters")
        print(f"Total trainable: "
              f"{sum([tf.size(v).numpy() for v in self.trainable_variables]):,} parameters")

    @staticmethod
    def _make_focal_loss(gamma: float):
        """Return focal-loss callable: (one_hot, logits) → per-sample loss (batch,).

        FL = −(1 − p_t)^γ · CE,  where p_t = softmax probability of the true class.
        γ=0 recovers standard CE; γ=2 (default) strongly downweights easy examples.
        """
        def focal(one_hot, logits):
            log_p = tf.nn.log_softmax(logits, axis=-1)
            p_t   = tf.reduce_sum(tf.exp(log_p) * one_hot, axis=-1)  # prob of true class
            ce    = -tf.reduce_sum(one_hot * log_p, axis=-1)          # per-sample CE
            return ((1.0 - p_t) ** gamma) * ce
        return focal

    def get_head_variables(self) -> List[tf.Variable]:
        return self.regression_head.trainable_variables

    def call(self, inputs, training=False):
        """
        Forward pass.

        Returns dict with:
            unbinned: {'prediction': (batch, 1), 'latent': (batch, latent_dim)}
            binned:   {'logits': (batch, n_bins), 'probabilities': (batch, n_bins),
                       'expected_value': (batch,), 'latent': (batch, latent_dim)}
        """
        x, mask = inputs

        latent = encode_latent(
            self.encoder, x, mask, training=training and not self.freeze_encoder)
        raw_out = self.regression_head(latent, training=training)

        if self.regression_mode == 'binned':
            probabilities = tf.nn.softmax(raw_out, axis=-1)
            expected_value = tf.reduce_sum(probabilities * self.bin_centers, axis=-1)
            return {
                'logits': raw_out,
                'probabilities': probabilities,
                'expected_value': expected_value,
                'latent': latent
            }
        else:
            return {
                'prediction': raw_out,      # (batch, 1)
                'latent': latent
            }

    def compute_loss(self, predictions, targets, mask=None):
        """
        Compute regression loss.

        targets: (batch,) continuous values for unbinned;
                 (batch,) continuous values to be digitized for binned.
        """
        if self.regression_mode == 'binned':
            # Digitize continuous targets into bin indices, then one-hot
            # bin_edges: [e0, e1, ..., eN] → bins: [0, 1, ..., N-1]
            # tf.raw_ops.Bucketize returns bin index in [0, n_bins]
            # (0 = below first edge, n_bins = above last edge)
            # We clip to [0, n_bins-1] to keep events at boundaries in valid bins
            bin_idx = tf.raw_ops.Bucketize(
                input=targets,
                boundaries=self._bin_boundaries
            )
            bin_idx = tf.clip_by_value(bin_idx, 0, self.n_bins - 1)
            one_hot = tf.one_hot(bin_idx, depth=self.n_bins)
            per_sample = self.loss_fn(one_hot, predictions['logits'])
        else:
            pred = tf.squeeze(predictions['prediction'], axis=-1)  # (batch,)
            per_sample = self.loss_fn(pred, targets)

        return tf.reduce_mean(per_sample)

    def compute_metrics(self, predictions, targets, mask=None):
        """MAE for unbinned; bin accuracy + MAE-of-expected-value for binned."""
        if self.regression_mode == 'binned':
            bin_idx_true = tf.raw_ops.Bucketize(
                input=targets,
                boundaries=self._bin_boundaries
            )
            bin_idx_true = tf.clip_by_value(bin_idx_true, 0, self.n_bins - 1)
            bin_idx_pred = tf.argmax(predictions['probabilities'], axis=-1, output_type=tf.int32)
            accuracy = tf.reduce_mean(tf.cast(tf.equal(bin_idx_pred, bin_idx_true), tf.float32))
            mae = tf.reduce_mean(tf.abs(predictions['expected_value'] - targets))
            return {'bin_accuracy': accuracy, 'mae': mae}
        else:
            pred = tf.squeeze(predictions['prediction'], axis=-1)
            mae = tf.reduce_mean(tf.abs(pred - targets))
            return {'mae': mae}

    def get_config(self):
        base_config = super().get_config()
        base_config.update({
            'regression_mode': self.regression_mode,
            'target_key': self.target_key,
            'latent_dim': self.latent_dim,
            'head_hidden_layers': self.head_hidden_layers,
            'head_activation': self.head_activation,
            'head_dropout': self.head_dropout,
            'head_batch_norm': self.head_batch_norm
        })
        return base_config

    def get_model_info(self) -> Dict:
        total_params = sum([tf.size(v).numpy() for v in self.variables])
        trainable_params = sum([tf.size(v).numpy() for v in self.trainable_variables])
        return {
            'type': 'regression',
            'regression_mode': self.regression_mode,
            'target_key': self.target_key,
            'latent_dim': self.latent_dim,
            'encoder_frozen': self.freeze_encoder,
            'encoder_params': self.encoder.count_params(),
            'head_architecture': {
                'hidden_layers': self.head_hidden_layers,
                'activation': self.head_activation,
                'dropout': self.head_dropout,
                'batch_norm': self.head_batch_norm
            },
            'head_params': self.regression_head.count_params(),
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'frozen_parameters': total_params - trainable_params
        }


class MultiTaskModel(DownstreamModel):
    """
    Multi-task model with shared encoder: regression + classification heads.

    Outputs both continuous regression predictions and class probabilities.
    Loss is a weighted sum: total = w_reg * regression_loss + w_clf * classification_loss.

    Config fields used (after flattening):
        regression_target_keys : list of target key names
        classification_label_key : label key name
        num_classes : int
        loss_weights : dict with 'regression' and 'classification' floats
        regression_loss : 'mse' | 'mae' | 'huber'
        freeze_encoder : bool
        head_hidden_layers, head_activation, head_dropout, head_batch_norm
    """

    def __init__(
        self,
        config,
        encoder: keras.Sequential,
        num_regression_targets: int,
        num_classes: int,
        freeze_encoder: bool = True,
        head_config: Optional[Dict] = None,
        name: str = "multitask_model",
    ):
        super().__init__(config, encoder, freeze_encoder, name)

        self.num_regression_targets = num_regression_targets
        self.num_classes = num_classes
        self.latent_dim = encoder_latent_dim(self.encoder)

        # Loss weights (configurable)
        loss_weights = getattr(config, 'loss_weights', None) or {}
        self.w_reg = float(loss_weights.get('regression', 1.0))
        self.w_clf = float(loss_weights.get('classification', 1.0))

        # Regression loss function
        head_config = head_config or {}
        reg_loss_type = getattr(config, 'regression_loss', 'mse')
        if reg_loss_type == 'mse':
            self.reg_loss_fn = lambda pred, tgt: tf.reduce_mean(tf.square(pred - tgt), axis=-1)
        elif reg_loss_type == 'mae':
            self.reg_loss_fn = lambda pred, tgt: tf.reduce_mean(tf.abs(pred - tgt), axis=-1)
        elif reg_loss_type == 'huber':
            huber = keras.losses.Huber(reduction=tf.keras.losses.Reduction.NONE)
            self.reg_loss_fn = lambda pred, tgt: huber(tgt, pred)
        else:
            raise ValueError(f"Unsupported regression loss: {reg_loss_type}")

        # Classification loss
        self.clf_loss_fn = keras.losses.CategoricalCrossentropy(
            from_logits=True, reduction=tf.keras.losses.Reduction.NONE)

        # Build regression head
        self.regression_head = build_regression_head(
            input_dim=self.latent_dim,
            output_dim=num_regression_targets,
            hidden_layers=head_config.get('hidden_layers', None),
            activation=head_config.get('activation', 'relu'),
            dropout=head_config.get('dropout', 0.0),
            batch_norm=head_config.get('batch_norm', False),
            name="regression_head",
        )
        self.regression_head.build((None, self.latent_dim))

        # Build classification head (optionally separate config)
        clf_head_config = getattr(config, 'classification_head', None) or {}
        self.classification_head = build_classification_head(
            input_dim=self.latent_dim,
            num_classes=num_classes,
            hidden_layers=clf_head_config.get('hidden_layers',
                                              head_config.get('hidden_layers', None)),
            activation=clf_head_config.get('activation',
                                           head_config.get('activation', 'relu')),
            dropout=clf_head_config.get('dropout', head_config.get('dropout', 0.0)),
            batch_norm=clf_head_config.get('batch_norm', head_config.get('batch_norm', False)),
            name="classification_head",
        )
        self.classification_head.build((None, self.latent_dim))

        reg_params = self.regression_head.count_params()
        clf_params = self.classification_head.count_params()
        trainable = sum(tf.size(v).numpy() for v in self.trainable_variables)
        print(f"\nMultiTask heads: regression={reg_params:,}, classification={clf_params:,}")
        print(f"Loss weights: regression={self.w_reg}, classification={self.w_clf}")
        print(f"Total trainable: {trainable:,} parameters")

    def get_head_variables(self) -> List[tf.Variable]:
        return (self.regression_head.trainable_variables +
                self.classification_head.trainable_variables)

    def call(self, inputs, training=False):
        x, mask = inputs

        latent = encode_latent(
            self.encoder, x, mask, training=training and not self.freeze_encoder)
        reg_out = self.regression_head(latent, training=training)
        clf_logits = self.classification_head(latent, training=training)

        return {
            'regression': reg_out,                          # (batch, n_reg_targets)
            'logits': clf_logits,                           # (batch, num_classes)
            'probabilities': tf.nn.softmax(clf_logits, axis=-1),
            'latent': latent,
        }

    def compute_loss(self, predictions, targets, mask=None):
        """
        targets: tuple of (regression_targets, classification_labels)
            - regression_targets: (batch, n_reg_targets)
            - classification_labels: (batch, num_classes) one-hot
        """
        reg_targets, clf_labels = targets
        reg_loss = tf.reduce_mean(self.reg_loss_fn(predictions['regression'], reg_targets))
        clf_loss = tf.reduce_mean(self.clf_loss_fn(clf_labels, predictions['logits']))
        return self.w_reg * reg_loss + self.w_clf * clf_loss

    def compute_metrics(self, predictions, targets, mask=None):
        reg_targets, clf_labels = targets
        mae = tf.reduce_mean(tf.abs(predictions['regression'] - reg_targets))
        pred_classes = tf.argmax(predictions['logits'], axis=-1)
        true_classes = tf.argmax(clf_labels, axis=-1)
        accuracy = tf.reduce_mean(tf.cast(tf.equal(pred_classes, true_classes), tf.float32))
        return {'mae': mae, 'accuracy': accuracy}

    def get_config(self):
        base = super().get_config()
        base.update({
            'num_regression_targets': self.num_regression_targets,
            'num_classes': self.num_classes,
            'w_reg': self.w_reg,
            'w_clf': self.w_clf,
        })
        return base

    def get_model_info(self) -> Dict:
        total = sum(tf.size(v).numpy() for v in self.variables)
        trainable = sum(tf.size(v).numpy() for v in self.trainable_variables)
        return {
            'type': 'multitask',
            'num_regression_targets': self.num_regression_targets,
            'num_classes': self.num_classes,
            'loss_weights': {'regression': self.w_reg, 'classification': self.w_clf},
            'encoder_frozen': self.freeze_encoder,
            'encoder_params': self.encoder.count_params(),
            'regression_head_params': self.regression_head.count_params(),
            'classification_head_params': self.classification_head.count_params(),
            'total_parameters': total,
            'trainable_parameters': trainable,
            'frozen_parameters': total - trainable,
        }
