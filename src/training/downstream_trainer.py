"""
Trainer for downstream task models with multi-learning-rate support.

Extends the base Trainer to support:
- Separate learning rates for encoder vs task head
- Frozen encoder training (linear probe)
- Fine-tuning with different LR schedules
"""

import json
import shutil
import time
from pathlib import Path
from typing import Optional, Dict, List

import numpy as np
import tensorflow as tf
import yaml
from tensorflow import keras

from src.utils.config import Config
from src.training.callbacks import EarlyStoppingCallback, CheckpointCallback, LossPlotter
from src.models.downstream import DownstreamModel


class DownstreamTrainer:
    """
    Trainer for downstream task models.

    Features:
    - Multi-learning-rate support (separate LR for encoder and head)
    - Frozen encoder mode (linear probe)
    - Learning rate scheduling
    - Early stopping
    - Checkpointing
    - Task-specific loss computation
    """

    def __init__(
        self,
        model: DownstreamModel,
        config: Config,
        run_dir: Optional[Path] = None
    ):
        """
        Initialize downstream trainer.

        Args:
            model: DownstreamModel instance
            config: Configuration object
            run_dir: Optional run directory (auto-generated if None)
        """
        self.model = model
        self.config = config

        # Setup run directory structure
        if run_dir is None:
            base_dir = Path(getattr(config, 'checkpoint_dir', 'runs')) / config.name
            self.run_dir = base_dir / 'training'
        else:
            self.run_dir = run_dir

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.base_run_dir = self.run_dir.parent

        # Device setup
        self.device = self._setup_device()

        # Set random seeds for reproducibility
        self._set_random_seeds()

        # Training state
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rates': [],  # Will track head LR
            'encoder_lrs': [],  # Will track encoder LR if unfrozen
            'epochs': []
        }
        # Track model-specific metrics (e.g., accuracy for classification)
        self.metric_names = []  # Will be populated during first epoch

        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.current_epoch = 0
        self.early_stopped = False

        # Setup optimizers
        self.head_optimizer, self.encoder_optimizer = self._build_optimizers()

        # Setup LR schedulers
        self.head_lr_scheduler, self.encoder_lr_scheduler = self._build_lr_schedulers()

        # Setup callbacks
        self.callbacks = self._build_callbacks()

        # Copy config to run directory
        self._save_config()

        print(f"DownstreamTrainer initialized")
        print(f"Run directory: {self.run_dir}")
        print(f"Device: {self.device}")
        print(f"Training mode: {'Frozen encoder (linear probe)' if model.freeze_encoder else 'Fine-tuning'}")

    def _setup_device(self) -> str:
        """Setup computation device."""
        gpus = tf.config.list_physical_devices('GPU')
        if gpus and self.config.device == "cuda":
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as e:
                print(f"GPU setup note: {e}")
                print("GPU will still be used for training")
            device = f"GPU ({len(gpus)} device{'s' if len(gpus) > 1 else ''})"
        else:
            device = "CPU"
        return device

    def _set_random_seeds(self):
        """Set random seeds for reproducibility."""
        training_seed = getattr(self.config, 'random_seed', 42)

        # Set Python random seed
        import random
        random.seed(training_seed)

        # Set NumPy random seed
        np.random.seed(training_seed)

        # Set TensorFlow random seed
        tf.random.set_seed(training_seed)

        print(f"Training random seed set to: {training_seed}")

    def _build_optimizers(self):
        """
        Build optimizers for head and encoder.

        Returns:
            (head_optimizer, encoder_optimizer or None)
        """
        # Head optimizer (always needed)
        # Default to 1e-3 if not specified (typical for downstream classification)
        head_lr = getattr(self.config, 'head_learning_rate', 1e-3)
        head_weight_decay = getattr(self.config, 'head_weight_decay', 0.0)

        head_optimizer = keras.optimizers.Adam(
            learning_rate=head_lr,
            weight_decay=head_weight_decay
        )

        print(f"Head LR: {head_lr:.2e}, Weight Decay: {head_weight_decay:.2e}")

        # Encoder optimizer (only if not frozen)
        if not self.model.freeze_encoder:
            # Default to 10% of head LR if not specified
            encoder_lr = getattr(self.config, 'encoder_learning_rate', head_lr * 0.1)
            # Default encoder weight decay: 10% of head weight decay (or 0 if head is 0)
            encoder_weight_decay = getattr(self.config, 'encoder_weight_decay', head_weight_decay * 0.1 if head_weight_decay > 0 else 0.0)

            encoder_optimizer = keras.optimizers.Adam(
                learning_rate=encoder_lr,
                weight_decay=encoder_weight_decay
            )
            print(f"Encoder LR: {encoder_lr:.2e}, Weight Decay: {encoder_weight_decay:.2e}")
        else:
            encoder_optimizer = None
            print("Encoder frozen (no optimizer)")

        return head_optimizer, encoder_optimizer

    def _build_lr_schedulers(self):
        """
        Build learning rate schedulers for head and encoder.

        Returns:
            (head_scheduler, encoder_scheduler or None)
        """
        scheduler_type = getattr(self.config, 'lr_scheduler', 'constant')

        # Head scheduler
        if scheduler_type == "constant":
            head_scheduler = None
        elif scheduler_type == "reduce_on_plateau":
            # Ensure numeric types for all scheduler parameters
            factor = float(getattr(self.config, 'lr_reduction_factor', 0.5))
            patience = int(getattr(self.config, 'lr_patience', 10))
            min_lr = float(getattr(self.config, 'lr_min', 1e-7))

            head_scheduler = keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=factor,
                patience=patience,
                min_lr=min_lr,
                verbose=1
            )
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_type}")

        # Encoder scheduler (same type as head, only if not frozen)
        if not self.model.freeze_encoder:
            if scheduler_type == "constant":
                encoder_scheduler = None
            elif scheduler_type == "reduce_on_plateau":
                # Ensure numeric types for all scheduler parameters
                factor = float(getattr(self.config, 'lr_reduction_factor', 0.5))
                patience = int(getattr(self.config, 'lr_patience', 10))
                min_lr = float(getattr(self.config, 'lr_min', 1e-7))

                encoder_scheduler = keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=factor,
                    patience=patience,
                    min_lr=min_lr,
                    verbose=1
                )
            else:
                raise ValueError(f"Unknown scheduler: {scheduler_type}")
        else:
            encoder_scheduler = None

        return head_scheduler, encoder_scheduler

    def _build_callbacks(self) -> list:
        """Build training callbacks."""
        callbacks = []

        # Early stopping
        if getattr(self.config, 'early_stopping', True):
            callbacks.append(EarlyStoppingCallback(
                patience=getattr(self.config, 'patience', 50),
                verbose=True
            ))

        # Checkpointing
        callbacks.append(CheckpointCallback(
            run_dir=self.run_dir,
            save_every=getattr(self.config, 'save_every', 50),
            keep_last_n=getattr(self.config, 'keep_last_n', 3),
            verbose=True
        ))

        return callbacks

    def _save_config(self):
        """Save configuration to base run directory."""
        config_path = self.base_run_dir / "config.yaml"
        if hasattr(self.config, '_config_path') and self.config._config_path:
            shutil.copy(self.config._config_path, config_path)
        else:
            config_dict = {k: v for k, v in self.config.__dict__.items() if not k.startswith('_')}
            with open(config_path, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    def train(self, train_data: tf.data.Dataset, val_data: tf.data.Dataset):
        """
        Train downstream model.

        Args:
            train_data: Training dataset yielding (x, mask, labels)
            val_data: Validation dataset yielding (x, mask, labels)
        """
        print(f"\n{'='*80}")
        print("DOWNSTREAM TRAINING")
        print(f"{'='*80}\n")

        # Print model info
        print(self.model.get_model_info())
        print(f"\n{'='*80}")
        print("MODEL STRUCTURE")
        print(f"{'='*80}\n")
        self.model.summary()

        # Print encoder structure
        if hasattr(self.model, 'encoder'):
            print(f"\n{'='*80}")
            print("ENCODER")
            print(f"{'='*80}\n")
            self.model.encoder.summary()

        # Print head structure (works for any *_head attribute)
        for attr in ('classification_head', 'regression_head'):
            if hasattr(self.model, attr):
                head_label = attr.replace('_', ' ').upper()
                print(f"\n{'='*80}")
                print(head_label)
                print(f"{'='*80}\n")
                getattr(self.model, attr).summary()
                break

        epochs = getattr(self.config, 'epochs', 100)
        patience = getattr(self.config, 'patience', 50)
        print(f"\n{'='*80}")
        print(f"Training for {epochs} epochs (patience={patience})")
        print(f"{'='*80}\n")

        start_time = time.time()

        # Training loop
        for epoch in range(1, epochs + 1):
            self.current_epoch = epoch
            epoch_start = time.time()

            # Train one epoch
            train_loss, train_metrics = self._train_epoch(train_data)

            # Validate
            val_loss, val_metrics = self._validate_epoch(val_data)

            # Record history
            head_lr = float(self.head_optimizer.learning_rate.numpy())
            self.history['train_loss'].append(float(train_loss))
            self.history['val_loss'].append(float(val_loss))
            self.history['learning_rates'].append(head_lr)
            self.history['epochs'].append(epoch)

            # Record metrics dynamically
            for metric_name, metric_value in train_metrics.items():
                train_key = f'train_{metric_name}'
                val_key = f'val_{metric_name}'
                if train_key not in self.history:
                    self.history[train_key] = []
                    self.history[val_key] = []
                self.history[train_key].append(float(metric_value))
                self.history[val_key].append(float(val_metrics[metric_name]))

            if self.encoder_optimizer is not None:
                encoder_lr = float(self.encoder_optimizer.learning_rate.numpy())
                self.history['encoder_lrs'].append(encoder_lr)

            # Update best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self._save_best_model()

            # Epoch summary
            epoch_time = time.time() - epoch_start
            log_str = (f"Epoch {epoch}/{epochs} - "
                      f"{epoch_time:.1f}s - "
                      f"train_loss: {train_loss:.6f} - "
                      f"val_loss: {val_loss:.6f}")

            # Add metrics to log string
            for metric_name in train_metrics.keys():
                log_str += f" - train_{metric_name}: {train_metrics[metric_name]:.4f}"
                log_str += f" - val_{metric_name}: {val_metrics[metric_name]:.4f}"

            log_str += f" - head_lr: {head_lr:.2e}"

            if self.encoder_optimizer is not None:
                encoder_lr = float(self.encoder_optimizer.learning_rate.numpy())
                log_str += f" - encoder_lr: {encoder_lr:.2e}"

            log_str += f" {'[BEST]' if epoch == self.best_epoch else ''}"
            print(log_str)

            # Custom callbacks (early stopping, checkpointing)
            stop_training = False
            for callback in self.callbacks:
                if callback.on_epoch_end(epoch, val_loss, self.model):
                    stop_training = True
                    break

            # LR scheduler callbacks
            if self.head_lr_scheduler is not None:
                # Manually set model for scheduler (needed for ReduceLROnPlateau)
                self.head_lr_scheduler.set_model(type('DummyModel', (), {'optimizer': self.head_optimizer})())
                self.head_lr_scheduler.on_epoch_end(epoch, logs={'val_loss': val_loss})

            if self.encoder_lr_scheduler is not None:
                self.encoder_lr_scheduler.set_model(type('DummyModel', (), {'optimizer': self.encoder_optimizer})())
                self.encoder_lr_scheduler.on_epoch_end(epoch, logs={'val_loss': val_loss})

            if stop_training:
                print(f"\nEarly stopping triggered at epoch {epoch}")
                self.early_stopped = True
                break

        # Training summary
        total_time = time.time() - start_time
        print(f"\n{'='*80}")
        print("TRAINING COMPLETE")
        print(f"{'='*80}")
        print(f"Total time: {total_time/60:.1f} minutes")
        print(f"Best epoch: {self.best_epoch}")
        print(f"Best val loss: {self.best_val_loss:.6f}")

        # Print best metrics if available
        for key in self.history:
            if key.startswith('val_') and not key == 'val_loss':
                metric_name = key[4:]  # Remove 'val_' prefix
                best_val = self.history[key][self.best_epoch - 1]
                print(f"Best val {metric_name}: {best_val:.4f}")

        print(f"Final train loss: {self.history['train_loss'][-1]:.6f}")

        # Print final metrics
        for key in self.history:
            if key.startswith('train_') and not key == 'train_loss':
                metric_name = key[6:]  # Remove 'train_' prefix
                final_val = self.history[key][-1]
                print(f"Final train {metric_name}: {final_val:.4f}")

        # Save final artifacts
        self._save_training_log()
        self._save_loss_curves()
        self._save_model_info()

        print(f"\nResults saved to: {self.run_dir}")

    def _train_epoch(self, dataset: tf.data.Dataset):
        """
        Train one epoch.

        Returns:
            (avg_loss, avg_metrics_dict)
        """
        losses = []
        metrics_accum = {}  # Accumulate metrics from model
        log_every = getattr(self.config, 'log_every', 100)

        for batch_idx, batch in enumerate(dataset):
            # Unpack batch: (x, mask, labels)
            if len(batch) == 3:
                x, mask, labels = batch
            else:
                raise ValueError(f"Expected batch with 3 elements (x, mask, labels), got {len(batch)}")

            # Combine encoder and head variables
            if self.model.freeze_encoder:
                trainable_vars = self.model.get_head_variables()
            else:
                trainable_vars = self.model.get_encoder_variables() + self.model.get_head_variables()

            with tf.GradientTape() as tape:
                predictions = self.model((x, mask), training=True)
                loss = self.model.compute_loss(predictions, labels, mask=None)

            # Compute gradients
            gradients = tape.gradient(loss, trainable_vars)

            # Apply gradients with separate optimizers
            if self.model.freeze_encoder:
                # Only update head
                self.head_optimizer.apply_gradients(zip(gradients, self.model.get_head_variables()))
            else:
                # Update both encoder and head
                encoder_vars = self.model.get_encoder_variables()
                head_vars = self.model.get_head_variables()

                # Split gradients
                encoder_grads = gradients[:len(encoder_vars)]
                head_grads = gradients[len(encoder_vars):]

                # Apply to respective optimizers
                self.encoder_optimizer.apply_gradients(zip(encoder_grads, encoder_vars))
                self.head_optimizer.apply_gradients(zip(head_grads, head_vars))

            # Compute model-specific metrics (e.g., accuracy)
            batch_metrics = self.model.compute_metrics(predictions, labels, mask=None)

            # Log progress
            if (batch_idx + 1) % log_every == 0 or (batch_idx + 1) == len(dataset):
                loss_val = float(loss)
                losses.append(loss_val)

                # Accumulate metrics
                for metric_name, metric_value in batch_metrics.items():
                    if metric_name not in metrics_accum:
                        metrics_accum[metric_name] = []
                    metrics_accum[metric_name].append(float(metric_value))

                # Build log string
                avg_loss = np.mean(losses)
                log_str = f"  Batch {batch_idx+1} - loss: {avg_loss:.6f}"
                for metric_name, values in metrics_accum.items():
                    log_str += f" - {metric_name}: {np.mean(values):.4f}"
                print(log_str, end='\r')

        print(" " * 80, end='\r')  # Clear line

        # Compute average metrics
        avg_metrics = {name: np.mean(values) for name, values in metrics_accum.items()}

        return (np.mean(losses) if losses else float(loss), avg_metrics)

    def _validate_epoch(self, dataset: tf.data.Dataset):
        """
        Validate one epoch.

        Returns:
            (avg_loss, avg_metrics_dict)
        """
        total_loss = 0.0
        metrics_accum = {}
        num_batches = 0

        for batch in dataset:
            x, mask, labels = batch

            predictions = self.model((x, mask), training=False)
            loss = self.model.compute_loss(predictions, labels, mask=None)

            # Compute model-specific metrics
            batch_metrics = self.model.compute_metrics(predictions, labels, mask=None)

            total_loss += float(loss)

            # Accumulate metrics
            for metric_name, metric_value in batch_metrics.items():
                if metric_name not in metrics_accum:
                    metrics_accum[metric_name] = []
                metrics_accum[metric_name].append(float(metric_value))

            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        avg_metrics = {name: np.mean(values) for name, values in metrics_accum.items()}
        return avg_loss, avg_metrics

    def _save_best_model(self):
        """Save best model."""
        best_path = self.run_dir / "best_model.keras"
        self.model.save(best_path)

    def _save_training_log(self):
        """Save training log as JSON."""
        log = {
            'train_losses': self.history['train_loss'],
            'val_losses': self.history['val_loss'],
            'learning_rates': self.history['learning_rates'],
            'epochs': self.history['epochs'],
            'best_epoch': self.best_epoch,
            'best_train_loss': float(self.history['train_loss'][self.best_epoch - 1]),
            'best_val_loss': float(self.best_val_loss),
            'total_epochs': len(self.history['epochs']),
            'early_stopped': self.early_stopped
        }

        # Add all tracked metrics
        for key in self.history:
            if key.startswith('train_') or key.startswith('val_'):
                if key not in ['train_loss', 'val_loss']:  # Already added
                    log[key + 's'] = self.history[key]  # Pluralize key name for consistency

                    # Add best values for val metrics
                    if key.startswith('val_'):
                        metric_name = key[4:]
                        log[f'best_val_{metric_name}'] = float(self.history[key][self.best_epoch - 1])
                    if key.startswith('train_'):
                        metric_name = key[6:]
                        log[f'best_train_{metric_name}'] = float(self.history[key][self.best_epoch - 1])

        if self.encoder_optimizer is not None:
            log['encoder_lrs'] = self.history['encoder_lrs']

        log_path = self.run_dir / "training_log.json"
        with open(log_path, 'w') as f:
            json.dump(log, f, indent=2)

    def _save_loss_curves(self):
        """Save loss and metric curves plots."""
        plotter = LossPlotter(self.run_dir)

        # Loss curves (reuse existing plotter)
        plotter.plot(
            train_losses=self.history['train_loss'],
            val_losses=self.history['val_loss'],
            best_epoch=self.best_epoch
        )

        # Save plots for all other metrics (e.g., accuracy)
        import matplotlib.pyplot as plt

        epochs = self.history['epochs']

        # Find all metric names (exclude loss which is already plotted)
        metric_names = set()
        for key in self.history:
            if key.startswith('train_') and key != 'train_loss':
                metric_name = key[6:]  # Remove 'train_' prefix
                metric_names.add(metric_name)

        # Plot each metric
        for metric_name in metric_names:
            train_key = f'train_{metric_name}'
            val_key = f'val_{metric_name}'

            if train_key in self.history and val_key in self.history:
                fig, ax = plt.subplots(figsize=(10, 6))

                ax.plot(epochs, self.history[train_key], label=f'Train {metric_name.capitalize()}', linewidth=2)
                ax.plot(epochs, self.history[val_key], label=f'Val {metric_name.capitalize()}', linewidth=2)

                # Mark best epoch
                if self.best_epoch > 0 and self.best_epoch <= len(epochs):
                    best_val = self.history[val_key][self.best_epoch - 1]
                    ax.axvline(x=self.best_epoch, color='r', linestyle='--', alpha=0.5, label='Best Epoch')
                    ax.scatter([self.best_epoch], [best_val], color='r', s=100, zorder=5)

                ax.set_xlabel('Epoch', fontsize=12)
                ax.set_ylabel(metric_name.capitalize(), fontsize=12)
                ax.set_title(f'Training and Validation {metric_name.capitalize()}', fontsize=14, fontweight='bold')
                ax.legend(fontsize=10)
                ax.grid(True, alpha=0.3)

                plt.tight_layout()
                plt.savefig(self.run_dir / f'{metric_name}_curves.png', dpi=150, bbox_inches='tight')
                plt.close()

    def _save_model_info(self):
        """Save model architecture info."""
        info_path = self.run_dir / "model_info.txt"
        with open(info_path, 'w') as f:
            # Write model info dict
            info = self.model.get_model_info()
            f.write("DOWNSTREAM MODEL CONFIGURATION\n")
            f.write(f"{'='*80}\n\n")
            for key, value in info.items():
                f.write(f"{key}: {value}\n")

            f.write(f"\n{'='*80}\n")
            f.write("KERAS MODEL SUMMARY\n")
            f.write(f"{'='*80}\n\n")

            # Overall model summary
            self.model.summary(print_fn=lambda x: f.write(x + '\n'))

            # Encoder summary
            if hasattr(self.model, 'encoder'):
                f.write(f"\n{'='*80}\n")
                f.write("ENCODER DETAILS\n")
                f.write(f"{'='*80}\n\n")
                self.model.encoder.summary(print_fn=lambda x: f.write(x + '\n'))

            # Head summary (works for any *_head attribute)
            for attr in ('classification_head', 'regression_head'):
                if hasattr(self.model, attr):
                    head_label = attr.replace('_', ' ').upper() + ' DETAILS'
                    f.write(f"\n{'='*80}\n")
                    f.write(f"{head_label}\n")
                    f.write(f"{'='*80}\n\n")
                    getattr(self.model, attr).summary(print_fn=lambda x: f.write(x + '\n'))
                    break
