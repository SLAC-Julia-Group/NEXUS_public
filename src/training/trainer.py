"""
Trainer class for model training with TensorFlow/Keras.
"""

import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf
import yaml
from tensorflow import keras

from src.utils.config import Config
from src.training.callbacks import EarlyStoppingCallback, CheckpointCallback, LossPlotter


class Trainer:
    """
    Trainer for TensorFlow/Keras models.

    Features:
    - Learning rate scheduling (constant, reduce_on_plateau)
    - Early stopping
    - Checkpointing (best model + periodic)
    - Loss curve visualization
    - Training log export
    """

    def __init__(self, model: keras.Model, config: Config, run_dir: Optional[Path] = None):
        """
        Initialize trainer.

        Args:
            model: Keras model to train
            config: Configuration object
            run_dir: Optional run directory (auto-generated if None)
        """
        self.model = model
        self.config = config

        # Setup run directory structure
        if run_dir is None:
            # Use config name only (no timestamp) for consistent directory structure
            base_dir = Path(getattr(config, 'checkpoint_dir', 'runs')) / config.name
            self.run_dir = base_dir / 'training'
        else:
            self.run_dir = run_dir

        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Also create base run directory for config copy
        self.base_run_dir = self.run_dir.parent

        # Device setup
        self.device = self._setup_device()

        # Training state
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rates': [],
            'epochs': []
        }

        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.current_epoch = 0
        self.early_stopped = False

        # Setup optimizer and scheduler
        self.optimizer = self._build_optimizer()
        self.lr_scheduler = self._build_lr_scheduler()

        # Setup callbacks
        self.callbacks = self._build_callbacks()

        # Copy config to run directory
        self._save_config()

        print(f"Trainer initialized")
        print(f"Run directory: {self.run_dir}")
        print(f"Device: {self.device}")

    def _setup_device(self) -> str:
        """Report the compute device. GPU memory growth is configured once in the
        entry script (scripts/train.py), before any GPU is initialized."""
        gpus = tf.config.list_physical_devices('GPU')
        if gpus and self.config.device == "cuda":
            return f"GPU ({len(gpus)} device{'s' if len(gpus) > 1 else ''})"
        return "CPU"

    def _build_optimizer(self) -> keras.optimizers.Optimizer:
        """Build optimizer.

        jit_compile=False is REQUIRED here: training uses a custom eager
        GradientTape loop, so the optimizer's XLA update path (_update_step_xla)
        only retraces every step and hangs under mixed precision (bf16). The
        optimizer's own jit_compile defaults to True and is NOT controlled by
        model.compile(jit_compile=...), so it must be disabled at construction.
        """
        weight_decay = getattr(self.config, 'weight_decay', None) or 0.0
        grad_clip = getattr(self.config, 'grad_clip', None)
        return keras.optimizers.AdamW(
            learning_rate=self.config.learning_rate,
            weight_decay=weight_decay,          # AdamW decay (0 ⇒ plain Adam)
            global_clipnorm=grad_clip,          # gradient clipping (None ⇒ off)
            jit_compile=False,
        )

    def _build_lr_scheduler(self) -> Optional[keras.callbacks.Callback]:
        """Build learning rate scheduler."""
        scheduler_type = getattr(self.config, 'lr_scheduler', 'constant')
        if scheduler_type == "constant":
            return None
        elif scheduler_type == "reduce_on_plateau":
            return keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=getattr(self.config, 'lr_reduction_factor', 0.5),
                patience=getattr(self.config, 'lr_patience', 10),
                min_lr=getattr(self.config, 'lr_min', 1e-7),
                verbose=1
            )
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_type}")

    def _build_callbacks(self) -> list:
        """Build training callbacks (custom callbacks only, not Keras callbacks)."""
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

        # NOTE: lr_scheduler is handled separately (Keras callback with different signature)

        return callbacks

    def _save_config(self):
        """Save configuration to base run directory."""
        config_path = self.base_run_dir / "config.yaml"
        if hasattr(self.config, '_config_path') and self.config._config_path:
            shutil.copy(self.config._config_path, config_path)
        else:
            # Fallback: save config attributes
            config_dict = {k: v for k, v in self.config.__dict__.items() if not k.startswith('_')}
            with open(config_path, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    def train(self, train_data: tf.data.Dataset, val_data: tf.data.Dataset):
        """
        Train model.

        Args:
            train_data: Training dataset
            val_data: Validation dataset
        """
        print(f"\n{'='*80}")
        print("TRAINING")
        print(f"{'='*80}\n")

        # Attach the optimizer/loss to the model (used by the LR scheduler).
        # jit_compile is OFF: training uses a custom GradientTape loop (eager
        # forward/backward), so XLA would only wrap the optimizer's update step —
        # there it retraces every step and, under mixed precision (bf16), hangs
        # in XLA compilation while ballooning GPU memory. Disabling it is faster
        # here and fixes the hang.
        self.model.compile(
            optimizer=self.optimizer,
            loss=self.model.compute_loss,
            run_eagerly=False,
            jit_compile=False
        )

        # Initialize Keras LR scheduler with model reference
        if self.lr_scheduler is not None:
            self.lr_scheduler.set_model(self.model)

        # Print model info and structure
        print(self.model.get_model_info())
        print(f"\n{'='*80}")
        print("MODEL STRUCTURE")
        print(f"{'='*80}\n")
        self.model.summary()

        # Print detailed encoder/decoder structure
        if hasattr(self.model, 'encoder') and hasattr(self.model, 'decoder'):
            print(f"\n{'='*80}")
            print("ENCODER")
            print(f"{'='*80}\n")
            self.model.encoder.summary()
            print(f"\n{'='*80}")
            print("DECODER")
            print(f"{'='*80}\n")
            self.model.decoder.summary()

        epochs = getattr(self.config, 'epochs', 100)
        patience = getattr(self.config, 'patience', 50)
        print(f"\n{'='*80}")
        print(f"Training for {epochs} epochs (patience={patience})")
        print(f"{'='*80}\n")

        # Compile the per-batch train/val steps into graph-mode tf.functions.
        self._train_step_fn, self._val_step_fn = self._build_step_fns()

        start_time = time.time()

        # Training loop
        for epoch in range(1, epochs + 1):
            self.current_epoch = epoch
            epoch_start = time.time()

            # Train one epoch
            train_loss = self._train_epoch(train_data)

            # Validate
            val_loss = self._validate_epoch(val_data)

            # Record history
            current_lr = float(self.optimizer.learning_rate.numpy())
            self.history['train_loss'].append(float(train_loss))
            self.history['val_loss'].append(float(val_loss))
            self.history['learning_rates'].append(current_lr)
            self.history['epochs'].append(epoch)

            # Update best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self._save_best_model()

            # Epoch summary
            epoch_time = time.time() - epoch_start
            print(f"Epoch {epoch}/{epochs} - "
                  f"{epoch_time:.1f}s - "
                  f"train_loss: {train_loss:.6f} - "
                  f"val_loss: {val_loss:.6f} - "
                  f"lr: {current_lr:.2e} "
                  f"{'[BEST]' if epoch == self.best_epoch else ''}")

            # Custom callbacks (early stopping, checkpointing)
            stop_training = False
            for callback in self.callbacks:
                if callback.on_epoch_end(epoch, val_loss, self.model):
                    stop_training = True
                    break

            # Keras LR scheduler callback (different signature)
            if self.lr_scheduler is not None:
                self.lr_scheduler.on_epoch_end(epoch, logs={'val_loss': val_loss})

            # Checkpoint saving
            save_every = getattr(self.config, 'save_every', 50)
            if epoch % save_every == 0:
                self._save_checkpoint(epoch)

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
        print(f"Final train loss: {self.history['train_loss'][-1]:.6f}")

        # Save final artifacts
        self._save_training_log()
        self._save_loss_curves()
        self._save_model_info()

        print(f"\nResults saved to: {self.run_dir}")

    def _build_step_fns(self):
        """Compile the per-batch train/val steps as graph-mode tf.functions.

        This removes the per-op Python dispatch overhead of an eager loop —
        typically a 5-30x speedup for the Transformer. This is plain graph mode
        (NOT XLA jit_compile, which hangs under mixed precision). reduce_retracing
        tolerates the smaller final batch of each epoch (only ~2 traces total).
        """
        @tf.function(reduce_retracing=True)
        def train_step(x, mask):
            with tf.GradientTape() as tape:
                output = self.model((x, mask), training=True)
                loss = self.model.compute_loss(x, output['reconstruction'], mask)
            grads = tape.gradient(loss, self.model.trainable_variables)
            self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
            return loss

        @tf.function(reduce_retracing=True)
        def val_step(x, mask):
            output = self.model((x, mask), training=False)
            return self.model.compute_loss(x, output['reconstruction'], mask)

        return train_step, val_step

    def _train_epoch(self, dataset: tf.data.Dataset) -> float:
        """Train one epoch."""
        losses = []
        log_every = getattr(self.config, 'log_every', 100)

        loss = None
        for batch_idx, (x, mask) in enumerate(dataset):
            loss = self._train_step_fn(x, mask)

            # Only convert to Python every log_every batches to avoid GPU sync overhead
            if (batch_idx + 1) % log_every == 0 or (batch_idx + 1) == len(dataset):
                losses.append(float(loss))
                print(f"  Batch {batch_idx+1} - loss: {np.mean(losses):.6f}", end='\r')

        print(" " * 80, end='\r')  # Clear line
        return np.mean(losses) if losses else float(loss)

    def _validate_epoch(self, dataset: tf.data.Dataset) -> float:
        """Validate one epoch."""
        total_loss = 0.0   # accumulates on-device; synced to Python once at the end
        num_batches = 0
        for x, mask in dataset:
            total_loss += self._val_step_fn(x, mask)
            num_batches += 1
        return float(total_loss) / num_batches if num_batches > 0 else 0.0

    def _save_best_model(self):
        """Save best model."""
        best_path = self.run_dir / "best_model.keras"
        self.model.save(best_path)

    def _save_checkpoint(self, epoch: int):
        """Save periodic checkpoint."""
        ckpt_path = self.run_dir / f"checkpoint_epoch_{epoch}.keras"
        self.model.save(ckpt_path)

        # Cleanup old checkpoints
        keep_last_n = getattr(self.config, 'keep_last_n', 3)
        checkpoints = sorted(self.run_dir.glob("checkpoint_epoch_*.keras"))
        if len(checkpoints) > keep_last_n:
            for old_ckpt in checkpoints[:-keep_last_n]:
                old_ckpt.unlink()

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

        log_path = self.run_dir / "training_log.json"
        with open(log_path, 'w') as f:
            json.dump(log, f, indent=2)

    def _save_loss_curves(self):
        """Save loss curves plot."""
        plotter = LossPlotter(self.run_dir)
        plotter.plot(
            train_losses=self.history['train_loss'],
            val_losses=self.history['val_loss'],
            best_epoch=self.best_epoch
        )

    def _save_model_info(self):
        """Save model architecture info."""
        info_path = self.run_dir / "model_info.txt"
        with open(info_path, 'w') as f:
            # Write model info dict
            info = self.model.get_model_info()
            f.write("MODEL CONFIGURATION\n")
            f.write(f"{'='*80}\n\n")
            for key, value in info.items():
                f.write(f"{key}: {value}\n")

            f.write(f"\n{'='*80}\n")
            f.write("KERAS MODEL SUMMARY\n")
            f.write(f"{'='*80}\n\n")

            # Overall model summary
            self.model.summary(print_fn=lambda x: f.write(x + '\n'))

            # Detailed encoder/decoder summaries (if available)
            if hasattr(self.model, 'encoder') and hasattr(self.model, 'decoder'):
                f.write(f"\n{'='*80}\n")
                f.write("ENCODER DETAILS\n")
                f.write(f"{'='*80}\n\n")
                self.model.encoder.summary(print_fn=lambda x: f.write(x + '\n'))

                f.write(f"\n{'='*80}\n")
                f.write("DECODER DETAILS\n")
                f.write(f"{'='*80}\n\n")
                self.model.decoder.summary(print_fn=lambda x: f.write(x + '\n'))
