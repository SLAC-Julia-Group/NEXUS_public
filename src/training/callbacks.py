"""
Training callbacks for early stopping, checkpointing, and visualization.
"""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras


class EarlyStoppingCallback:
    """
    Early stopping callback.

    Monitors validation loss and stops training if no improvement for patience epochs.
    """

    def __init__(self, patience: int = 50, min_delta: float = 0.0, verbose: bool = True):
        """
        Initialize early stopping callback.

        Args:
            patience: Number of epochs with no improvement to wait
            min_delta: Minimum change to qualify as improvement
            verbose: Print messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose

        self.best_loss = float('inf')
        self.wait = 0

    def on_epoch_end(self, epoch: int, val_loss: float, model: keras.Model) -> bool:
        """
        Called at end of epoch.

        Args:
            epoch: Current epoch number
            val_loss: Validation loss
            model: Model being trained

        Returns:
            True if training should stop, False otherwise
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                if self.verbose:
                    print(f"\nEarly stopping: no improvement for {self.patience} epochs")
                return True

        return False


class CheckpointCallback:
    """
    Checkpointing callback.

    Saves model checkpoints periodically and manages checkpoint cleanup.
    """

    def __init__(
        self,
        run_dir: Path,
        save_every: int = 50,
        keep_last_n: int = 3,
        verbose: bool = True
    ):
        """
        Initialize checkpoint callback.

        Args:
            run_dir: Run directory for saving checkpoints
            save_every: Save checkpoint every N epochs
            keep_last_n: Keep last N checkpoints
            verbose: Print messages
        """
        self.run_dir = run_dir
        self.save_every = save_every
        self.keep_last_n = keep_last_n
        self.verbose = verbose

    def on_epoch_end(self, epoch: int, val_loss: float, model: keras.Model) -> bool:
        """
        Called at end of epoch.

        Args:
            epoch: Current epoch number
            val_loss: Validation loss
            model: Model being trained

        Returns:
            False (never stops training)
        """
        # This is handled in Trainer class for simplicity
        return False


class LossPlotter:
    """
    Loss curve plotter.

    Creates visualization of training and validation loss curves.
    """

    def __init__(self, save_dir: Path):
        """
        Initialize plotter.

        Args:
            save_dir: Directory to save plots
        """
        self.save_dir = save_dir

    def plot(
        self,
        train_losses: list,
        val_losses: list,
        best_epoch: Optional[int] = None
    ):
        """
        Plot and save loss curves.

        Args:
            train_losses: Training loss history
            val_losses: Validation loss history
            best_epoch: Best epoch number (optional, will be marked on plot)
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        epochs = np.arange(1, len(train_losses) + 1)

        # Plot losses
        ax.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
        ax.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)

        # Mark best epoch
        if best_epoch is not None and best_epoch <= len(val_losses):
            ax.axvline(x=best_epoch, color='green', linestyle='--',
                      linewidth=1.5, alpha=0.7, label=f'Best Epoch ({best_epoch})')
            ax.plot(best_epoch, val_losses[best_epoch - 1], 'g*',
                   markersize=15, label=f'Best Val Loss: {val_losses[best_epoch - 1]:.6f}')

        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10, loc='best')
        ax.grid(True, alpha=0.3)

        # Use log scale if losses vary significantly
        loss_range = max(max(train_losses), max(val_losses)) / min(min(train_losses), min(val_losses))
        if loss_range > 100:
            ax.set_yscale('log')
            ax.set_ylabel('Loss (log scale)', fontsize=12)

        plt.tight_layout()

        save_path = self.save_dir / "loss_curves.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Loss curves saved to: {save_path}")
