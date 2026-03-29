"""
Complete training script for MNIST CNN with wandb logging.

Usage:
    python src/train.py [--epochs 10] [--batch-size 64] [--lr 0.001]
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import wandb
from pathlib import Path
from tqdm import tqdm
from typing import Dict, Tuple

from src.model import create_model
from src.dataset import get_dataloaders
from src.utils import (
    save_checkpoint, save_best_model, save_training_config,
    calculate_metrics
)


class Trainer:
    """Training manager for MNIST CNN model."""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        lr: float = 0.001,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
    ):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            device: Device to train on
            lr: Learning rate
            momentum: Momentum for SGD optimizer
            weight_decay: L2 regularization coefficient
        """
        self.model = model
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay
        )
        # Learning rate scheduler: reduce learning rate every 5 epochs
        self.scheduler = StepLR(self.optimizer, step_size=5, gamma=0.1)
    
    def train_epoch(self, train_loader) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
        
        Returns:
            Tuple of (average_loss, average_accuracy)
        """
        self.model.train()
        total_loss = 0.0
        total_accuracy = 0.0
        num_batches = 0
        
        # Progress bar for training
        progress_bar = tqdm(
            train_loader,
            desc="Training",
            leave=False,
            total=len(train_loader)
        )
        
        for images, labels in progress_bar:
            # Move data to device
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            # Calculate metrics
            accuracy = calculate_metrics(outputs, labels)
            
            # Accumulate metrics
            total_loss += loss.item()
            total_accuracy += accuracy
            num_batches += 1
            
            progress_bar.update(1)
        
        avg_loss = total_loss / num_batches
        avg_accuracy = total_accuracy / num_batches
        
        return avg_loss, avg_accuracy
    
    def validate(self, val_loader) -> Tuple[float, float]:
        """
        Validate model on validation set.
        
        Args:
            val_loader: Validation data loader
        
        Returns:
            Tuple of (average_loss, average_accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        total_accuracy = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                # Move data to device
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Calculate metrics
                accuracy = calculate_metrics(outputs, labels)
                
                # Accumulate metrics
                total_loss += loss.item()
                total_accuracy += accuracy
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_accuracy = total_accuracy / num_batches
        
        return avg_loss, avg_accuracy
    
    def test(self, test_loader) -> Tuple[float, float]:
        """
        Test model on test set.
        
        Args:
            test_loader: Test data loader
        
        Returns:
            Tuple of (average_loss, average_accuracy)
        """
        return self.validate(test_loader)


def train(
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 0.001,
    data_dir: str = "./data",
    checkpoint_dir: str = "./checkpoints",
    device_name: str = "auto",
    use_wandb: bool = True,
    wandb_project: str = "mnist-cnn",
    wandb_entity: Optional[str] = None,
) -> Dict:
    """
    Main training function.
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size for training
        lr: Learning rate
        data_dir: Directory for MNIST data
        checkpoint_dir: Directory to save checkpoints
        device_name: Device to use ('cuda', 'cpu', or 'auto')
        use_wandb: Whether to use wandb for logging
        wandb_project: Wandb project name
        wandb_entity: Wandb entity name
    
    Returns:
        Dictionary containing training results
    """
    # Setup device
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    
    print(f"Using device: {device}")
    
    # Initialize wandb
    if use_wandb:
        wandb.init(
            project=wandb_project,
            entity=wandb_entity,
            config={
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": lr,
                "device": str(device),
            }
        )
    
    # Create data loaders
    print("Loading MNIST dataset...")
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=2,
        val_split=0.1
    )
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    
    # Create model
    model = create_model(device, num_classes=10, dropout_rate=0.5)
    print(f"Model parameters: {model.get_model_size():,}")
    
    # Create trainer
    trainer = Trainer(model, device, lr=lr)
    
    # Training loop
    best_val_accuracy = 0.0
    training_history = {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],
    }
    
    print("\nStarting training...")
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        
        # Train
        train_loss, train_accuracy = trainer.train_epoch(train_loader)
        training_history['train_loss'].append(train_loss)
        training_history['train_accuracy'].append(train_accuracy)
        
        # Validate
        val_loss, val_accuracy = trainer.validate(val_loader)
        training_history['val_loss'].append(val_loss)
        training_history['val_accuracy'].append(val_accuracy)
        
        # Step scheduler
        trainer.scheduler.step()
        
        # Print metrics
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}")
        
        # Log to wandb
        if use_wandb:
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
                'train_accuracy': train_accuracy,
                'val_loss': val_loss,
                'val_accuracy': val_accuracy,
                'learning_rate': trainer.optimizer.param_groups[0]['lr'],
            })
        
        # Save checkpoint
        checkpoint_path = save_checkpoint(
            model,
            trainer.optimizer,
            epoch,
            val_loss,
            val_accuracy,
            checkpoint_dir=checkpoint_dir
        )
        print(f"  Checkpoint saved: {checkpoint_path}")
        
        # Save best model
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_model_path = save_best_model(
                model,
                save_dir=checkpoint_dir,
                filename="best_model.pt"
            )
            print(f"  Best model updated: {best_model_path}")
    
    # Test on test set
    print("\nTesting on test set...")
    test_loss, test_accuracy = trainer.test(test_loader)
    print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_accuracy:.4f}")
    
    if use_wandb:
        wandb.log({
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
        })
        wandb.finish()
    
    # Save training config
    config = {
        'epochs': epochs,
        'batch_size': batch_size,
        'learning_rate': lr,
        'device': str(device),
        'best_val_accuracy': best_val_accuracy,
        'test_accuracy': test_accuracy,
    }
    config_path = save_training_config(config, checkpoint_dir)
    print(f"Training config saved: {config_path}")
    
    return {
        'best_val_accuracy': best_val_accuracy,
        'test_accuracy': test_accuracy,
        'history': training_history,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train MNIST CNN model"
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=10,
        help='Number of training epochs (default: 10)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=64,
        help='Batch size for training (default: 64)'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=0.001,
        help='Learning rate (default: 0.001)'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='./data',
        help='Directory for MNIST data (default: ./data)'
    )
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        default='./checkpoints',
        help='Directory to save checkpoints (default: ./checkpoints)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cuda', 'cpu'],
        help='Device to use (default: auto)'
    )
    parser.add_argument(
        '--no-wandb',
        action='store_true',
        help='Disable wandb logging'
    )
    parser.add_argument(
        '--wandb-project',
        type=str,
        default='mnist-cnn',
        help='Wandb project name (default: mnist-cnn)'
    )
    parser.add_argument(
        '--wandb-entity',
        type=str,
        default=None,
        help='Wandb entity name (optional)'
    )
    
    args = parser.parse_args()
    
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        device_name=args.device,
        use_wandb=not args.no_wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
    )
