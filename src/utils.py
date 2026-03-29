"""
Utility functions for model training and evaluation.
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Optional, Tuple
import json
import os


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    accuracy: float,
    checkpoint_dir: str = "./checkpoints",
    filename: Optional[str] = None
) -> str:
    """
    Save model checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        epoch: Current epoch number
        loss: Current loss value
        accuracy: Current accuracy
        checkpoint_dir: Directory to save checkpoint
        filename: Custom filename (default: checkpoint_epoch_{epoch}.pt)
    
    Returns:
        Path to saved checkpoint
    """
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    if filename is None:
        filename = f"checkpoint_epoch_{epoch}.pt"
    
    filepath = os.path.join(checkpoint_dir, filename)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'accuracy': accuracy,
    }
    
    torch.save(checkpoint, filepath)
    return filepath


def load_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    checkpoint_path: str,
    device: torch.device
) -> Tuple[int, float, float]:
    """
    Load model from checkpoint.
    
    Args:
        model: Model to load state into
        optimizer: Optimizer to load state into
        checkpoint_path: Path to checkpoint file
        device: Device to load onto
    
    Returns:
        Tuple of (epoch, loss, accuracy)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint['epoch'], checkpoint['loss'], checkpoint['accuracy']


def save_best_model(
    model: nn.Module,
    save_dir: str = "./checkpoints",
    filename: str = "best_model.pt"
) -> str:
    """
    Save the best model (without optimizer state, for inference).
    
    Args:
        model: Model to save
        save_dir: Directory to save model
        filename: Filename for saved model
    
    Returns:
        Path to saved model
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    filepath = os.path.join(save_dir, filename)
    
    torch.save(model.state_dict(), filepath)
    return filepath


def load_model_for_inference(
    model: nn.Module,
    model_path: str,
    device: torch.device
) -> nn.Module:
    """
    Load model weights for inference.
    
    Args:
        model: Model instance to load weights into
        model_path: Path to saved model weights
        device: Device to load onto
    
    Returns:
        Model with loaded weights
    """
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def calculate_metrics(
    outputs: torch.Tensor,
    targets: torch.Tensor
) -> Tuple[float, float]:
    """
    Calculate accuracy and other metrics.
    
    Args:
        outputs: Model outputs (logits) of shape (batch_size, num_classes)
        targets: Ground truth labels of shape (batch_size,)
    
    Returns:
        Tuple of (accuracy, )
    """
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == targets).sum().item()
    accuracy = correct / targets.size(0)
    return accuracy


def save_training_config(
    config: Dict,
    save_dir: str = "./checkpoints",
    filename: str = "training_config.json"
) -> str:
    """
    Save training configuration for reproducibility.
    
    Args:
        config: Configuration dictionary
        save_dir: Directory to save config
        filename: Filename for config
    
    Returns:
        Path to saved config
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    filepath = os.path.join(save_dir, filename)
    
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=4)
    
    return filepath
