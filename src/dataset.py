"""
Data loading utilities for MNIST dataset.

Handles downloading, preprocessing, and batch loading of MNIST data.
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from pathlib import Path
from typing import Tuple


def get_data_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Define data preprocessing and augmentation transforms.
    
    Returns:
        Tuple of (train_transforms, test_transforms)
    """
    # Training augmentations
    train_transforms = transforms.Compose([
        transforms.RandomRotation(10),          # Add some rotation variance
        transforms.ToTensor(),                  # Convert PIL image to tensor
        transforms.Normalize(
            mean=(0.1307,),                     # MNIST mean
            std=(0.3081,)                       # MNIST std
        )
    ])
    
    # Test/validation transforms (no augmentation, just normalization)
    test_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.1307,),
            std=(0.3081,)
        )
    ])
    
    return train_transforms, test_transforms


def get_dataloaders(
    data_dir: str = "./data",
    batch_size: int = 64,
    num_workers: int = 2,
    val_split: float = 0.1
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create data loaders for training, validation, and testing.
    
    Args:
        data_dir: Directory to store MNIST data
        batch_size: Batch size for data loaders
        num_workers: Number of worker processes for data loading
        val_split: Fraction of training data to use for validation
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create data directory if it doesn't exist
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    
    # Get transforms
    train_transforms, test_transforms = get_data_transforms()
    
    # Load training dataset
    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transforms
    )
    
    # Load test dataset
    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=test_transforms
    )
    
    # Split training data into train and validation sets
    train_size = int(len(train_dataset) * (1 - val_split))
    val_size = len(train_dataset) - train_size
    train_split, val_split_data = random_split(
        train_dataset,
        [train_size, val_size]
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_split,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_split_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
