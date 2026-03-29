"""
CNN Model for MNIST Classification

A simple but effective Convolutional Neural Network for MNIST digit recognition.
The model uses two convolutional blocks followed by fully connected layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTConvNet(nn.Module):
    """
    Convolutional Neural Network for MNIST classification.
    
    Architecture:
    - Conv Block 1: 1 -> 32 filters, 3x3 kernel, followed by ReLU and MaxPool
    - Conv Block 2: 32 -> 64 filters, 3x3 kernel, followed by ReLU and MaxPool
    - Flatten and Dropout (0.5)
    - Fully Connected: 64 * 7 * 7 -> 128 -> 10 classes
    
    Input shape: (batch_size, 1, 28, 28)
    Output shape: (batch_size, 10)
    """
    
    def __init__(self, num_classes: int = 10, dropout_rate: float = 0.5):
        """
        Initialize the CNN model.
        
        Args:
            num_classes: Number of output classes (default: 10 for MNIST)
            dropout_rate: Dropout probability for regularization
        """
        super(MNISTConvNet, self).__init__()
        
        # First convolutional block: 1 input channel -> 32 output channels
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            padding=1,
            bias=True
        )
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Second convolutional block: 32 input channels -> 64 output channels
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1,
            bias=True
        )
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(p=dropout_rate)
        
        # Fully connected layers
        # After two max pooling operations, spatial dimensions: 28 -> 14 -> 7
        # So flattened size: 64 * 7 * 7 = 3136
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 1, 28, 28)
        
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # First convolutional block
        # Input: (batch, 1, 28, 28)
        x = self.conv1(x)  # (batch, 32, 28, 28)
        x = self.bn1(x)    # Batch normalization
        x = F.relu(x)      # Activation function
        x = self.pool1(x)  # Max pooling -> (batch, 32, 14, 14)
        
        # Second convolutional block
        # Input: (batch, 32, 14, 14)
        x = self.conv2(x)  # (batch, 64, 14, 14)
        x = self.bn2(x)    # Batch normalization
        x = F.relu(x)      # Activation function
        x = self.pool2(x)  # Max pooling -> (batch, 64, 7, 7)
        
        # Flatten for fully connected layers
        # (batch, 64, 7, 7) -> (batch, 64 * 7 * 7)
        x = x.flatten(start_dim=1)
        
        # Dropout for regularization
        x = self.dropout(x)
        
        # Fully connected layers
        x = self.fc1(x)    # (batch, 128)
        x = F.relu(x)      # Activation
        x = self.dropout(x)  # Additional dropout
        x = self.fc2(x)    # (batch, 10) - logits
        
        return x
    
    def get_model_size(self) -> int:
        """
        Calculate total number of trainable parameters.
        
        Returns:
            Total number of parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(device: torch.device, **kwargs) -> MNISTConvNet:
    """
    Create and initialize the model.
    
    Args:
        device: Device to place model on (cpu or cuda)
        **kwargs: Additional arguments to pass to MNISTConvNet
    
    Returns:
        Initialized model on specified device
    """
    model = MNISTConvNet(**kwargs)
    model = model.to(device)
    return model
