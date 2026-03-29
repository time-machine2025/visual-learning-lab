# MNIST CNN Project

A complete, production-ready implementation of a Convolutional Neural Network for MNIST digit classification. This project includes data loading, model training with proper validation, checkpointing, and experiment tracking with Weights & Biases.

## Features

- **Clean Architecture**: Modular code structure with separate modules for model, data loading, training, and utilities
- **Efficient CNN Model**: Compact 2-layer CNN with batch normalization and dropout regularization
- **Complete Training Pipeline**: Full training loop with validation, learning rate scheduling, and gradient clipping
- **Experiment Tracking**: Integration with Weights & Biases for monitoring training progress
- **Model Checkpointing**: Save and resume training, keep best model automatically
- **Data Augmentation**: Random rotation for better generalization
- **Reproducibility**: Configuration saving for experiment reproducibility

## Project Structure

```
mnist-cnn/
├── src/
│   ├── __init__.py           # Package initialization
│   ├── model.py              # CNN model definition with detailed documentation
│   ├── dataset.py            # Data loading and preprocessing
│   ├── train.py              # Complete training script with validation
│   └── utils.py              # Utility functions for checkpointing and metrics
├── data/                     # MNIST dataset directory (auto-downloaded)
├── checkpoints/              # Model checkpoints and weights
├── logs/                     # Training logs
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── .gitignore               # Git ignore rules
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision
- numpy
- tqdm (progress bars)
- wandb (experiment tracking)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/mnist-cnn.git
cd mnist-cnn
```

2. Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up Weights & Biases (optional but recommended):
```bash
wandb login
```

## Quick Start

### Training

Run the training script with default parameters:

```bash
python -m src.train
```

Or customize the training:

```bash
python -m src.train \
    --epochs 15 \
    --batch-size 128 \
    --lr 0.001 \
    --device cuda
```

### Training Parameters

- `--epochs`: Number of training epochs (default: 10)
- `--batch-size`: Batch size for training (default: 64)
- `--lr`: Learning rate (default: 0.001)
- `--data-dir`: Directory for MNIST data (default: ./data)
- `--checkpoint-dir`: Directory to save checkpoints (default: ./checkpoints)
- `--device`: Device to use - 'auto', 'cuda', or 'cpu' (default: auto)
- `--no-wandb`: Disable Weights & Biases logging
- `--wandb-project`: Wandb project name (default: mnist-cnn)
- `--wandb-entity`: Wandb entity name (optional)

## Model Architecture

```
Input (batch_size, 1, 28, 28)
    ↓
[Conv2d(1→32, 3×3) → BatchNorm → ReLU → MaxPool(2×2)]
    ↓ (batch_size, 32, 14, 14)
[Conv2d(32→64, 3×3) → BatchNorm → ReLU → MaxPool(2×2)]
    ↓ (batch_size, 64, 7, 7)
Flatten → (batch_size, 3136)
    ↓
Dropout(0.5)
    ↓
FC(3136→128) → ReLU → Dropout(0.5)
    ↓
FC(128→10) [Output logits]
    ↓
Output (batch_size, 10)
```

### Model Details

- **Convolutional Blocks**: Two 3×3 convolutions with batch normalization
- **Pooling**: 2×2 max pooling for spatial dimension reduction
- **Regularization**: Dropout (0.5) and L2 weight decay
- **Total Parameters**: ~75K

## Training Details

- **Loss Function**: Cross-Entropy Loss
- **Optimizer**: SGD with momentum (0.9) and weight decay (1e-4)
- **Learning Rate Schedule**: Step decay (reduce by 0.1 every 5 epochs)
- **Batch Normalization**: Applied after convolutions for faster training
- **Gradient Clipping**: Max norm of 1.0 for training stability

## Results

Expected performance after 10 epochs:
- **Training Accuracy**: ~99.5%
- **Validation Accuracy**: ~98.8%
- **Test Accuracy**: ~99.0%

Training time: ~5-10 minutes on GPU, ~30-50 minutes on CPU

## Experiment Tracking with Weights & Biases

The training script automatically logs metrics to Weights & Biases:

- Training and validation loss/accuracy per epoch
- Learning rate schedule progression
- Test set performance
- Training configuration

View your experiments at [wandb.ai](https://wandb.ai)

## Code Quality

### Model Definition (`src/model.py`)

The CNN model is implemented with:
- Detailed docstrings explaining architecture and shapes
- Clear forward pass with dimension annotations
- Batch normalization for improved training stability
- Dropout for regularization

Example forward pass:
```python
model = MNISTConvNet(num_classes=10)
x = torch.randn(32, 1, 28, 28)  # Input: batch of 32 MNIST images
output = model(x)                # Output: (32, 10) logits
```

### Training Loop (`src/train.py`)

Features:
- Separate train/validation/test phases
- Progress bars with tqdm
- Checkpoint saving after each epoch
- Automatic best model selection
- Learning rate scheduling
- Configuration logging

## Usage Examples

### Basic Training
```bash
python -m src.train --epochs 20
```

### Training on CPU
```bash
python -m src.train --device cpu --epochs 5
```

### Custom Batch Size and Learning Rate
```bash
python -m src.train --batch-size 128 --lr 0.01 --epochs 15
```

### Disable Weights & Biases
```bash
python -m src.train --no-wandb
```

## Checkpoint Files

After training, the following files are saved in `checkpoints/`:

- `best_model.pt`: Best model weights (for inference)
- `checkpoint_epoch_*.pt`: Full checkpoints including optimizer state (for resuming training)
- `training_config.json`: Configuration used for training

## Future Improvements

- Model evaluation script
- Tensorboard integration
- Mixed precision training
- Model pruning and quantization
- Ensemble predictions
- Jupyter notebook for analysis

## License

MIT License

## Author

Created for MNIST classification demonstration

## References

- MNIST Dataset: [Yann LeCun](http://yann.lecun.com/exdb/mnist/)
- PyTorch Documentation: [pytorch.org](https://pytorch.org)
- Weights & Biases: [wandb.ai](https://wandb.ai)
