# MNIST CNN - Development Guide

## Project Structure

- **src/model.py**: CNN model definition with clear architecture documentation
- **src/dataset.py**: Data loading and preprocessing utilities
- **src/train.py**: Main training script with validation and checkpointing
- **src/utils.py**: Helper functions for model saving, loading, and metrics
- **src/inference.py**: Script for making predictions with trained models

## Setting Up Development Environment

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation Steps

```bash
# 1. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify installation
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
```

## Running Experiments

### Basic Training

```bash
python -m src.train --epochs 10
```

### Custom Configuration

```bash
python -m src.train \
    --epochs 20 \
    --batch-size 128 \
    --lr 0.01 \
    --device cuda
```

### Using the Convenience Script

```bash
# Make executable (on macOS/Linux)
chmod +x train.sh

# Run with default settings
./train.sh

# Run with custom settings
./train.sh 15 128 0.001
```

## Monitoring Training with Weights & Biases

### Setup

```bash
# Install wandb if not already installed
pip install wandb

# Login (one-time setup)
wandb login
```

### Running with Wandb

```bash
python -m src.train \
    --epochs 10 \
    --wandb-project my-mnist-project \
    --wandb-entity my-username
```

### View Results

Visit [wandb.ai](https://wandb.ai) to view training curves, compare runs, and monitor experiments.

## Model Inference

### Single Image Prediction

```bash
python src/inference.py \
    --model-path checkpoints/best_model.pt \
    --image-path path/to/image.png
```

### Batch Prediction

```bash
python src/inference.py \
    --model-path checkpoints/best_model.pt \
    --images-dir path/to/image/directory
```

## Understanding the Model Code

### Model Architecture

The model is defined in `src/model.py` with a clear, readable structure:

```
Input (1, 28, 28)
  ↓
Conv2d(1→32) → BatchNorm → ReLU → MaxPool(2×2)
  ↓
Conv2d(32→64) → BatchNorm → ReLU → MaxPool(2×2)
  ↓
Flatten
  ↓
FC(3136→128) → ReLU → Dropout → FC(128→10)
  ↓
Output (10)
```

### Key Components

- **Convolutional Layers**: Extract spatial features from images
- **Batch Normalization**: Stabilizes training and improves convergence
- **ReLU Activation**: Non-linear activation function
- **Max Pooling**: Reduces spatial dimensions while preserving important features
- **Dropout**: Regularization to prevent overfitting
- **Fully Connected Layers**: Map learned features to class probabilities

## Expected Performance

- **Validation Accuracy**: ~98-99%
- **Test Accuracy**: ~99%
- **Training Time**: 5-10 minutes per epoch on GPU, ~30 minutes on CPU

## Troubleshooting

### Out of Memory Error
Reduce batch size:
```bash
python -m src.train --batch-size 32
```

### Slow Training
- Use GPU if available (automatic with `--device auto`)
- Increase batch size for faster iterations
- Reduce learning rate if training is unstable

### Model Not Converging
- Try smaller learning rate: `--lr 0.0001`
- Train for more epochs: `--epochs 20`
- Check data loading with debug prints

## Contributing

When making changes:

1. Keep code readable with clear variable names and docstrings
2. Test changes with small training runs
3. Validate improvements on both validation and test sets
4. Update documentation if adding new features

## References

- PyTorch Documentation: https://pytorch.org/docs/
- MNIST Dataset: http://yann.lecun.com/exdb/mnist/
- Batch Normalization: https://arxiv.org/abs/1502.03167
- Model Checkpointing: https://pytorch.org/docs/stable/checkpoint.html
