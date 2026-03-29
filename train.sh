#!/bin/bash
# Quick training script for MNIST CNN

set -e

echo "========================================="
echo "MNIST CNN Training Script"
echo "========================================="

# Check if Python virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt > /dev/null 2>&1

# Parse command line arguments
EPOCHS=${1:-10}
BATCH_SIZE=${2:-64}
LR=${3:-0.001}

echo ""
echo "Training Configuration:"
echo "  Epochs: $EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Learning Rate: $LR"
echo ""

# Run training
python -m src.train \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --device auto

echo ""
echo "Training completed!"
echo "Checkpoints saved to './checkpoints/'"
echo "Best model saved to './checkpoints/best_model.pt'"
