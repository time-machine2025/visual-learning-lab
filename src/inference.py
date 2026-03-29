"""
Inference script for using trained MNIST model on single images or batches.

Usage:
    python src/inference.py --model-path checkpoints/best_model.pt --image-path path/to/image.png
"""

import argparse
import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
import numpy as np

from src.model import create_model
from src.dataset import get_data_transforms


def load_model_for_inference(model_path: str, device: torch.device):
    """
    Load trained model for inference.
    
    Args:
        model_path: Path to saved model weights
        device: Device to load model on
    
    Returns:
        Model in eval mode
    """
    model = create_model(device, num_classes=10)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_single_image(
    model: torch.nn.Module,
    image_path: str,
    device: torch.device
) -> tuple:
    """
    Make prediction on a single image.
    
    Args:
        model: Trained model
        image_path: Path to image file
        device: Device to run inference on
    
    Returns:
        Tuple of (predicted_class, probabilities)
    """
    # Load and preprocess image
    _, test_transforms = get_data_transforms()
    
    image = Image.open(image_path).convert('L')  # Convert to grayscale
    image_tensor = test_transforms(image).unsqueeze(0).to(device)
    
    # Make prediction
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = F.softmax(output, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0, predicted_class].item()
    
    return predicted_class, probabilities[0].cpu().numpy()


def predict_batch(
    model: torch.nn.Module,
    images_dir: str,
    device: torch.device,
    file_pattern: str = "*.png"
) -> list:
    """
    Make predictions on multiple images in a directory.
    
    Args:
        model: Trained model
        images_dir: Directory containing images
        device: Device to run inference on
        file_pattern: File pattern for images (default: *.png)
    
    Returns:
        List of (image_path, predicted_class, confidence) tuples
    """
    results = []
    images_path = Path(images_dir)
    
    _, test_transforms = get_data_transforms()
    
    for image_path in images_path.glob(file_pattern):
        try:
            image = Image.open(image_path).convert('L')
            image_tensor = test_transforms(image).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(image_tensor)
                probabilities = F.softmax(output, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, predicted_class].item()
            
            results.append((str(image_path), predicted_class, confidence))
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inference with trained MNIST CNN model"
    )
    parser.add_argument(
        '--model-path',
        type=str,
        required=True,
        help='Path to trained model weights'
    )
    parser.add_argument(
        '--image-path',
        type=str,
        help='Path to single image for prediction'
    )
    parser.add_argument(
        '--images-dir',
        type=str,
        help='Directory containing multiple images for batch prediction'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cuda', 'cpu'],
        help='Device to use'
    )
    
    args = parser.parse_args()
    
    # Setup device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {args.model_path}...")
    model = load_model_for_inference(args.model_path, device)
    print("Model loaded successfully!")
    
    # Single image prediction
    if args.image_path:
        print(f"\nPredicting on {args.image_path}...")
        predicted_class, probabilities = predict_single_image(
            model, args.image_path, device
        )
        print(f"Predicted class: {predicted_class}")
        print(f"Confidence: {probabilities[predicted_class]:.4f}")
        print("\nProbabilities for each class:")
        for i, prob in enumerate(probabilities):
            print(f"  Class {i}: {prob:.4f}")
    
    # Batch prediction
    if args.images_dir:
        print(f"\nPredicting on images in {args.images_dir}...")
        results = predict_batch(model, args.images_dir, device)
        print(f"Processed {len(results)} images")
        for image_path, pred_class, confidence in results:
            print(f"  {Path(image_path).name}: Class {pred_class} (confidence: {confidence:.4f})")
