"""
Utility functions.
"""

import os
import json
import pickle
import numpy as np
from pathlib import Path


def save_embeddings(embeddings, filepath):
    """
    Save embeddings to disk.
    
    Args:
        embeddings: Numpy array of embeddings
        filepath: Path to save file
    """
    np.save(filepath, embeddings)
    print(f"Embeddings saved to {filepath}")


def load_embeddings(filepath):
    """
    Load embeddings from disk.
    
    Args:
        filepath: Path to embeddings file
        
    Returns:
        Numpy array of embeddings
    """
    embeddings = np.load(filepath)
    print(f"Loaded embeddings from {filepath} with shape {embeddings.shape}")
    return embeddings


def save_model(model, filepath):
    """
    Save a trained model.
    
    Args:
        model: Trained model
        filepath: Path to save file
    """
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {filepath}")


def load_model(filepath):
    """
    Load a trained model.
    
    Args:
        filepath: Path to model file
        
    Returns:
        Loaded model
    """
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    print(f"Model loaded from {filepath}")
    return model


def ensure_dir(directory):
    """
    Create directory if it doesn't exist.
    
    Args:
        directory: Path to directory
    """
    Path(directory).mkdir(parents=True, exist_ok=True)


def save_json(data, filepath):
    """
    Save data to JSON file.
    
    Args:
        data: Data to save
        filepath: Path to save file
    """
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Data saved to {filepath}")


def load_json(filepath):
    """
    Load data from JSON file.
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        Loaded data
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    return data


if __name__ == "__main__":
    # Example usage
    test_embeddings = np.random.randn(10, 128)
    save_embeddings(test_embeddings, "test_embeddings.npy")
    loaded = load_embeddings("test_embeddings.npy")
    print(f"Loaded shape matches: {test_embeddings.shape == loaded.shape}")
