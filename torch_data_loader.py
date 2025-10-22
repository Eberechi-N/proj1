import torch
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

def get_dataloaders(batch_size=64):
    """Load MNIST data and create PyTorch dataloaders"""
    # Load the numpy arrays we created earlier
    train = np.load('data/mnist_train.npz')
    val = np.load('data/mnist_val.npz')
    X_train, y_train = train['X'], train['y']
    X_val, y_val = val['X'], val['y']

    # Convert to PyTorch tensors and add channel dimension
    X_train = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    X_val = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_val = torch.tensor(y_val, dtype=torch.long)

    # Create dataloaders - shuffle training data but not validation
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size)
    return train_loader, val_loader