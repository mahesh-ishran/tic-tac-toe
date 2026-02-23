"""
train.py - Training Pipeline

Loads the minimax-generated training data, trains TicTacToeNet using
CrossEntropyLoss + Adam optimizer, and saves the trained model checkpoint.

Usage:
    python train.py

Expects: data/training_data.npz (run data_generator.py first)
Outputs: checkpoints/model.pt
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from model import TicTacToeNet


def load_data(data_path='data/training_data.npz'):
    """
    Load training data from .npz file.

    Returns:
        X: FloatTensor of shape (N, 9) - normalized board states
        y: LongTensor of shape (N,) - optimal move indices
    """
    data = np.load(data_path)
    X = torch.FloatTensor(data['X'])
    y = torch.LongTensor(data['y'])
    return X, y


def split_data(X, y, val_fraction=0.15, seed=42):
    """
    Split data into training and validation sets.

    Args:
        X: input tensor
        y: label tensor
        val_fraction: fraction of data to use for validation
        seed: random seed for reproducibility

    Returns:
        X_train, X_val, y_train, y_val
    """
    torch.manual_seed(seed)
    n = len(X)
    indices = torch.randperm(n)
    val_size = int(n * val_fraction)

    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    return X[train_indices], X[val_indices], y[train_indices], y[val_indices]


def evaluate(model, data_loader):
    """
    Compute accuracy on a dataset.

    Args:
        model: TicTacToeNet model
        data_loader: DataLoader with (X, y) batches

    Returns:
        accuracy: float between 0 and 1
    """
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            logits = model(X_batch)
            predicted = torch.argmax(logits, dim=1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)

    return correct / total if total > 0 else 0.0


def train(epochs=500, batch_size=64, lr=0.001, val_fraction=0.15):
    """
    Full training pipeline.

    Args:
        epochs: number of training epochs
        batch_size: mini-batch size
        lr: learning rate for Adam
        val_fraction: fraction of data held out for validation
    """
    # Load data
    data_path = os.path.join('data', 'training_data.npz')
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        print("Run 'python data_generator.py' first to generate training data.")
        return

    print("Loading training data...")
    X, y = load_data(data_path)
    print(f"  Total samples: {len(X)}")

    # Split
    X_train, X_val, y_train, y_val = split_data(X, y, val_fraction)
    print(f"  Training samples: {len(X_train)}")
    print(f"  Validation samples: {len(X_val)}")

    # Create data loaders
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model
    model = TicTacToeNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    print(f"\nTraining for {epochs} epochs (batch_size={batch_size}, lr={lr})...")
    print("-" * 65)

    best_val_acc = 0.0

    for epoch in range(epochs):
        # Training phase
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * X_batch.size(0)
            predicted = torch.argmax(logits, dim=1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)

        train_loss = total_loss / total
        train_acc = correct / total

        # Validation phase
        val_acc = evaluate(model, val_loader)

        # Track best
        if val_acc > best_val_acc:
            best_val_acc = val_acc

        # Print progress every 10 epochs (and first/last)
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == epochs - 1:
            print(
                f"  Epoch {epoch+1:3d}/{epochs} | "
                f"Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

    print("-" * 65)
    print(f"Best validation accuracy: {best_val_acc:.4f}")

    # Save model
    os.makedirs('checkpoints', exist_ok=True)
    save_path = os.path.join('checkpoints', 'model.pt')
    torch.save(model.state_dict(), save_path)
    print(f"\nModel saved to {save_path}")

    return model


if __name__ == '__main__':
    train()
