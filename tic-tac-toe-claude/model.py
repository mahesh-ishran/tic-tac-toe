"""
model.py - TicTacToeNet Neural Network

Architecture: 9 -> 256 -> 256 -> 9 (with 10% dropout between layers)
  - Input: 9 floats (normalized board state: +1 = my mark, -1 = opponent, 0 = empty)
  - Hidden: Two layers of 256 neurons with ReLU activation + Dropout(0.1)
  - Output: 9 raw logits (one per cell, used with CrossEntropyLoss)

Total parameters: ~69K
"""

import torch
import torch.nn as nn


class TicTacToeNet(nn.Module):
    """Neural network that predicts the best move for a tic-tac-toe board state."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(9, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 9),
        )

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: FloatTensor of shape (batch_size, 9) - normalized board states

        Returns:
            FloatTensor of shape (batch_size, 9) - raw logits for each cell
        """
        return self.network(x)


if __name__ == '__main__':
    # Quick sanity check
    model = TicTacToeNet()
    print(f"Model architecture:\n{model}\n")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Test forward pass with a random input
    dummy_input = torch.randn(1, 9)
    output = model(dummy_input)
    print(f"\nInput shape:  {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output (logits): {output.detach().numpy().round(3)}")
