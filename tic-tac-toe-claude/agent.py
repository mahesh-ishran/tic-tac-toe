"""
agent.py - Inference Agent

Loads the trained TicTacToeNet model and selects moves using perspective
normalization and invalid-move masking.

The agent normalizes the board so the current player's marks are always +1,
runs a forward pass, sets occupied cell logits to -infinity, and returns
the argmax (guaranteed to be a legal move).

Falls back to random move selection if the model file is not found,
allowing the web UI to be tested before training.
"""

import os
import random
import torch

from model import TicTacToeNet


class Agent:
    """AI agent that uses the trained neural network to select moves."""

    def __init__(self, model_path=None):
        """
        Initialize the agent.

        Args:
            model_path: Path to the trained model checkpoint.
                        If None, looks for 'checkpoints/model.pt'.
                        If the file doesn't exist, falls back to random moves.
        """
        if model_path is None:
            model_path = os.path.join('checkpoints', 'model.pt')

        self.model = None
        self.using_fallback = False

        if os.path.exists(model_path):
            self.model = TicTacToeNet()
            self.model.load_state_dict(
                torch.load(model_path, map_location='cpu', weights_only=True)
            )
            self.model.eval()
            print(f"Agent loaded model from {model_path}")
        else:
            self.using_fallback = True
            print(f"Warning: Model not found at {model_path}")
            print("Agent will use random moves. Run train.py first for the trained agent.")

    def select_move(self, board_cells, current_player):
        """
        Select the best move for the current player.

        Args:
            board_cells: list of 9 ints (1=X, -1=O, 0=empty)
            current_player: 1 (X) or -1 (O)

        Returns:
            int: cell index (0-8) guaranteed to be a legal (empty) cell
        """
        legal_moves = [i for i in range(9) if board_cells[i] == 0]

        if not legal_moves:
            raise ValueError("No legal moves available")

        if self.using_fallback or self.model is None:
            return random.choice(legal_moves)

        # Normalize board to current player's perspective
        # Current player's marks -> +1, opponent's -> -1
        normalized = [cell * current_player for cell in board_cells]
        x = torch.FloatTensor(normalized).unsqueeze(0)  # shape: (1, 9)

        with torch.no_grad():
            logits = self.model(x)  # shape: (1, 9)

        # Mask invalid (occupied) moves by setting their logits to -infinity
        for i in range(9):
            if board_cells[i] != 0:
                logits[0][i] = float('-inf')

        # Select the highest-scoring valid move
        move = torch.argmax(logits, dim=1).item()
        return move


if __name__ == '__main__':
    # Quick demo
    agent = Agent()

    # Test with an empty board (should pick center = 4 if model is trained)
    empty_board = [0] * 9
    move = agent.select_move(empty_board, 1)
    print(f"\nEmpty board, playing as X: agent picks cell {move}")

    # Test with a partially filled board
    partial_board = [1, -1, 0, 0, 1, 0, 0, 0, -1]
    move = agent.select_move(partial_board, 1)
    print(f"Partial board {partial_board}, playing as X: agent picks cell {move}")
