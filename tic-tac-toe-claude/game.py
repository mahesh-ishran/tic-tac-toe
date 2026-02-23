"""
game.py - Tic-Tac-Toe Board Engine

Board representation:
  - cells: list of 9 ints (1 = X, -1 = O, 0 = empty)
  - Index layout:
      0 | 1 | 2
      ---------
      3 | 4 | 5
      ---------
      6 | 7 | 8
  - X always goes first (current_player starts at 1)
"""

import copy


class Board:
    """Tic-Tac-Toe board with game state management."""

    WIN_LINES = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
        (0, 3, 6), (1, 4, 7), (2, 5, 8),  # columns
        (0, 4, 8), (2, 4, 6),              # diagonals
    ]

    SYMBOLS = {1: 'X', -1: 'O', 0: ' '}

    def __init__(self):
        self.cells = [0] * 9
        self.current_player = 1  # X always goes first

    def get_legal_moves(self):
        """Return list of cell indices that are empty."""
        return [i for i in range(9) if self.cells[i] == 0]

    def make_move(self, index):
        """
        Place the current player's mark at the given index.

        Args:
            index: Cell index (0-8)

        Returns:
            True if the move was valid and applied, False otherwise.
        """
        if index < 0 or index > 8 or self.cells[index] != 0:
            return False

        self.cells[index] = self.current_player
        self.current_player *= -1  # toggle between 1 and -1
        return True

    def check_winner(self):
        """
        Check the board state for a winner or draw.

        Returns:
            1  if X wins
            -1 if O wins
            0  if draw (board full, no winner)
            None if the game is still in progress
        """
        for a, b, c in self.WIN_LINES:
            if self.cells[a] == self.cells[b] == self.cells[c] != 0:
                return self.cells[a]

        if 0 not in self.cells:
            return 0  # draw

        return None  # game still in progress

    def is_terminal(self):
        """Return True if the game is over (win or draw)."""
        return self.check_winner() is not None

    def get_winning_line(self):
        """
        Return the indices of the winning line, or None.

        Returns:
            List of 3 indices if there's a winner, None otherwise.
        """
        for line in self.WIN_LINES:
            a, b, c = line
            if self.cells[a] == self.cells[b] == self.cells[c] != 0:
                return list(line)
        return None

    def display(self):
        """Return a string representation of the board for terminal display."""
        rows = []
        for r in range(3):
            cells = [self.SYMBOLS[self.cells[r * 3 + c]] for c in range(3)]
            rows.append(f" {cells[0]} | {cells[1]} | {cells[2]} ")
        separator = "---+---+---"
        return f"\n{separator}\n".join(rows)

    def copy(self):
        """Return a deep copy of this board."""
        new_board = Board()
        new_board.cells = copy.copy(self.cells)
        new_board.current_player = self.current_player
        return new_board

    def __repr__(self):
        return f"Board(cells={self.cells}, current_player={self.current_player})"
