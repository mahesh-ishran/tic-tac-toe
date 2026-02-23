"""
data_generator.py - Generate training data using Minimax oracle

Uses minimax with alpha-beta pruning to compute the optimal move for every
reachable board state. Explores the full game tree via DFS, deduplicates
states, and applies perspective normalization (current player's marks = +1,
opponent's marks = -1).

Output: data/training_data.npz with arrays X (N x 9) and y (N,)
"""

import os
import numpy as np


def check_winner(board):
    """
    Check if there's a winner on the board.

    Args:
        board: list of 9 ints (1=X, -1=O, 0=empty)

    Returns:
        1 if X wins, -1 if O wins, None if no winner yet
    """
    win_lines = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
        (0, 3, 6), (1, 4, 7), (2, 5, 8),  # columns
        (0, 4, 8), (2, 4, 6),              # diagonals
    ]
    for a, b, c in win_lines:
        if board[a] == board[b] == board[c] != 0:
            return board[a]
    return None


def is_terminal(board):
    """Check if the game is over (win or draw)."""
    if check_winner(board) is not None:
        return True
    return 0 not in board  # draw if board is full


def get_legal_moves(board):
    """Return list of empty cell indices."""
    return [i for i in range(9) if board[i] == 0]


def minimax(board, is_maximizing, alpha, beta):
    """
    Minimax with alpha-beta pruning.

    X (player 1) is the maximizing player.
    O (player -1) is the minimizing player.

    Args:
        board: list of 9 ints
        is_maximizing: True if it's X's turn (maximizing)
        alpha: best value maximizer can guarantee
        beta: best value minimizer can guarantee

    Returns:
        Score: +1 if X wins, -1 if O wins, 0 if draw
    """
    winner = check_winner(board)
    if winner is not None:
        return winner
    if 0 not in board:
        return 0  # draw

    if is_maximizing:
        best = -float('inf')
        for move in get_legal_moves(board):
            board[move] = 1  # X plays
            score = minimax(board, False, alpha, beta)
            board[move] = 0  # undo
            best = max(best, score)
            alpha = max(alpha, score)
            if beta <= alpha:
                break
        return best
    else:
        best = float('inf')
        for move in get_legal_moves(board):
            board[move] = -1  # O plays
            score = minimax(board, True, alpha, beta)
            board[move] = 0  # undo
            best = min(best, score)
            beta = min(beta, score)
            if beta <= alpha:
                break
        return best


def get_best_move(board, player):
    """
    Find the optimal move for the given player using minimax.

    Args:
        board: list of 9 ints
        player: 1 (X) or -1 (O)

    Returns:
        Index (0-8) of the best move
    """
    is_maximizing = (player == 1)
    best_score = -float('inf') if is_maximizing else float('inf')
    best_move = None

    for move in get_legal_moves(board):
        board[move] = player
        score = minimax(board, not is_maximizing, -float('inf'), float('inf'))
        board[move] = 0  # undo

        if is_maximizing:
            if score > best_score:
                best_score = score
                best_move = move
        else:
            if score < best_score:
                best_score = score
                best_move = move

    return best_move


def generate_all_states():
    """
    Generate all reachable (board_state, optimal_move) pairs via DFS.

    Uses perspective normalization: the board is transformed so the current
    player's marks are always +1 and the opponent's are -1. This way the
    model always learns from a single perspective.

    Returns:
        seen_states: dict mapping normalized_state_tuple -> best_move_index
    """
    seen_states = {}  # normalized_state_tuple -> best_move

    def dfs(board, player):
        """Recursively explore all reachable game states."""
        if is_terminal(board):
            return

        state_key = tuple(board)

        # Avoid reprocessing the same raw state
        # (We check raw state to avoid redundant DFS, but store normalized)
        normalized = tuple(cell * player for cell in board)

        if normalized not in seen_states:
            best_move = get_best_move(board, player)
            seen_states[normalized] = best_move

        # Explore all possible moves (not just the best) to reach all states
        for move in get_legal_moves(board):
            board[move] = player
            dfs(board, -player)
            board[move] = 0  # undo

    # Start from empty board, X goes first
    board = [0] * 9
    dfs(board, 1)

    return seen_states


def generate_training_data():
    """
    Generate and save training data.

    Returns:
        X: numpy array of shape (N, 9) - normalized board states
        y: numpy array of shape (N,) - optimal move indices
    """
    print("Generating training data using minimax oracle...")
    print("Enumerating all reachable game states via DFS...")

    seen_states = generate_all_states()

    print(f"Found {len(seen_states)} unique (normalized state, move) pairs")

    # Convert to numpy arrays
    states = list(seen_states.keys())
    moves = list(seen_states.values())

    X = np.array(states, dtype=np.float32)
    y = np.array(moves, dtype=np.int64)

    # Save to disk
    os.makedirs('data', exist_ok=True)
    save_path = os.path.join('data', 'training_data.npz')
    np.savez(save_path, X=X, y=y)
    print(f"Saved training data to {save_path}")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")

    # Spot-check: empty board should pick center (index 4)
    empty_board = tuple([0] * 9)
    if empty_board in seen_states:
        print(f"\nSpot-check: empty board -> best move = {seen_states[empty_board]} (expected: 4 = center)")

    return X, y


if __name__ == '__main__':
    X, y = generate_training_data()

    # Print distribution of moves
    print("\nMove distribution:")
    for i in range(9):
        count = np.sum(y == i)
        print(f"  Cell {i}: {count} states ({count/len(y)*100:.1f}%)")
