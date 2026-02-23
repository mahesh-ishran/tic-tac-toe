"""
evaluate.py - Model Validation

Tests the trained agent against:
  1. Random player (1000 games) - expect 0 losses
  2. Minimax oracle (100 games) - expect all draws

Usage:
    python evaluate.py
"""

import random
from game import Board
from agent import Agent
from data_generator import get_best_move


def play_game(agent_player, opponent_type='random', agent=None):
    """
    Play a single game between the agent and an opponent.

    Args:
        agent_player: 1 (X) or -1 (O) - which side the agent plays
        opponent_type: 'random' or 'minimax'
        agent: Agent instance

    Returns:
        winner: 1 (X wins), -1 (O wins), or 0 (draw)
    """
    board = Board()

    while not board.is_terminal():
        if board.current_player == agent_player:
            # Agent's turn
            move = agent.select_move(board.cells, board.current_player)
        else:
            # Opponent's turn
            if opponent_type == 'random':
                legal = board.get_legal_moves()
                move = random.choice(legal)
            elif opponent_type == 'minimax':
                move = get_best_move(board.cells[:], board.current_player)
            else:
                raise ValueError(f"Unknown opponent type: {opponent_type}")

        board.make_move(move)

    return board.check_winner()


def evaluate_vs_opponent(agent, opponent_type, num_games=1000):
    """
    Evaluate the agent against an opponent over many games.

    Plays half the games as X (going first) and half as O (going second).

    Args:
        agent: Agent instance
        opponent_type: 'random' or 'minimax'
        num_games: total number of games to play

    Returns:
        dict with keys: wins, losses, draws, total
    """
    results = {'wins': 0, 'losses': 0, 'draws': 0, 'total': num_games}

    half = num_games // 2

    for i in range(num_games):
        # Alternate: first half as X, second half as O
        agent_player = 1 if i < half else -1
        winner = play_game(agent_player, opponent_type, agent)

        if winner == agent_player:
            results['wins'] += 1
        elif winner == 0:
            results['draws'] += 1
        else:
            results['losses'] += 1

    return results


def main():
    print("=" * 55)
    print("  Tic-Tac-Toe Agent Evaluation")
    print("=" * 55)

    agent = Agent()

    if agent.using_fallback:
        print("\nWarning: Using random fallback agent (model not trained).")
        print("Results will reflect random play, not the trained model.\n")

    # Evaluate vs random player
    print("\n--- Evaluation vs Random Player (1000 games) ---")
    results = evaluate_vs_opponent(agent, 'random', num_games=1000)
    print(f"  Wins:   {results['wins']:4d}  ({results['wins']/results['total']*100:.1f}%)")
    print(f"  Draws:  {results['draws']:4d}  ({results['draws']/results['total']*100:.1f}%)")
    print(f"  Losses: {results['losses']:4d}  ({results['losses']/results['total']*100:.1f}%)")

    if results['losses'] == 0:
        print("  >> PASSED: Agent never lost to random player!")
    else:
        print(f"  >> WARNING: Agent lost {results['losses']} games to random player.")

    # Evaluate vs minimax
    print("\n--- Evaluation vs Minimax Oracle (100 games) ---")
    results = evaluate_vs_opponent(agent, 'minimax', num_games=100)
    print(f"  Wins:   {results['wins']:4d}  ({results['wins']/results['total']*100:.1f}%)")
    print(f"  Draws:  {results['draws']:4d}  ({results['draws']/results['total']*100:.1f}%)")
    print(f"  Losses: {results['losses']:4d}  ({results['losses']/results['total']*100:.1f}%)")

    if results['losses'] == 0:
        print("  >> PASSED: Agent never lost to minimax!")
    else:
        print(f"  >> WARNING: Agent lost {results['losses']} games to minimax.")

    if results['losses'] == 0 and results['wins'] == 0:
        print("  >> All draws (expected for perfect play from both sides)")

    print("\n" + "=" * 55)


if __name__ == '__main__':
    main()
