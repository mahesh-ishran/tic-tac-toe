"""
app.py - Flask Web Server for Tic-Tac-Toe

Serves the single-page web UI and provides JSON API endpoints for game play.
Game state is managed in-memory, keyed by session UUID.
The AI agent is loaded once at startup (singleton).

Routes:
    GET  /           -> Serve index.html
    POST /api/start  -> Start a new game (pick X or O)
    POST /api/move   -> Human makes a move, AI responds
    GET  /api/state  -> Get current board state

Usage:
    python app.py
    Then open http://127.0.0.1:5000 in your browser.
"""

import uuid
from flask import Flask, render_template, request, jsonify, session

from game import Board
from agent import Agent

app = Flask(__name__)
app.secret_key = 'tic-tac-toe-supervised-learning-2024'

# --- Singleton Agent (loaded once at startup) ---
agent = Agent()

# --- In-memory game store ---
# Maps session_id -> game_state dict
games = {}


def get_winning_line(board):
    """
    Return the indices of the winning line, or None.

    Args:
        board: Board instance

    Returns:
        List of 3 indices if there's a winner, None otherwise.
    """
    return board.get_winning_line()


# ========================
# Routes
# ========================

@app.route('/')
def index():
    """Serve the main game page."""
    return render_template('index.html')


@app.route('/api/start', methods=['POST'])
def start_game():
    """
    Start a new game.

    Request JSON:
        {"player": "X"}  or  {"player": "O"}

    Response JSON:
        {
            "board": [0,0,0,0,0,0,0,0,0],
            "current_player": 1,
            "human_player": 1,
            "game_over": false,
            "winner": null,
            "ai_move": null,
            "winning_line": null
        }
    """
    data = request.get_json()
    player_choice = data.get('player', 'X').upper()

    # Create a new game session
    game_id = str(uuid.uuid4())
    session['game_id'] = game_id

    board = Board()
    human_player = 1 if player_choice == 'X' else -1
    ai_player = -human_player

    game_state = {
        'board': board,
        'human_player': human_player,
        'ai_player': ai_player,
        'game_over': False,
        'winner': None,
    }

    ai_move = None
    winning_line = None

    # If human chose O, AI (X) goes first since X always starts
    if human_player == -1:
        ai_move_index = agent.select_move(board.cells, board.current_player)
        board.make_move(ai_move_index)
        ai_move = ai_move_index

        if board.is_terminal():
            game_state['game_over'] = True
            game_state['winner'] = board.check_winner()
            winning_line = get_winning_line(board)

    games[game_id] = game_state

    return jsonify({
        'board': board.cells,
        'human_player': human_player,
        'game_over': game_state['game_over'],
        'winner': game_state['winner'],
        'ai_move': ai_move,
        'winning_line': winning_line,
    })


@app.route('/api/move', methods=['POST'])
def make_move():
    """
    Human makes a move, then AI responds.

    Request JSON:
        {"cell": 4}  (index 0-8)

    Response JSON:
        {
            "board": [1,0,-1,0,1,0,0,0,-1],
            "ai_move": 5,
            "game_over": false,
            "winner": null,
            "winning_line": null
        }
    """
    game_id = session.get('game_id')
    if not game_id or game_id not in games:
        return jsonify({'error': 'No active game. Start a new game first.'}), 400

    game_state = games[game_id]
    board = game_state['board']

    if game_state['game_over']:
        return jsonify({'error': 'Game is already over.'}), 400

    data = request.get_json()
    cell = data.get('cell')

    if cell is None or not isinstance(cell, int) or cell not in board.get_legal_moves():
        return jsonify({'error': 'Invalid move.'}), 400

    # Apply human move
    board.make_move(cell)

    ai_move = None
    winning_line = None

    if board.is_terminal():
        # Human's move ended the game
        game_state['game_over'] = True
        game_state['winner'] = board.check_winner()
        winning_line = get_winning_line(board)
    else:
        # AI's turn
        ai_player = game_state['ai_player']
        ai_move_index = agent.select_move(board.cells, board.current_player)
        board.make_move(ai_move_index)
        ai_move = ai_move_index

        if board.is_terminal():
            game_state['game_over'] = True
            game_state['winner'] = board.check_winner()
            winning_line = get_winning_line(board)

    return jsonify({
        'board': board.cells,
        'ai_move': ai_move,
        'game_over': game_state['game_over'],
        'winner': game_state['winner'],
        'winning_line': winning_line,
    })


@app.route('/api/state', methods=['GET'])
def get_state():
    """
    Get the current board state (for recovery/debugging).

    Response JSON:
        {
            "board": [...],
            "human_player": 1,
            "game_over": false,
            "winner": null,
            "winning_line": null
        }
    """
    game_id = session.get('game_id')
    if not game_id or game_id not in games:
        return jsonify({'error': 'No active game.'}), 400

    game_state = games[game_id]
    board = game_state['board']

    return jsonify({
        'board': board.cells,
        'human_player': game_state['human_player'],
        'game_over': game_state['game_over'],
        'winner': game_state['winner'],
        'winning_line': get_winning_line(board) if game_state['game_over'] else None,
    })


if __name__ == '__main__':
    print("\n  Tic-Tac-Toe Web Server")
    print("  Open http://127.0.0.1:5000 in your browser\n")
    app.run(debug=True, port=5000)
