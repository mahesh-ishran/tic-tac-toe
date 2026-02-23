/**
 * game.js - Frontend Logic for Tic-Tac-Toe
 *
 * Handles:
 *   - Game initialization (side selection)
 *   - Cell click handling with optimistic rendering
 *   - AJAX communication with Flask backend
 *   - Board rendering and animations
 *   - Result display and game reset
 */

// ========================
// State Variables
// ========================
let humanPlayer = null;   // 1 (X) or -1 (O)
let isMyTurn = false;     // prevents clicks during AI turn
let gameOver = false;

// ========================
// Core Game Functions
// ========================

/**
 * Start a new game with the chosen side.
 * @param {string} choice - 'X' or 'O'
 */
async function startGame(choice) {
    humanPlayer = choice === 'X' ? 1 : -1;

    try {
        const response = await fetch('/api/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ player: choice }),
        });
        const data = await response.json();

        if (data.error) {
            console.error('Start game error:', data.error);
            return;
        }

        // Switch screens
        document.getElementById('choose-screen').classList.remove('active');
        document.getElementById('game-screen').classList.add('active');

        gameOver = data.game_over;

        // Render the board (may have AI's first move if human is O)
        renderBoard(data.board);

        // If AI moved first, animate that move
        if (data.ai_move !== null) {
            await delay(200);
            animateCell(data.ai_move);
        }

        if (!gameOver) {
            isMyTurn = true;
            setStatus('Your turn');
        }
    } catch (err) {
        console.error('Network error:', err);
        setStatus('Connection error. Please refresh.');
    }
}

/**
 * Handle a cell click by the human player.
 * @param {number} index - Cell index (0-8)
 */
async function handleCellClick(index) {
    if (!isMyTurn || gameOver) return;

    // Check cell is empty visually
    const cell = document.querySelector(`.cell[data-index="${index}"]`);
    if (cell.classList.contains('taken')) return;

    isMyTurn = false;

    // Optimistic render: show human's move immediately
    placeMarker(index, humanPlayer);
    animateCell(index);

    setStatus('AI thinking...', true);

    try {
        const response = await fetch('/api/move', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ cell: index }),
        });
        const data = await response.json();

        if (data.error) {
            console.error('Move error:', data.error);
            setStatus(data.error);
            isMyTurn = true;
            return;
        }

        // Render full board state from server (source of truth)
        renderBoard(data.board);

        // Animate AI's move with a brief delay for visual feedback
        if (data.ai_move !== null) {
            await delay(350);
            placeMarker(data.ai_move, -humanPlayer);
            animateCell(data.ai_move);
        }

        if (data.game_over) {
            gameOver = true;
            if (data.winning_line) {
                await delay(200);
                highlightWinningLine(data.winning_line);
            }
            await delay(700);
            showResult(data.winner);
        } else {
            isMyTurn = true;
            setStatus('Your turn');
        }
    } catch (err) {
        console.error('Network error:', err);
        setStatus('Connection error. Please refresh.');
        isMyTurn = true;
    }
}

// ========================
// Rendering Functions
// ========================

/**
 * Render the full board from the server's cells array.
 * @param {number[]} cells - Array of 9 ints (1=X, -1=O, 0=empty)
 */
function renderBoard(cells) {
    cells.forEach((val, i) => {
        const cell = document.querySelector(`.cell[data-index="${i}"]`);
        cell.textContent = '';
        cell.className = 'cell';  // reset all classes

        if (val === 1) {
            cell.textContent = 'X';
            cell.classList.add('x-mark', 'taken');
        } else if (val === -1) {
            cell.textContent = 'O';
            cell.classList.add('o-mark', 'taken');
        }
    });
}

/**
 * Place a single marker on the board (for optimistic rendering or AI move).
 * @param {number} index - Cell index (0-8)
 * @param {number} player - 1 (X) or -1 (O)
 */
function placeMarker(index, player) {
    const cell = document.querySelector(`.cell[data-index="${index}"]`);
    cell.textContent = player === 1 ? 'X' : 'O';
    cell.classList.add(player === 1 ? 'x-mark' : 'o-mark', 'taken');
}

/**
 * Trigger the pop-in animation on a cell.
 * @param {number} index - Cell index (0-8)
 */
function animateCell(index) {
    const cell = document.querySelector(`.cell[data-index="${index}"]`);
    cell.classList.remove('animate');
    // Force reflow to restart animation
    void cell.offsetWidth;
    cell.classList.add('animate');
}

/**
 * Highlight the three winning cells.
 * @param {number[]} line - Array of 3 cell indices
 */
function highlightWinningLine(line) {
    line.forEach(i => {
        const cell = document.querySelector(`.cell[data-index="${i}"]`);
        cell.classList.add('winner-cell');
    });
}

// ========================
// Result & Status
// ========================

/**
 * Show the result overlay with the game outcome.
 * @param {number|null} winner - 1 (X), -1 (O), 0 (draw), or null
 */
function showResult(winner) {
    const overlay = document.getElementById('result-overlay');
    const resultText = document.getElementById('result-text');
    const resultIcon = document.getElementById('result-icon');

    // Remove any previous result classes
    resultText.classList.remove('win', 'lose', 'draw');

    if (winner === 0 || winner === null) {
        resultText.textContent = "It's a Draw!";
        resultText.classList.add('draw');
        resultIcon.textContent = '\u{1F91D}';  // handshake
    } else if (winner === humanPlayer) {
        resultText.textContent = 'You Win!';
        resultText.classList.add('win');
        resultIcon.textContent = '\u{1F389}';  // party popper
    } else {
        resultText.textContent = 'AI Wins!';
        resultText.classList.add('lose');
        resultIcon.textContent = '\u{1F916}';  // robot
    }

    overlay.classList.add('active');
}

/**
 * Update the status bar text.
 * @param {string} text - Status message
 * @param {boolean} thinking - Whether to show the "thinking" animation
 */
function setStatus(text, thinking = false) {
    const bar = document.getElementById('status-bar');
    bar.textContent = text;
    bar.classList.toggle('thinking', thinking);
}

// ========================
// Game Reset
// ========================

/**
 * Reset the game and return to the choose screen.
 */
function resetGame() {
    gameOver = false;
    isMyTurn = false;
    humanPlayer = null;

    // Clear the board cells
    document.querySelectorAll('.cell').forEach(cell => {
        cell.textContent = '';
        cell.className = 'cell';
    });

    // Hide game screen and overlay, show choose screen
    document.getElementById('game-screen').classList.remove('active');
    document.getElementById('result-overlay').classList.remove('active');
    document.getElementById('choose-screen').classList.add('active');
}

// ========================
// Utility
// ========================

/**
 * Promise-based delay.
 * @param {number} ms - Milliseconds to wait
 */
function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}
