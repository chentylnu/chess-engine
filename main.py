import argparse
import random
from pathlib import Path
from typing import Callable

import chess
import chess.pgn

from engine import evaluate


def picker_random_move(board: chess.Board) -> chess.Move:
    return random.choice(list(board.legal_moves))


def picker_evaluated_move(board: chess.Board) -> chess.Move:
    """Choose a legal move with the best one-ply evaluation."""
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        raise ValueError("Cannot choose a move: the board has no legal moves.")

    is_white = board.turn == chess.WHITE
    best_move = legal_moves[0]
    best_score: int | None = None

    for move in legal_moves:
        board.push(move)
        try:
            score = evaluate(board)
        finally:
            board.pop()

        if best_score is None or (
            score > best_score if is_white else score < best_score
        ):
            best_move = move
            best_score = score

    return best_move


def parse_human_move(board: chess.Board, text: str) -> chess.Move:
    """Parse a legal move in SAN (e.g. Nf3) or UCI (e.g. g1f3) notation."""
    try:
        return board.parse_san(text)
    except ValueError:
        try:
            move = chess.Move.from_uci(text)
        except ValueError as error:
            raise ValueError("Enter a legal move in SAN or UCI notation.") from error

        if not board.is_legal(move):
            raise ValueError("That move is not legal in the current position.")
        return move


def print_board(board: chess.Board) -> None:
    files = chess.FILE_NAMES
    border = "  +" + "---+" * 8

    print("    " + "   ".join(files))
    print(border)
    for rank in range(7, -1, -1):
        squares = []
        for file_index in range(8):
            piece = board.piece_at(chess.square(file_index, rank))
            symbol = piece.symbol() if piece is not None else "."
            squares.append(f" {symbol} ")
        row = "|".join(squares)
        print(f"{rank + 1} |{row}| {rank + 1}")
    print(border)
    print("    " + "   ".join(files))


def play_random_game(
    white_picker: Callable[[chess.Board], chess.Move],
    black_picker: Callable[[chess.Board], chess.Move],
) -> chess.Board:
    """Play a game using the supplied move pickers."""
    board = chess.Board()
    while not board.is_game_over():
        picker = white_picker if board.turn == chess.WHITE else black_picker
        board.push(picker(board))
    return board


def play_interactive_game(
    pick_move: Callable[[chess.Board], chess.Move] = picker_evaluated_move,
) -> chess.pgn.Game:
    color_choice = ""
    while color_choice not in ("w", "white", "b", "black"):
        color_choice = input("Choose your color: white or black [w/b]: ").strip().lower()

    human_color = chess.WHITE if color_choice in ("w", "white") else chess.BLACK
    board = chess.Board()
    resigned = False

    print("Enter moves as SAN (e.g. e4, Nf3) or UCI (e.g. e2e4).")
    print("Type 'resign' or 'quit' to resign.")

    while not board.is_game_over():
        print()
        print_board(board)

        if board.turn == human_color:
            while True:
                move_text = input("Your move: ").strip()
                if move_text.lower() in ("resign", "quit"):
                    resigned = True
                    break

                try:
                    move = parse_human_move(board, move_text)
                except ValueError as error:
                    print(error)
                    continue
                break

            if resigned:
                break
            print(f"You play {board.san(move)}.")
        else:
            move = pick_move(board)
            print(f"Computer plays {board.san(move)}.")

        board.push(move)

    print()
    print_board(board)

    if resigned:
        result = "0-1" if human_color == chess.WHITE else "1-0"
        print(f"You resigned. Result: {result}")
    else:
        result = board.result()
        outcome = board.outcome()
        if outcome is not None:
            termination = outcome.termination.name.replace("_", " ").lower()
            print(f"Game over: {termination}. Result: {result}")
        else:
            print(f"Game over. Result: {result}")

    game = chess.pgn.Game.from_board(board)
    game.headers["White"] = "You" if human_color == chess.WHITE else "Computer"
    game.headers["Black"] = "Computer" if human_color == chess.WHITE else "You"
    game.headers["Result"] = result
    print("\nPGN:")
    print(game)
    return game


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play chess in the terminal.")
    parser.add_argument("--model", type=Path, help="Play against a CNN checkpoint without search")
    args = parser.parse_args()
    if args.model is None:
        play_interactive_game()
    else:
        import neural

        model = neural.load_model(args.model)
        print(f"Playing against {args.model} (CNN, no search)")
        print("Opening temperature 0.7 for 10 half-moves, then highest score.")
        play_interactive_game(
            lambda board: neural.predict_move(
                board, model, temperature=0.7 if board.ply() < 10 else 0.0
            )
        )
