import chess, chess.svg, webbrowser, tempfile, os

def show_window(board : chess.Board, move : chess.Move | None) -> None:
    """Shows chess board with next thought engine move"""
    arrows = []
    if move is not None:
        arrows = [chess.svg.Arrow(move.from_square, move.to_square, color="#15781B")]
    svg = chess.svg.board(board, size=400, arrows=arrows,
                          check=board.king(board.turn) if board.is_check() else None)
    html = f"<html><body style='display:flex;justify-content:center'>{svg}</body></html>"
    path = os.path.join(tempfile.gettempdir(), "board.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    webbrowser.open("file://" + path)

show_window(chess.Board(), None)
