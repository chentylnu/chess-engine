##MAIN CHESS ENGINE
import chess

PIECE_VALUES = {
    chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,
}


MATE_SCORE = 100_000


def _centrality(square: chess.Square) -> int:
    file_index = chess.square_file(square)
    rank_index = chess.square_rank(square)
    distance_from_center = abs(2 * file_index - 7) + abs(2 * rank_index - 7)
    return 7 - distance_from_center // 2


def evaluate(board: chess.Board) -> int:
    """Return a white-positive score in centipawns, including basic positional terms."""
    if board.is_checkmate():
        return -MATE_SCORE if board.turn == chess.WHITE else MATE_SCORE
    if board.is_game_over():
        return 0

    score = 0
    pieces = board.piece_map()
    pawn_files = {
        color: {
            chess.square_file(square)
            for square, piece in pieces.items()
            if piece.piece_type == chess.PAWN and piece.color == color
        }
        for color in (chess.WHITE, chess.BLACK)
    }
    non_pawn_material = sum(
        PIECE_VALUES[piece.piece_type]
        for piece in pieces.values()
        if piece.piece_type not in (chess.PAWN, chess.KING)
    )

    for square, piece in pieces.items():
        piece_type = piece.piece_type
        relative_rank = chess.square_rank(square)
        if piece.color == chess.BLACK:
            relative_rank = 7 - relative_rank

        positional_bonus = 0
        centrality = _centrality(square)
        if piece_type == chess.PAWN:
            positional_bonus = relative_rank * 8 + centrality * 2
        elif piece_type == chess.KNIGHT:
            positional_bonus = centrality * 8
        elif piece_type == chess.BISHOP:
            positional_bonus = centrality * 4
        elif piece_type == chess.ROOK:
            file_index = chess.square_file(square)
            own_pawns = pawn_files[piece.color]
            enemy_pawns = pawn_files[not piece.color]
            if file_index not in own_pawns:
                positional_bonus += 20 if file_index not in enemy_pawns else 12
            if relative_rank == 6:
                positional_bonus += 20
        elif piece_type == chess.QUEEN:
            positional_bonus = centrality * 2
        elif piece_type == chess.KING:
            positional_bonus = (
                centrality * 8 if non_pawn_material <= 1800 else -centrality * 5
            )

        value = PIECE_VALUES[piece_type] + positional_bonus
        score += value if piece.color == chess.WHITE else -value

    return score
