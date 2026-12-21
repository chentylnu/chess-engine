"""CPU-only process pool for PGN encoding. Windows workers must not load CUDA."""
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Iterator, NamedTuple, cast

import chess
import chess.pgn
import numpy as np


BOARD_FEATURES = 12 * 64 + 4 + 64
CACHE_FORMAT_VERSION = 3
CACHE_CHUNK_SIZE = 20000
PIECE_FEATURE_OFFSET = 12 * 64
CASTLING_FEATURES = 4
EN_PASSANT_FEATURE_OFFSET = PIECE_FEATURE_OFFSET + CASTLING_FEATURES

PROMOTION_INDEX = {
    None: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
}


def encode_board_np(board: chess.Board) -> np.ndarray:
    """Encode own/opponent piece planes in a side-to-move canonical frame."""
    features = np.zeros(BOARD_FEATURES, dtype=np.uint8)
    flip_board = board.turn == chess.BLACK
    for square, piece in board.piece_map().items():
        square = _canonical_square(square, flip_board)
        color_offset = 0 if piece.color == board.turn else 6
        features[(color_offset + piece.piece_type - 1) * 64 + square] = 1

    own_kingside = board.has_kingside_castling_rights(board.turn)
    own_queenside = board.has_queenside_castling_rights(board.turn)
    opponent = not board.turn
    opponent_kingside = board.has_kingside_castling_rights(opponent)
    opponent_queenside = board.has_queenside_castling_rights(opponent)
    features[PIECE_FEATURE_OFFSET : PIECE_FEATURE_OFFSET + CASTLING_FEATURES] = (
        own_kingside,
        own_queenside,
        opponent_kingside,
        opponent_queenside,
    )
    if board.ep_square is not None:
        ep_square = _canonical_square(board.ep_square, flip_board)
        features[EN_PASSANT_FEATURE_OFFSET + ep_square] = 1
    return features


def _canonical_square(square: chess.Square, flip_board: bool) -> chess.Square:
    return chess.square_mirror(square) if flip_board else square


def _encode_move(
    board: chess.Board,
    move: chess.Move,
) -> tuple[int, int, int, int, int]:
    moving_piece = board.piece_type_at(move.from_square)
    if moving_piece is None:
        raise ValueError(f"Move has no moving piece at {move.from_square}.")
    captured_piece = board.piece_type_at(move.to_square)
    if board.is_en_passant(move):
        captured_piece = chess.PAWN
    flip_board = board.turn == chess.BLACK
    return (
        _canonical_square(move.from_square, flip_board),
        _canonical_square(move.to_square, flip_board),
        PROMOTION_INDEX[move.promotion],
        moving_piece,
        captured_piece or 0,
    )


_BLOCK_GAMES = 512
_FIELDS = ("boards", "froms", "tos", "promos", "moving", "captured", "counts", "targets")


class _Block(NamedTuple):
    path: Path
    offset: int
    games: int
    part: Path


def _game_blocks(paths: list[Path], work: Path) -> Iterator[_Block]:
    """Find PGN boundaries without replaying moves, even for multi-line games."""
    for index, path in enumerate(paths):
        with path.open(encoding="utf-8-sig") as stream:
            while True:
                offset = stream.tell()
                games = 0
                while games < _BLOCK_GAMES and chess.pgn.skip_game(stream):
                    games += 1
                if not games:
                    break
                yield _Block(path, offset, games, work / f"{index}-{offset}.npz")


def _encode_block(block: _Block, limit: int | None) -> int:
    """Worker entry point. Publish only complete, independently readable parts."""
    boards = []
    columns = [bytearray() for _ in range(5)]
    counts, targets = [], []
    with block.path.open(encoding="utf-8-sig") as stream:
        stream.seek(block.offset)
        for _ in range(block.games):
            game = chess.pgn.read_game(stream)
            if game is None or game.errors:
                raise ValueError(f"Invalid game in {block.path} near offset {block.offset}: {game and game.errors}")
            board = game.board()
            for move in game.mainline_moves():
                legal = list(board.legal_moves)
                targets.append(legal.index(move))
                counts.append(len(legal))
                boards.append(np.packbits(encode_board_np(board)))
                for candidate in legal:
                    for column, value in zip(columns, _encode_move(board, candidate)):
                        column.append(value)
                if len(counts) == limit:
                    break
                board.push(move)
            if len(counts) == limit:
                break

    arrays = [
        np.asarray(boards, dtype=np.uint8).reshape(-1, (BOARD_FEATURES + 7) // 8),
        *(np.frombuffer(column, dtype=np.uint8) for column in columns),
        np.asarray(counts, dtype=np.uint16),
        np.asarray(targets, dtype=np.uint16),
    ]
    temp = block.part.with_suffix(".tmp")
    with temp.open("wb") as output:
        np.savez_compressed(output, **dict(zip(_FIELDS, arrays)))
    temp.replace(block.part)
    return len(counts)


def _prepare_parts(
    blocks: Iterator[_Block], workers: int, limit: int | None
) -> tuple[list[Path], int]:
    # Bound speculative work and consume in source order regardless of completion order.
    pending: deque[tuple[_Block, Future[int] | None]] = deque()
    parts = []
    total = 0
    reused = 0
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        while limit is None or total < limit:
            while len(pending) < (workers * 2 if pool else 1):
                block = next(blocks, None)
                if block is None:
                    break
                future = None
                if pool and not block.part.exists():
                    remaining = None if limit is None else limit - total
                    future = pool.submit(_encode_block, block, remaining)
                pending.append((block, future))
            if not pending:
                break
            block, future = pending.popleft()
            if future is not None:
                count = future.result()
            elif block.part.exists():
                with np.load(block.part, allow_pickle=False) as saved:
                    count = len(saved["counts"])
                reused += count
            else:
                count = _encode_block(block, None if limit is None else limit - total)
            total += count
            parts.append(block.part)
            if len(parts) % 10 == 0 or len(parts) == 1:
                print(f"  {total:,} positions ready ({reused:,} reused)", file=sys.stderr, flush=True)
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    return parts, min(total, limit) if limit else total


def expand_pgn_paths(paths: list[Path]) -> list[Path]:
    """Resolve PGN files and directories to a sorted list of PGN files."""
    resolved_paths: list[Path] = []
    for path in paths:
        if path.is_dir():
            resolved_paths.extend(sorted(path.glob("*.pgn")))
        elif path.is_file():
            if path.suffix.lower() != ".pgn":
                raise ValueError(f"Training input must be a PGN file or directory: {path}")
            resolved_paths.append(path)
        else:
            raise ValueError(f"PGN input does not exist: {path}")

    unique_paths = list(dict.fromkeys(path.resolve() for path in resolved_paths))
    if not unique_paths:
        raise ValueError("No .pgn files were found in the supplied input(s).")
    return [Path(path) for path in unique_paths]


def _write_npz_array(
    archive: zipfile.ZipFile, name: str, values: np.ndarray
) -> None:
    with archive.open(f"{name}.npy", "w", force_zip64=True) as entry:
        np.lib.format.write_array(entry, values, allow_pickle=False)


def _assemble_cache(
    parts: list[Path], archive: zipfile.ZipFile, total: int, chunk_size: int
) -> None:
    """Restore exact chunk boundaries, even when a chunk spans multiple PGNs."""
    buffers: list[list[np.ndarray]] = [[] for _ in _FIELDS]
    filled = written = index = 0
    for path in parts:
        with np.load(path, allow_pickle=False) as saved:
            arrays = [saved[key] for key in _FIELDS]
        counts = arrays[-2]
        row = move = 0
        while row < len(counts) and written < total:
            take = min(chunk_size - filled, len(counts) - row, total - written)
            rows = slice(row, row + take)
            moves = int(counts[rows].sum())
            for i, array in enumerate(arrays):
                selection = slice(move, move + moves) if 1 <= i <= 5 else rows
                buffers[i].append(array[selection])
            row += take
            move += moves
            written += take
            filled += take
            if filled == chunk_size or written == total:
                for key, pieces in zip(_FIELDS, buffers):
                    _write_npz_array(archive, f"chunk_{index:05d}_{key}", np.concatenate(pieces))
                    pieces.clear()
                index += 1
                filled = 0
                if index % 100 == 0:
                    print(f"  Assembled {written:,}/{total:,} positions", flush=True)
    if written != total:
        raise ValueError("Incomplete cache parts")
    metadata = np.array([CACHE_FORMAT_VERSION, BOARD_FEATURES, total, chunk_size], dtype=np.int64)
    _write_npz_array(archive, "metadata", metadata)


def _build_parts(
    paths: list[Path], out_path: Path, chunk_size: int, limit: int | None,
    compress: bool, workers: int,
) -> int:
    work = out_path.with_suffix(".npz.parts")
    work.mkdir(exist_ok=True)
    manifest = work / "sources.json"
    settings = json.dumps({
        "version": CACHE_FORMAT_VERSION, "features": BOARD_FEATURES,
        "games": _BLOCK_GAMES, "limit": limit,
        "sources": [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths],
    }, indent=2)
    if manifest.exists():
        if manifest.read_text(encoding="utf-8") != settings:
            raise ValueError(f"Cache inputs changed. Move {work} aside before restarting.")
    else:
        if any(work.glob("*.npz")):
            raise ValueError(f"Missing checkpoint manifest in {work}")
        temp = work / "sources.tmp"
        temp.write_text(settings, encoding="utf-8")
        temp.replace(manifest)

    print(f"Preparing cache with {workers} worker(s). Checkpoints: {work}", flush=True)
    if workers == 1:
        blocks = _game_blocks(paths, work)
        parts, total = _prepare_parts(blocks, workers, limit)
    else:
        # Spawn from a CPU-only module to avoid reloading PyTorch in every worker.
        job = json.dumps([[str(p) for p in paths], str(work), workers, limit])
        result = subprocess.run(
            [sys.executable, __file__], input=job, text=True,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            stdout=subprocess.PIPE, check=True,
        )
        names, total = json.loads(result.stdout)
        parts = [work / name for name in names]
    if not total:
        raise ValueError("No moves were found in the supplied PGN file(s).")
    print(f"Assembling {total:,} positions into {out_path}", flush=True)
    temp = work / "assembled.tmp"
    with zipfile.ZipFile(
        temp, "w", compression=zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED,
        compresslevel=1 if compress else None,
    ) as archive:
        _assemble_cache(parts, archive, total, chunk_size)
    temp.replace(out_path)
    # Include speculative parts beyond a position limit. Leave unrelated files alone.
    for part in work.iterdir():
        if re.fullmatch(r"[0-9]+-[0-9]+\.(npz|tmp)", part.name):
            part.unlink()
    manifest.unlink()
    if not any(work.iterdir()):
        work.rmdir()
    return total


def build_cache(
    pgn_paths: list[Path],
    out_path: Path,
    chunk_size: int = CACHE_CHUNK_SIZE,
    max_positions: int | None = None,
    *,
    compress: bool = False,
    workers: int | None = None,
) -> int:
    """Resume matching game blocks and publish the final NPZ only after assembly."""
    if chunk_size < 1:
        raise ValueError("Cache chunk size must be at least 1.")
    if max_positions is not None and max_positions < 1:
        raise ValueError("Maximum position count must be at least 1.")
    if out_path.suffix.lower() != ".npz":
        raise ValueError("Cache output must use the .npz extension.")

    pgn_paths = expand_pgn_paths(pgn_paths)
    output_resolved = out_path.resolve()
    if any(path.resolve() == output_resolved for path in pgn_paths):
        raise ValueError("The cache output must not overwrite a training PGN.")

    build_started = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if workers is None:
        small = (max_positions is not None and max_positions <= chunk_size) or (
            sum(p.stat().st_size for p in pgn_paths) < 1_000_000
        )
        workers = 1 if small else min(4, os.cpu_count() or 1)
    if workers < 1:
        raise ValueError("Workers must be at least 1.")
    while True:
        try:
            total_positions = _build_parts(
                pgn_paths, out_path, chunk_size, max_positions, compress, workers
            )
            break
        except subprocess.CalledProcessError as error:
            if error.returncode != 75 or workers == 1:
                raise
        except MemoryError:
            if workers == 1:
                raise
        workers = max(1, workers // 2)
        print(f"Memory or worker failure. Retrying with {workers} worker(s).", flush=True)
    chunk_index = (total_positions + chunk_size - 1) // chunk_size
    elapsed = time.perf_counter() - build_started
    print(
        f"Cached {total_positions} positions in {chunk_index} chunk(s) to "
        f"{out_path} in {elapsed:.2f}s "
        f"({total_positions / elapsed:.0f} positions/s)",
        flush=True,
    )
    return total_positions


def _cache_metadata(
    cache: np.lib.npyio.NpzFile,
) -> tuple[int, list[str]]:
    if "metadata" not in cache.files:
        raise ValueError("Cache is missing metadata; rebuild it with the cache command.")
    metadata = cast(np.ndarray, cache["metadata"])
    if (
        metadata.shape != (4,)
        or int(metadata[0]) != CACHE_FORMAT_VERSION
        or int(metadata[1]) != BOARD_FEATURES
    ):
        raise ValueError("Cache format or board feature version is incompatible.")

    total_positions = int(metadata[2])
    chunk_names = sorted(
        {
            name.rsplit("_", 1)[0]
            for name in cache.files
            if name.endswith("_counts")
        }
    )
    if total_positions < 1 or not chunk_names:
        raise ValueError("Cache contains no training positions.")
    return total_positions, chunk_names


if __name__ == "__main__":
    # A separate entry point keeps Windows spawn from importing the trainer.
    paths, work, workers, limit = json.load(sys.stdin)
    try:
        parts, total = _prepare_parts(_game_blocks(list(map(Path, paths)), Path(work)), workers, limit)
    except (MemoryError, BrokenProcessPool):
        sys.exit(75)
    json.dump([[p.name for p in parts], total], sys.stdout)
