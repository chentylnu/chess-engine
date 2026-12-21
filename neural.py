"""Train a PGN move-ranker and write FEN/model annotations into PGN files.

Examples:
    python neural.py cache games.pgn --out games_cache.npz --max-positions 1000000
    python neural.py train games_cache.npz --model chess_model.pt --epochs 5
    python neural.py cache validation.pgn --out validation_cache.npz
    python neural.py train games_cache.npz --validation-cache validation_cache.npz
    python neural.py train larger_cache.npz --init-model best_model.pt
    python neural.py annotate game.pgn --model chess_model.pt --output annotated.pgn
"""

import argparse
import csv
import shutil
import time
from pathlib import Path
from typing import Iterator, NamedTuple, cast

import chess
import chess.pgn
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


import pgn_cache
from pgn_cache import (
    BOARD_FEATURES, CACHE_CHUNK_SIZE, CACHE_FORMAT_VERSION, CASTLING_FEATURES,
    EN_PASSANT_FEATURE_OFFSET, PIECE_FEATURE_OFFSET, PROMOTION_INDEX,
    _canonical_square, _encode_move, encode_board_np,
    _cache_metadata, build_cache, expand_pgn_paths,
)


MOVE_EMBEDDING_SIZE = 128


def encode_board(board: chess.Board) -> torch.Tensor:
    """Encode the position from the side-to-move's perspective."""
    return torch.from_numpy(encode_board_np(board).astype(np.float32))


class MoveRanker(nn.Module):
    """Score legal moves against a shared embedding of their board position."""

    def __init__(self, dropout: float = 0.0) -> None:
        """Build the board encoder and five move embeddings in a shared scoring space."""
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("Dropout probability must be between 0 and 1.")
        # Rotated and mirrored inputs have identical shapes but different meanings.
        self.register_buffer("encoding_version", torch.tensor(CACHE_FORMAT_VERSION))
        self.board_encoder = nn.Sequential(
            nn.Conv2d(17, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.board_projection = nn.Linear(
            64 * 8 * 8,
            MOVE_EMBEDDING_SIZE,
        )
        self.dropout_layer = nn.Dropout(dropout)
        self.from_embedding = nn.Embedding(64, MOVE_EMBEDDING_SIZE)
        self.to_embedding = nn.Embedding(64, MOVE_EMBEDDING_SIZE)
        self.promotion_embedding = nn.Embedding(5, MOVE_EMBEDDING_SIZE)
        self.moving_piece_embedding = nn.Embedding(7, MOVE_EMBEDDING_SIZE)
        self.captured_piece_embedding = nn.Embedding(7, MOVE_EMBEDDING_SIZE)
        self.move_net = nn.Sequential(
            nn.ReLU(),
            nn.Linear(MOVE_EMBEDDING_SIZE, MOVE_EMBEDDING_SIZE),
        )

    def forward(
        self,
        board_features: torch.Tensor,
        from_squares: torch.Tensor,
        to_squares: torch.Tensor,
        promotions: torch.Tensor,
        moving_pieces: torch.Tensor,
        captured_pieces: torch.Tensor,
    ) -> torch.Tensor:
        """Compute one logit per candidate by taking its dot product with the board embedding.

        The result has shape (batch size, candidate count). Callers mask padded
        candidates before computing probabilities or cross-entropy.
        """
        piece_planes = board_features[:, :PIECE_FEATURE_OFFSET].reshape(
            -1, 12, 8, 8
        )
        castling_rights = board_features[
            :, PIECE_FEATURE_OFFSET:EN_PASSANT_FEATURE_OFFSET
        ].reshape(-1, CASTLING_FEATURES, 1, 1)
        castling_planes = castling_rights.expand(-1, -1, 8, 8)
        en_passant_plane = board_features[:, EN_PASSANT_FEATURE_OFFSET:].reshape(
            -1, 1, 8, 8
        )
        board_channels = torch.cat(
            (piece_planes, castling_planes, en_passant_plane),
            dim=1,
        )
        board_hidden = self.board_encoder(board_channels)
        board_hidden = self.dropout_layer(board_hidden.flatten(start_dim=1))
        board_embedding = self.board_projection(board_hidden)
        move_features = (
            self.from_embedding(from_squares)
            + self.to_embedding(to_squares)
            + self.promotion_embedding(promotions)
            + self.moving_piece_embedding(moving_pieces)
            + self.captured_piece_embedding(captured_pieces)
        )
        move_hidden = self.dropout_layer(F.relu(move_features))
        move_embeddings = cast(torch.Tensor, self.move_net[1](move_hidden))
        return cast(
            torch.Tensor,
            (move_embeddings * board_embedding.unsqueeze(1)).sum(dim=-1),
        )


def candidate_features(
    board: chess.Board,
) -> tuple[
    list[chess.Move],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Pair legal moves with a board tensor and five feature columns in move order.

    The original move objects let callers map scores back to the board even
    when Black's square coordinates were mirrored for the network.
    """
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        raise ValueError("Cannot rank moves for a position with no legal moves.")

    encoded_moves = [_encode_move(board, move) for move in legal_moves]
    move_features = torch.tensor(encoded_moves, dtype=torch.long)
    return (
        legal_moves,
        encode_board(board),
        move_features[:, 0],
        move_features[:, 1],
        move_features[:, 2],
        move_features[:, 3],
        move_features[:, 4],
    )


def _read_games(paths: list[Path]) -> Iterator[chess.pgn.Game]:
    """Stream games in file order and identify parser errors by path and game number."""
    for path in paths:
        with path.open("r", encoding="utf-8-sig") as pgn_file:
            game_number = 0
            while True:
                game = chess.pgn.read_game(pgn_file)
                if game is None:
                    break
                game_number += 1
                if game.errors:
                    details = "; ".join(str(error) for error in game.errors)
                    raise ValueError(f"{path}, game {game_number}: {details}")
                yield game


def collect_training_examples(paths: list[Path]) -> list[tuple[str, str]]:
    """Return each pre-move FEN paired with the move played in the PGN."""
    paths = expand_pgn_paths(paths)
    examples = []
    for game in _read_games(paths):
        board = game.board()
        for move in game.mainline_moves():
            if not board.is_legal(move):
                raise ValueError(f"PGN contains an illegal move: {move.uci()}")
            examples.append((board.fen(), move.uci()))
            board.push(move)

    if not examples:
        raise ValueError("No moves were found in the supplied PGN file(s).")
    return examples


def _training_batches(
    counts: np.ndarray, batch_size: int, rng: np.random.Generator, *, bucket: bool = True
) -> Iterator[np.ndarray]:
    """Randomize batch order, optionally grouping similar move counts to reduce padding."""
    order = rng.permutation(len(counts))
    if not bucket:
        for start in range(0, len(order), batch_size):
            yield order[start : start + batch_size]
        return
    batches = []
    # Pick the short batch before sorting so it doesn't always contain the
    # busiest positions, which would give them more weight per optimizer step.
    remainder = len(order) % batch_size
    if remainder:
        batches.append(order[:remainder])
        order = order[remainder:]
    if len(order):
        # Shift four-move ranges each epoch so nearby counts can mix across
        # boundaries. Stable sorting keeps the random order inside each range.
        width = 4
        buckets = (counts[order].astype(np.int32) + int(rng.integers(width))) // width
        grouped = order[np.argsort(buckets, kind="stable")]
        # Pack across bucket boundaries to avoid extra partial batches.
        batches.extend(grouped.reshape(-1, batch_size))
    for index in rng.permutation(len(batches)):
        yield batches[int(index)]


def _collate_move_batch(
    indices: np.ndarray,
    counts: np.ndarray,
    offsets: np.ndarray,
    froms: np.ndarray,
    tos: np.ndarray,
    promos: np.ndarray,
    moving_pieces: np.ndarray,
    captured_pieces: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Gather moves in the requested row order and pad each column to the widest row.

    The first array holds the legal move count for each position. The remaining
    arrays describe origins, destinations, promotions, moving pieces and captures.
    """
    batch_counts = counts[indices].astype(np.int64)
    max_moves = int(batch_counts.max())
    row_indices = np.repeat(np.arange(len(indices)), batch_counts)
    row_starts = np.repeat(
        np.cumsum(batch_counts, dtype=np.int64) - batch_counts,
        batch_counts,
    )
    move_indices = np.arange(len(row_indices)) - row_starts
    source_indices = offsets[indices[row_indices]] + move_indices
    flat_indices = row_indices * max_moves + move_indices

    def pad_moves(values: np.ndarray) -> np.ndarray:
        """Scatter one flat feature column into a zero-filled batch matrix."""
        padded = np.zeros(len(indices) * max_moves, dtype=np.int64)
        padded[flat_indices] = np.take(values, source_indices)
        return padded.reshape(len(indices), max_moves)

    return (
        batch_counts,
        pad_moves(froms),
        pad_moves(tos),
        pad_moves(promos),
        pad_moves(moving_pieces),
        pad_moves(captured_pieces),
    )


class _CacheChunk(NamedTuple):
    """Packed positions and flat move columns indexed by per-position offsets."""
    boards: np.ndarray
    froms: np.ndarray
    tos: np.ndarray
    promos: np.ndarray
    moving: np.ndarray
    captured: np.ndarray
    counts: np.ndarray
    targets: np.ndarray
    offsets: np.ndarray


def _read_bytes(cache, name: str, buffers: dict[str, np.ndarray], field: str) -> np.ndarray:
    """Reuse host storage for the six large uint8 arrays in each V3 chunk."""
    with cache.zip.open(f"{name}_{field}.npy") as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            return cache[f"{name}_{field}"]
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if dtype != np.uint8 or fortran:
            raise ValueError(f"Unexpected cache format for {name}_{field}")
        size = int(np.prod(shape))
        if field not in buffers or buffers[field].size < size:
            buffers[field] = np.empty(size, dtype=np.uint8)
        array = buffers[field][:size].reshape(shape)
        view = memoryview(array).cast("B")
        while view:
            count = stream.readinto(view[:131072])
            if not count:
                raise ValueError(f"Truncated cache array {name}_{field}")
            view = view[count:]
        return array


def _cache_chunk(cache: np.lib.npyio.NpzFile, chunk: str,
                 buffers: dict[str, np.ndarray] | None = None) -> _CacheChunk:
    """Validate a cache chunk and derive the start offset of each legal move list.

    When buffers are supplied, the returned byte arrays can be overwritten
    by the next load using those buffers.
    """
    if buffers is None:
        buffers = {}
    packed_boards, froms, tos, promos, moving_pieces, captured_pieces = (
        _read_bytes(cache, chunk, buffers, field) for field in pgn_cache._FIELDS[:6]
    )
    counts = cache[f"{chunk}_counts"]
    targets = cache[f"{chunk}_targets"]
    if (
        len(packed_boards) != len(counts)
        or len(targets) != len(counts)
        or int(counts.sum(dtype=np.uint64)) != len(froms)
        or len(froms) != len(tos)
        or len(froms) != len(promos)
        or len(froms) != len(moving_pieces)
        or len(froms) != len(captured_pieces)
        or np.any(counts == 0)
        or np.any(targets >= counts)
        or np.any(moving_pieces == 0)
        or np.any(moving_pieces > chess.KING)
        or np.any(captured_pieces > chess.KING)
    ):
        raise ValueError(f"Cache chunk {chunk} is malformed.")

    offsets = np.empty(len(counts) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, dtype=np.int64, out=offsets[1:])
    return _CacheChunk(
        packed_boards,
        froms,
        tos,
        promos,
        moving_pieces,
        captured_pieces,
        counts,
        targets,
        offsets,
    )


_Batch = tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]


def _device_batches(
    chunk: _CacheChunk, batches: list[np.ndarray], device: torch.device
) -> Iterator[_Batch]:
    """Upload compact arrays once, then gather and unpack one batch at a time."""
    if not batches:
        return

    def upload(array: np.ndarray) -> torch.Tensor:
        """Request a nonblocking transfer from NumPy storage to the target device."""
        return torch.from_numpy(array).to(device, non_blocking=True)

    boards = upload(chunk.boards)
    moves = torch.stack([upload(column) for column in chunk[1:6]])
    offsets = upload(chunk.offsets)
    targets = upload(chunk.targets.astype(np.int64))
    order = upload(np.concatenate(batches).astype(np.int64, copy=False))
    shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
    columns = torch.arange(int(chunk.counts.max()), device=device)
    uploaded = torch.cuda.Event() if device.type == "cuda" else None
    if uploaded is not None:
        uploaded.record()
    start = 0
    for batch in batches:
        # Use host metadata for shapes so we never read a CUDA scalar here.
        width = int(chunk.counts[batch].max())
        rows = order[start : start + len(batch)]
        start += len(batch)
        packed = boards[rows]
        bits = (packed.unsqueeze(-1) >> shifts) & 1
        features = bits.flatten(1)[:, :BOARD_FEATURES].float()

        begin = offsets[rows, None]
        source = begin + columns[:width]
        padding = source >= offsets[rows + 1, None]
        # Redirect padding before gathering, including beyond the last position.
        source.masked_fill_(padding, 0)
        values = moves[:, source]
        values.masked_fill_(padding.unsqueeze(0), 0)
        yield (features, *values.long().unbind(0)), targets[rows], padding
    # The next chunk reuses the same host buffers. Only wait for the uploads.
    if uploaded is not None:
        uploaded.synchronize()


def _chunk_batches(
    chunk: _CacheChunk, batches: Iterator[np.ndarray], device: torch.device
) -> Iterator[_Batch]:
    """Yield model inputs, target indices and padding masks using CUDA or CPU collation."""
    if device.type == "cuda":
        yield from _device_batches(chunk, list(batches), device)
        return

    for indices in batches:
        counts, *moves = _collate_move_batch(
            indices, chunk.counts, chunk.offsets, *chunk[1:6]
        )
        boards = np.unpackbits(chunk.boards[indices], axis=1, count=BOARD_FEATURES)
        features = torch.from_numpy(boards.astype(np.float32))
        targets = torch.from_numpy(chunk.targets[indices].astype(np.int64))
        padding = torch.arange(int(counts.max())) >= torch.from_numpy(counts)[:, None]
        yield (features, *map(torch.from_numpy, moves)), targets, padding


def evaluate_cache(
    cache_path: Path,
    model: MoveRanker,
    batch_size: int = 1024,
) -> tuple[float, float]:
    """Measure mean cross-entropy and top-1 accuracy across all cached positions.

    Accuracy is a fraction between zero and one. The model's previous training
    mode is restored after evaluation.
    """
    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    loss_total = torch.zeros((), dtype=torch.float64, device=device)
    correct = torch.zeros((), dtype=torch.int64, device=device)
    positions_seen = 0
    try:
        with np.load(cache_path, allow_pickle=False) as cache:
            total_positions, chunk_names = _cache_metadata(cache)
            with torch.inference_mode():
                buffers: dict[str, np.ndarray] = {}
                for chunk in chunk_names:
                    data = _cache_chunk(cache, chunk, buffers)
                    order = np.arange(len(data.counts))
                    batches = (
                        order[start : start + batch_size]
                        for start in range(0, len(order), batch_size)
                    )
                    for inputs, target_tensor, padded_moves in _chunk_batches(data, batches, device):
                        scores = model(*inputs)
                        scores = scores.masked_fill(
                            padded_moves, torch.finfo(scores.dtype).min
                        )
                        loss_total += F.cross_entropy(
                            scores,
                            target_tensor,
                            reduction="sum",
                        )
                        correct += (scores.argmax(dim=1) == target_tensor).sum()
                        positions_seen += len(target_tensor)
    finally:
        model.train(was_training)

    if positions_seen != total_positions:
        raise ValueError(
            f"Cache contains {total_positions} positions but yielded "
            f"{positions_seen} during evaluation."
        )
    return loss_total.item() / positions_seen, correct.item() / positions_seen


def train_from_cache(
    cache_path: Path,
    model_path: Path,
    epochs: int = 5,
    batch_size: int = 1024,
    lr: float = 0.002,
    seed: int = 42,
    validation_cache_path: Path | None = None,
    early_stopping_patience: int | None = None,
    best_model_path: Path | None = None,
    metrics_path: Path | None = None,
    init_model_path: Path | None = None,
    weight_decay: float = 0.01,
    dropout: float = 0.0,
    bucket: bool = True,
    resume_dir: Path | None = None,
    save_training_state: bool = False,
) -> MoveRanker:
    """Train the move ranker on cached positions and return its final weights in a model.

    With validation enabled, the best checkpoint tracks top-1 accuracy and
    breaks ties using lower loss. Patience counts epochs without an accuracy gain.

    Use init_model_path to start a new optimizer from saved weights. A resume
    directory continues the previous epoch count and restores optimizer state
    when available. Set save_training_state to retain that state for future runs.
    """
    if epochs < 1:
        raise ValueError("Epoch count must be at least 1.")
    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")
    if lr <= 0:
        raise ValueError("Learning rate must be greater than 0.")
    if weight_decay < 0:
        raise ValueError("Weight decay must not be negative.")
    if not 0 <= dropout < 1:
        raise ValueError("Dropout probability must be between 0 and 1.")
    if early_stopping_patience is not None and early_stopping_patience < 1:
        raise ValueError("Early-stopping patience must be at least 1.")
    if validation_cache_path is None and (
        early_stopping_patience is not None or best_model_path is not None
    ):
        raise ValueError("Early stopping and best checkpoints require validation data.")
    if validation_cache_path is not None and best_model_path is None:
        best_model_path = model_path.with_name(
            f"{model_path.stem}.best{model_path.suffix}"
        )

    input_paths = {cache_path.resolve()}
    if validation_cache_path is not None:
        if validation_cache_path.resolve() in input_paths:
            raise ValueError("The validation cache must be separate from the training cache.")
        input_paths.add(validation_cache_path.resolve())
    if init_model_path is not None:
        if init_model_path.resolve() in input_paths:
            raise ValueError("The initial model must be separate from cache files.")
        input_paths.add(init_model_path.resolve())
    output_paths: set[Path] = set()
    for output_path in (model_path, best_model_path, metrics_path):
        if output_path is None:
            continue
        resolved = output_path.resolve()
        if resolved in input_paths or resolved in output_paths:
            raise ValueError("Training input and output paths must be distinct.")
        output_paths.add(resolved)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}", flush=True)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = MoveRanker(dropout=dropout)
    if init_model_path is not None:
        initialized_model = load_model(init_model_path)
        model.load_state_dict(initialized_model.state_dict())
        print(f"Initialized weights from {init_model_path}; optimizer starts fresh.", flush=True)
    model = model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    rng = np.random.default_rng(seed)
    positions_seen_total = 0
    completed_epochs = 0
    best_validation_accuracy = -1.0
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_accuracy_improvement = 0
    if resume_dir is not None:
        if (metrics_path is None or best_model_path is None or validation_cache_path is None
                or init_model_path is not None or model_path.parent.resolve() == resume_dir.resolve()):
            raise ValueError("Resume requires validation and a new run directory.")
        with (resume_dir / "metrics.csv").open(newline="") as stream:
            history = list(csv.DictReader(stream))
        if not history:
            raise ValueError("No completed epochs to resume.")
        completed_epochs = int(history[-1]["epoch"])
        best_epoch = int(history[-1]["best_epoch"])
        if completed_epochs >= epochs:
            raise ValueError("The requested epoch limit has already been reached.")
        state_file = resume_dir / "training_state.pt"
        if state_file.exists():
            state = torch.load(state_file, map_location="cpu", weights_only=True)
            if state["epoch"] != completed_epochs:
                raise ValueError("Training state and metrics disagree on the last epoch.")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            epochs_without_accuracy_improvement = state["stale"]
            torch.set_rng_state(state["cpu_rng"])
            if device.type == "cuda" and state["cuda_rng"] is not None:
                torch.cuda.set_rng_state(state["cuda_rng"], device)
            del state
        else:
            model.load_state_dict(load_model(resume_dir / "last_checkpoint.pt").state_dict())
            epochs_without_accuracy_improvement = completed_epochs - best_epoch
            print("Legacy weights only. AdamW will start fresh.", flush=True)
        best_model_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resume_dir / "best_model.pt", best_model_path)
        best_validation_loss, best_validation_accuracy = evaluate_cache(
            validation_cache_path, load_model(best_model_path).to(device), batch_size
        )
        print(f"Continuing from epoch {completed_epochs}, best top-1 {best_validation_accuracy:.4%}")

    if resume_dir is not None and metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resume_dir / "metrics.csv", metrics_path)
    elif metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
            writer = csv.writer(metrics_file)
            writer.writerow(
                [
                    "epoch",
                    "train_batch_loss",
                    "validation_loss",
                    "validation_top1_percent",
                    "best_validation_top1_percent",
                    "best_epoch",
                    "train_seconds",
                    "learning_rate",
                    "weight_decay",
                    "dropout",
                    "board_encoder",
                ]
            )

    if validation_cache_path is not None:
        with np.load(validation_cache_path, allow_pickle=False) as validation_cache:
            _cache_metadata(validation_cache)

    with np.load(cache_path, allow_pickle=False) as cache:
        total_positions, chunk_names = _cache_metadata(cache)
        buffers: dict[str, np.ndarray] = {}
        for _ in range(completed_epochs):
            rng.permutation(len(chunk_names))

        try:
            for epoch in range(completed_epochs, epochs):
                model.train()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                epoch_started = time.perf_counter()
                loss_sum = torch.zeros((), dtype=torch.float64, device=device)
                positions_seen = 0
                batches_seen = 0
                for chunk_index in rng.permutation(len(chunk_names)):
                    chunk = chunk_names[int(chunk_index)]
                    data = _cache_chunk(cache, chunk, buffers)
                    # Keep chunk order and initial shuffles identical across trials.
                    batch_rng = np.random.default_rng([seed, epoch, int(chunk_index), 1])
                    batches = _training_batches(data.counts, batch_size, batch_rng, bucket=bucket)
                    for inputs, target_tensor, padded_moves in _chunk_batches(data, batches, device):
                        scores = model(*inputs)
                        scores = scores.masked_fill(
                            padded_moves, torch.finfo(scores.dtype).min
                        )
                        loss = F.cross_entropy(scores, target_tensor)

                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()  # type: ignore[no-untyped-call]
                        optimizer.step()

                        batch_positions = len(target_tensor)
                        # Keep the weighted sum on device without retaining the graph.
                        loss_sum.add_(loss.detach().double(), alpha=batch_positions)
                        positions_seen += batch_positions
                        positions_seen_total += batch_positions
                        batches_seen += 1
                        if batches_seen % 200 == 0:
                            # Reading the total waits for this stream before timing it.
                            progress_loss = loss_sum.item() / positions_seen
                            epoch_seconds = time.perf_counter() - epoch_started
                            print(
                                f"Epoch {epoch + 1}/{epochs}: "
                                f"{positions_seen}/{total_positions} positions, "
                                f"loss={progress_loss:.4f}, "
                                f"time={epoch_seconds:.2f}s, "
                                f"rate={positions_seen / epoch_seconds:.0f} positions/s",
                                flush=True,
                            )

                if positions_seen != total_positions:
                    raise ValueError(
                        f"Cache contains {total_positions} positions but yielded "
                        f"{positions_seen} in epoch {epoch + 1}."
                    )

                epoch_loss = loss_sum.item() / positions_seen
                epoch_seconds = time.perf_counter() - epoch_started
                model_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), model_path)
                completed_epochs = epoch + 1
                validation_summary = ""
                if validation_cache_path is not None:
                    validation_loss, validation_accuracy = evaluate_cache(
                        validation_cache_path,
                        model,
                        batch_size,
                    )
                    accuracy_improved = validation_accuracy > best_validation_accuracy
                    tie_break_improved = (
                        validation_accuracy == best_validation_accuracy
                        and validation_loss < best_validation_loss
                    )
                    if accuracy_improved or tie_break_improved:
                        if best_model_path is None:
                            raise RuntimeError("Best-model output path was not configured.")
                        best_model_path.parent.mkdir(parents=True, exist_ok=True)
                        torch.save(model.state_dict(), best_model_path)
                        best_validation_accuracy = validation_accuracy
                        best_validation_loss = validation_loss
                        best_epoch = epoch + 1
                    if accuracy_improved:
                        epochs_without_accuracy_improvement = 0
                    else:
                        epochs_without_accuracy_improvement += 1
                    validation_summary = (
                        f", validation_loss={validation_loss:.4f}, "
                        f"validation_top1={validation_accuracy:.2%}, "
                        f"best_top1={best_validation_accuracy:.2%}"
                    )
                if metrics_path is not None:
                    with metrics_path.open(
                        "a",
                        newline="",
                        encoding="utf-8",
                    ) as metrics_file:
                        writer = csv.writer(metrics_file)
                        writer.writerow(
                            [
                                epoch + 1,
                                f"{epoch_loss:.6f}",
                                (
                                    f"{validation_loss:.6f}"
                                    if validation_cache_path is not None
                                    else ""
                                ),
                                (
                                    f"{validation_accuracy * 100:.4f}"
                                    if validation_cache_path is not None
                                    else ""
                                ),
                                (
                                    f"{best_validation_accuracy * 100:.4f}"
                                    if validation_cache_path is not None
                                    else ""
                                ),
                                best_epoch if validation_cache_path is not None else "",
                                f"{epoch_seconds:.4f}",
                                lr,
                                weight_decay,
                                dropout,
                                "cnn",
                            ]
                        )
                if save_training_state:
                    state_file = model_path.with_name("training_state.pt")
                    temporary = state_file.with_suffix(".tmp")
                    torch.save({
                        "epoch": completed_epochs, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "stale": epochs_without_accuracy_improvement,
                        "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    }, temporary)
                    temporary.replace(state_file)
                print(
                    f"Epoch {epoch + 1}/{epochs}: "
                    f"{positions_seen}/{total_positions} positions, "
                    f"train_loss={epoch_loss:.4f}"
                    f"{validation_summary}, "
                    f"time={epoch_seconds:.2f}s, "
                    f"rate={positions_seen / epoch_seconds:.0f} positions/s",
                    flush=True,
                )
                print(f"Saved model to {model_path}", flush=True)
                if (
                    early_stopping_patience is not None
                    and epochs_without_accuracy_improvement
                    >= early_stopping_patience
                ):
                    print(
                        f"Early stopping after epoch {epoch + 1}: validation top-1 "
                        f"did not improve for {early_stopping_patience} epoch(s).",
                        flush=True,
                    )
                    break
        except KeyboardInterrupt:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), model_path)
            if device.type == "cuda":
                print(
                    "Peak CUDA memory: "
                    f"{torch.cuda.max_memory_allocated(device) / 1024**2:.1f} MiB "
                    "allocated, "
                    f"{torch.cuda.max_memory_reserved(device) / 1024**2:.1f} MiB "
                    "reserved",
                    flush=True,
                )
            print(
                f"\nTraining interrupted after {positions_seen_total} positions "
                f"({completed_epochs} complete epochs). Saved model to {model_path}",
                flush=True,
            )
            if best_epoch:
                print(
                    f"Best validation top-1: {best_validation_accuracy:.2%} "
                    f"at epoch {best_epoch}; checkpoint: {best_model_path}",
                    flush=True,
                )
            return model

    if device.type == "cuda":
        print(
            "Peak CUDA memory: "
            f"{torch.cuda.max_memory_allocated(device) / 1024**2:.1f} MiB "
            "allocated, "
            f"{torch.cuda.max_memory_reserved(device) / 1024**2:.1f} MiB reserved",
            flush=True,
        )
    if best_epoch:
        print(
            f"Best validation top-1: {best_validation_accuracy:.2%} "
            f"at epoch {best_epoch}; checkpoint: {best_model_path}",
            flush=True,
        )
    return model


def load_model(model_path: Path) -> MoveRanker:
    """Check architecture and encoding compatibility, then load a CPU model in evaluation mode."""
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    first_encoder_weight = state_dict.get("board_encoder.0.weight")
    if not isinstance(first_encoder_weight, torch.Tensor):
        raise ValueError(
            f"Checkpoint {model_path} is incompatible with the current model "
            "architecture; retrain the model."
        )
    if state_dict.get("encoding_version") != CACHE_FORMAT_VERSION:
        raise ValueError(
            f"Checkpoint {model_path} is incompatible with the current board "
            "encoding; retrain with vertically mirrored positions."
        )
    model = MoveRanker()
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as error:
        raise ValueError(
            f"Checkpoint {model_path} is incompatible with the current model "
            "architecture; retrain the model."
        ) from error
    model.eval()
    return model


def predict_move(
    board: chess.Board, model: MoveRanker, *, temperature: float = 0.0
) -> chess.Move:
    """Sample legal moves at positive temperature, or choose the top score at zero."""
    if temperature < 0 or not np.isfinite(temperature):
        raise ValueError("Temperature must be finite and nonnegative.")
    (
        moves,
        board_features,
        from_squares,
        to_squares,
        promotions,
        moving_pieces,
        captured_pieces,
    ) = candidate_features(board)
    with torch.inference_mode():
        scores = model(
            board_features.unsqueeze(0),
            from_squares.unsqueeze(0),
            to_squares.unsqueeze(0),
            promotions.unsqueeze(0),
            moving_pieces.unsqueeze(0),
            captured_pieces.unsqueeze(0),
        )
        if temperature > 0:
            probabilities = torch.softmax(scores[0] / temperature, dim=0)
            return moves[int(torch.multinomial(probabilities, 1).item())]
        return moves[int(scores[0].argmax().item())]


def evaluate_model(pgn_paths: list[Path], model_path: Path) -> None:
    """Print how often the top-ranked move matches the move played in the supplied games."""
    pgn_paths = expand_pgn_paths(pgn_paths)
    examples = collect_training_examples(pgn_paths)
    model = load_model(model_path)
    correct = 0

    for fen, target_uci in examples:
        board = chess.Board(fen)
        target_move = chess.Move.from_uci(target_uci)
        if predict_move(board, model) == target_move:
            correct += 1

    accuracy = correct / len(examples)
    print(
        f"Top-1 move accuracy: {correct}/{len(examples)} "
        f"({accuracy:.2%}) across {len(pgn_paths)} PGN file(s)"
    )


def _append_comment(existing: str, annotation: str) -> str:
    """Keep existing PGN commentary above the new annotation."""
    return f"{existing}\n{annotation}".strip() if existing else annotation


def annotate_game(game: chess.pgn.Game, model: MoveRanker) -> chess.pgn.Game:
    """Annotate the game in place with pre-move FENs, played moves and predictions."""
    board = game.board()
    game.comment = _append_comment(game.comment, f"Initial FEN: {board.fen()}")
    last_node: chess.pgn.GameNode = game

    for node in game.mainline():
        fen = board.fen()
        predicted_move = predict_move(board, model)
        played_san = board.san(node.move)
        predicted_san = board.san(predicted_move)
        annotation = (
            f"FEN before move: {fen}\n"
            f"Played move: {played_san}\n"
            f"Model prediction: {predicted_san}"
        )
        node.comment = _append_comment(node.comment, annotation)
        board.push(node.move)
        last_node = node

    final_fen = f"Final FEN: {board.fen()}"
    if last_node is game:
        game.comment = _append_comment(game.comment, final_fen)
    else:
        last_node.comment = _append_comment(last_node.comment, final_fen)
    return game


def annotate_pgn(input_path: Path, model_path: Path, output_path: Path) -> None:
    """Write annotated games to a separate PGN while protecting the source and checkpoint."""
    output_resolved = output_path.resolve()
    if output_resolved in (input_path.resolve(), model_path.resolve()):
        raise ValueError("The output path must not overwrite the input PGN or model.")

    model = load_model(model_path)
    games = list(_read_games([input_path]))
    if not games:
        raise ValueError(f"No games were found in {input_path}.")

    for game in games:
        annotate_game(game, model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
        for index, game in enumerate(games):
            if index:
                output_file.write("\n\n")
            output_file.write(str(game))
            output_file.write("\n")
    print(f"Annotated {len(games)} game(s) to {output_path}")


def main() -> None:
    """Dispatch the requested cache, training, evaluation or annotation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    cache_parser = commands.add_parser(
        "cache", help="parse PGNs once into a chunked .npz cache"
    )
    cache_parser.add_argument("--workers", type=int, help="PGN encoding processes (default up to 4)")
    cache_parser.add_argument("pgn", nargs="+", type=Path)
    cache_parser.add_argument("--out", type=Path, required=True)
    cache_parser.add_argument(
        "--max-positions",
        type=int,
        help="stop after caching this many positions",
    )

    train_parser = commands.add_parser("train", help="train the move ranker from cache")
    train_parser.add_argument(
        "cache",
        type=Path,
        help="chunked .npz cache built by the cache command",
    )
    train_parser.add_argument("--model", type=Path, default=Path("chess_model.pt"))
    train_parser.add_argument("--epochs", type=int, default=5)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--batch-size", type=int, default=1024)
    train_parser.add_argument("--weight-decay", type=float, default=0.01)
    train_parser.add_argument("--dropout", type=float, default=0.0)
    train_parser.add_argument(
        "--validation-cache",
        type=Path,
        help="held-out cache used to report validation loss and top-1 accuracy each epoch",
    )
    train_parser.add_argument(
        "--early-stopping-patience",
        type=int,
        help="stop after this many epochs without better validation top-1 accuracy",
    )
    train_parser.add_argument(
        "--best-model",
        type=Path,
        help="path for the best validation checkpoint",
    )
    train_parser.add_argument(
        "--metrics-csv",
        type=Path,
        help="write per-epoch training and validation metrics to CSV",
    )
    train_parser.add_argument(
        "--init-model",
        type=Path,
        help="initialize model weights from a compatible checkpoint",
    )

    annotate_parser = commands.add_parser(
        "annotate", help="write FEN and model predictions into a PGN"
    )
    annotate_parser.add_argument("pgn", type=Path, help="PGN file to annotate")
    annotate_parser.add_argument("--model", type=Path, required=True)
    annotate_parser.add_argument("--output", type=Path, required=True)

    evaluate_parser = commands.add_parser(
        "evaluate", help="measure top-1 move accuracy from PGN files"
    )
    evaluate_parser.add_argument(
        "pgn",
        nargs="+",
        type=Path,
        help="PGN file(s) or directory",
    )
    evaluate_parser.add_argument("--model", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "cache":
        build_cache(args.pgn, args.out, max_positions=args.max_positions, workers=args.workers)
    elif args.command == "train":
        train_from_cache(
            args.cache,
            args.model,
            args.epochs,
            args.batch_size,
            seed=args.seed,
            validation_cache_path=args.validation_cache,
            early_stopping_patience=args.early_stopping_patience,
            best_model_path=args.best_model,
            metrics_path=args.metrics_csv,
            init_model_path=args.init_model,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
        )
    elif args.command == "annotate":
        annotate_pgn(args.pgn, args.model, args.output)
    else:
        evaluate_model(args.pgn, args.model)


if __name__ == "__main__":
    main()
