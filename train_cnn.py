"""Run the 5M pilot or train a fresh CNN on all non-validation games."""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

# Set these before NumPy and PyTorch initialize their native libraries.
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ.setdefault("TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT", "256")

import numpy as np

import pgn_cache


DATA = Path(__file__).resolve().parent / "data"
PILOT_SIZE = 5_000_000
FULL_CACHE = Path("D:/ACLib/chess-engine/full_cnn_v3/train_full_v3.npz")


def run(size: str, workers: int | None = None, resume: str | None = None,
        external_validation: bool = False) -> None:
    source = DATA / "train"
    held_out = source / "lichess_elite_2014-12.pgn"
    files = sorted(p for p in source.glob("*.pgn") if p != held_out)
    base = DATA / "experiments" / f"{size}_cnn_v3"
    root = base / "external_validation" if external_validation else base
    previous = root / resume if resume else None
    if previous and (previous.parent != root or not (previous / "metrics.csv").is_file()):
        raise SystemExit(f"Expected a previous run folder name in {root}")
    if external_validation:
        held_out = DATA / "validation" / "external_1000.pgn"
        validation = root / "validation_external_1000_v3.npz"
    else:
        validation = root / "validation_2014-12_v3.npz"
    train = FULL_CACHE if size == "full" else base / "train_5m_v3.npz"
    if size == "full":
        if not Path(train.anchor).is_dir():
            raise SystemExit(f"Connect the external SSD at {train.anchor} before training.")
        if not train.exists():
            # Completed parts and a partial merge already occupy some of this budget.
            work = train.with_suffix(".npz.parts")
            staged = sum(p.stat().st_size for p in work.glob("*.npz"))
            if (work / "assembled.tmp").exists():
                staged += (work / "assembled.tmp").stat().st_size
            if shutil.disk_usage(train.anchor).free + staged < 150 * 2**30:
                print("Warning: allow roughly 150 GiB for checkpoints and final cache combined.")
    print(f"Training cache: {train}", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    limit = PILOT_SIZE if size == "5m" else None
    if not validation.exists():
        pgn_cache.build_cache([held_out], validation)
    with np.load(validation, allow_pickle=False) as cache:
        pgn_cache._cache_metadata(cache)
    if not train.exists():
        pgn_cache.build_cache(files, train, max_positions=limit, workers=workers)
    with np.load(train, allow_pickle=False) as cache:
        positions, _ = pgn_cache._cache_metadata(cache)
    if limit and positions != limit:
        raise ValueError(f"Expected {limit:,} positions, found {positions:,} in {train}")

    # Wait until all CPU workers and cache buffers are gone before loading CUDA.
    import neural

    output = Path(tempfile.mkdtemp(prefix="run_", dir=root))
    print(f"Training on {positions:,} positions. Results in {output}", flush=True)
    neural.train_from_cache(
        train, output / "last_checkpoint.pt",
        epochs=30, batch_size=1024, lr=0.002, seed=42,
        validation_cache_path=validation, early_stopping_patience=3,
        best_model_path=output / "best_model.pt", metrics_path=output / "metrics.csv",
        weight_decay=0.05, dropout=0.0, bucket=True,
        resume_dir=previous, save_training_state=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("5m", "full"))
    parser.add_argument("--workers", type=int, help="PGN encoding processes (default up to 4)")
    parser.add_argument("--resume", metavar="RUN", help="continue a run in a new folder")
    parser.add_argument("--external-validation", action="store_true",
                        help="use the screened 1,000-game validation sample")
    args = parser.parse_args()
    run(args.size, args.workers, args.resume, args.external_validation)
