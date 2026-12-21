"""Extract small, reproducible evaluation sets from the external Lichess PGNs."""
import argparse
import io
import mmap
import random
import re
from pathlib import Path

import chess.pgn

DATA = Path(__file__).resolve().parent / "data"
SOURCES = {
    "validation": Path("D:/Pgn2017/Pgn2017"),
    "test": Path("D:/Pgn2018/Pgn2018"),
}
PAIR = re.compile(rb'\[White "([^"]+)"\]\r?\n\[Black "([^"]+)"\]')


def candidates(path, count):
    # Sample across the archive without loading it or decoding partial games.
    rng = random.Random(42)
    with path.open("rb") as stream:
        for offset in sorted(rng.sample(range(path.stat().st_size), count)):
            stream.seek(offset)
            stream.readline()
            for line in stream:
                if line.startswith(b"[Event "):
                    break
            else:
                continue
            raw = bytearray(line)
            for line in stream:
                if line.startswith(b"[Event "):
                    break
                raw.extend(line)
            game = chess.pgn.read_game(io.StringIO(raw.decode("utf-8-sig")))
            if game and not game.errors and game.variations and game.board().uci_variant == "chess":
                yield game


def prepare(count):
    samples = {}
    pairs = set()
    for name, path in SOURCES.items():
        samples[name] = []
        for game in candidates(path, count + max(100, count // 4)):
            pair = tuple(game.headers[k].lower().encode() for k in ("White", "Black"))
            if b"?" not in pair and pair not in pairs:
                pairs.add(pair)
                samples[name].append((pair, game))
    # Conservatively reject any repeat pairing with the same colours, even rematches.
    training = sorted((DATA / "train").glob("*.pgn"))
    if not training:
        raise ValueError("No training PGNs to check")
    for path in training:
        with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            matches = 0
            for match in PAIR.finditer(data):
                pairs.discard((match[1].lower(), match[2].lower()))
                matches += 1
            if matches != sum(1 for _ in re.finditer(rb'\[Event "', data)):
                raise ValueError(f"Unexpected header layout in {path}")
    for name, entries in samples.items():
        games = [game for pair, game in entries if pair in pairs]
        if len(games) < count:
            raise ValueError(f"Only {len(games)} eligible games for {name}")
        output = DATA / name / f"external_{count}.pgn"
        output.parent.mkdir(exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            for game in games[:count]:
                exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
                print(game.accept(exporter), file=stream, end="\n\n")
        print(f"{output}: {count} games from {SOURCES[name]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=1000)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")
    prepare(args.games)
