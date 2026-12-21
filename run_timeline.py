"""Record the current full experiment without modifying its logs or processes."""
import csv
import os
import re
import time
from datetime import datetime
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data/experiments/full_cnn_v3"
PARTS = Path("D:/ACLib/chess-engine/full_cnn_v3/train_full_v3.npz.parts")
FIRST = "20261221-020718"
TIMELINE = OUT / "timeline.csv"


def stamp(seconds):
    return datetime.fromtimestamp(seconds).astimezone().isoformat(timespec="milliseconds")


def history():
    # The coordinator reports after block 1, then every tenth block in source
    # order. Parallel workers may finish out of order, so use a running maximum.
    times = []
    latest = 0
    for path in sorted(PARTS.glob("*-*.npz"), key=lambda p: tuple(map(int, p.stem.split("-")))):
        latest = max(latest, path.stat().st_mtime)
        times.append(latest)
    return times


def read_new(path, offsets):
    with path.open("rb") as stream:
        stream.seek(offsets.get(path, 0))
        while line := stream.readline():
            if not line.endswith(b"\n"):
                break
            offsets[path] = stream.tell()
            yield line.decode(errors="replace").strip()


def follow():
    offsets, modified = {}, {}
    initial = True
    stopped = None
    times = history()
    with TIMELINE.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["local_time", "time_source", "source", "event"])
        while True:
            events = []
            try:
                logs = sorted(OUT.glob("????????-??????.log"))
                for path in [*logs, *(p.with_suffix(".err") for p in logs), OUT / "watchdog.log"]:
                    if not path.exists():
                        continue
                    for i, line in enumerate(read_new(path, offsets)):
                        when, basis = time.time(), "observed"
                        if path.name == "watchdog.log":
                            date, line = line.split(" ", 1)
                            when, basis = datetime.fromisoformat(date).timestamp(), "watchdog"
                            if "Monitoring ended" in line or "attempts. Exiting" in line:
                                stopped = time.monotonic()
                        elif initial and path.stem == FIRST:
                            validation = OUT / "validation_2014-12_v3.npz"
                            if path.suffix == ".log" and i < 2:
                                when, basis = path.stat().st_ctime, "log creation estimate"
                            elif (path.suffix == ".log" and i < 4) or (path.suffix == ".err" and i == 0):
                                when, basis = validation.stat().st_mtime, "validation write estimate"
                            elif path.suffix == ".log" and i == 4:
                                when, basis = (PARTS / "sources.json").stat().st_mtime, "manifest estimate"
                            elif path.suffix == ".err" and i > 0:
                                index = 0 if i == 1 else (i - 1) * 10 - 1
                                if index < len(times) and "positions ready" in line:
                                    when, basis = times[index], "cache part estimate"
                        events.append((when, basis, path.name, line))
                for folder in OUT.glob("run_*"):
                    for path in folder.iterdir():
                        if path.suffix not in (".csv", ".pt"):
                            continue
                        stat = path.stat()
                        if modified.get(path) != stat.st_mtime_ns:
                            modified[path] = stat.st_mtime_ns
                            events.append((stat.st_mtime, "file write", str(path.relative_to(OUT)),
                                           f"Updated ({stat.st_size} bytes)"))
                if initial:
                    events.append((time.time(), "observed", "timeline", f"Live monitoring started, PID {os.getpid()}"))
                    initial = False
            except (OSError, ValueError) as exc:
                events.append((time.time(), "observed", "timeline", str(exc)))
            for when, basis, source, message in sorted(events):
                writer.writerow([stamp(when), basis, source, message])
            file.flush()
            if stopped and time.monotonic() - stopped > 10:
                return
            time.sleep(1)


if __name__ == "__main__":
    follow()
