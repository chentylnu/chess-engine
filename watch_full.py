"""Local supervisor for the overnight full run. No torch or GPU context needed."""
import csv
import ctypes
import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/experiments/full_cnn_v3"
SSD = Path("D:/ACLib/chess-engine/full_cnn_v3")
PYTHON = ROOT / ".venv/Scripts/python.exe"
STOP = OUT / "stop-watchdog"
HIDDEN = subprocess.CREATE_NO_WINDOW


def note(message):
    with (OUT / "watchdog.log").open("a", encoding="utf8") as stream:
        print(datetime.now().isoformat(timespec="seconds"), message, file=stream)


def processes():
    query = """
    $ErrorActionPreference='Stop'
    $p=Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
       Select-Object ProcessId,ParentProcessId,CommandLine,ExecutablePath,CreationDate,
                     KernelModeTime,UserModeTime,ReadTransferCount,WriteTransferCount
    ConvertTo-Json -InputObject @($p) -Compress
    """
    raw = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", query],
                                  timeout=25, creationflags=HIDDEN)
    return json.loads(raw)


def identify(rows, pid):
    tree = {}
    for row in rows:
        cmd = row["CommandLine"] or ""
        if (row["ProcessId"] == pid and Path(row["ExecutablePath"] or "") == PYTHON
                and re.search(r'\s-u\s+overnight\.py full(?: --resume run_\w+)?\s*$', cmd)):
            tree[pid] = row
    while True:
        children = {r["ProcessId"]: r for r in rows if r["ParentProcessId"] in tree
                    and r["ProcessId"] not in tree}
        if not children:
            break
        tree.update(children)
    other = any(r["ProcessId"] not in tree and
                re.search(r'(overnight|train_cnn)\.py"?\s+full|pgn_cache\.py|neural\.py"?\s+train',
                          r["CommandLine"] or "", re.I) for r in rows)
    return tree, other


def progress(prefix):
    paths = [prefix.with_suffix(ext) for ext in (".log", ".err")]
    paths.append(SSD / "train_full_v3.npz.parts/assembled.tmp")
    return tuple(p.stat().st_size if p.exists() else 0 for p in paths)


def tail(path):
    with path.open("rb") as stream:
        stream.seek(max(0, os.fstat(stream.fileno()).st_size - 8192))
        return stream.read().decode(errors="replace")


def checkpoint():
    for path in sorted(OUT.glob("run_*/metrics.csv"), key=lambda p: p.stat().st_mtime, reverse=True):
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            continue
        last = rows[-1]
        if int(last["epoch"]) >= 30 or int(last["epoch"]) - int(last["best_epoch"]) >= 3:
            return None
        if not all((path.parent / name).is_file() for name in ("training_state.pt", "best_model.pt")):
            raise RuntimeError("Missing training state. Check the last completed epoch.")
        return ["--resume", path.parent.name]
    return []


def start(args):
    prefix = OUT / datetime.now().strftime("%Y%m%d-%H%M%S")
    with prefix.with_suffix(".log").open("xb") as out, prefix.with_suffix(".err").open("xb") as err:
        job = subprocess.Popen([str(PYTHON), "-u", "overnight.py", "full", *args],
                               cwd=ROOT, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                               creationflags=HIDDEN)
    note(f"Restarted PID {job.pid} {args}, logs {prefix.name}")
    return job.pid, prefix


def watch():
    pid, prefix = 764, OUT / "20261221-020718"
    previous = None
    retries = missing = 0
    while not STOP.exists():
        try:
            log = tail(prefix.with_suffix(".log"))
            if any(marker in log for marker in ("Early stopping after", "Training interrupted after",
                                                "Best validation top-1:")):
                note("Run finished or intentionally interrupted. Monitoring ended.")
                return
            if not SSD.is_dir():
                note("Waiting for external SSD")
                continue
            tree, other = identify(processes(), pid)
            stamp = progress(prefix)
            now = time.monotonic()
            if stamp != previous:
                previous, changed = stamp, now
                note(f"PID {pid} progress {stamp}, {len(tree)} processes")
            if other:
                note("Another launcher or cache process detected. Waiting.")
                continue
            if tree:
                missing = 0
                if now - changed < 1800:
                    continue
                # Recheck output and process activity before terminating a stalled tree.
                time.sleep(30)
                current, other = identify(processes(), pid)
                if other or tree != current or progress(prefix) != stamp or STOP.exists():
                    continue
                note(f"Confirmed inactive tree after 30 minutes. Stopping PID {pid}")
                subprocess.run(["taskkill.exe", "/PID", str(pid), "/T", "/F"],
                               check=True, timeout=45, creationflags=HIDDEN)
                continue
            missing += 1
            if missing < 2:
                note("Launcher absent. Confirming before recovery.")
                continue
            args = checkpoint()
            if args is None or retries >= 3:
                note("Reached training stop condition or three recovery attempts. Exiting.")
                return
            if args and not (SSD / "train_full_v3.npz").exists():
                note("Waiting for the full cache before resuming trained weights.")
                continue
            if STOP.exists() or any(identify(processes(), pid)) or progress(prefix) != stamp:
                continue
            pid, prefix = start(args)
            previous, missing = None, 0
            retries += 1
        except Exception as exc:
            note(f"Check failed, will retry: {exc}")
        finally:
            time.sleep(120)


if __name__ == "__main__":
    lock = ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\ACLibFullWatch20261221")
    if not lock or ctypes.windll.kernel32.GetLastError() == 183:
        raise SystemExit("Watchdog already running or mutex unavailable")
    note(f"Watchdog started PID {os.getpid()}")
    watch()
