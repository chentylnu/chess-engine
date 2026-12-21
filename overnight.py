"""Keep Windows awake during this run without changing the power plan."""
import ctypes
import runpy
from pathlib import Path


if __name__ == "__main__":
    request = ctypes.windll.kernel32.SetThreadExecutionState
    request.argtypes = [ctypes.c_uint]
    request.restype = ctypes.c_uint
    continuous = 0x80000000
    system_required = 0x00000001
    if not request(continuous | system_required):
        raise ctypes.WinError()
    try:
        runpy.run_path(str(Path(__file__).with_name("train_cnn.py")), run_name="__main__")
    finally:
        request(continuous)
