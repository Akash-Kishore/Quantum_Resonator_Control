
"""Acquire a Windows named mutex before a single detached production launch."""
import ctypes
import datetime as dt
import os
from pathlib import Path
import subprocess
import sys

from run_all import ENV, ROOT, LOGS, STATE, live, load, record

kernel = ctypes.windll.kernel32
kernel.CreateMutexW.restype = ctypes.c_void_p
mutex = kernel.CreateMutexW(None, False, "Local\\PAPERFIX_MANUSCRIPT_RUN2_DRIVER")
if not mutex:
    raise ctypes.WinError()
owned = kernel.WaitForSingleObject(ctypes.c_void_p(mutex), 10000)
if owned not in (0, 128):
    raise RuntimeError(f"driver launch lock unavailable: {owned}")
try:
    pid_path = STATE / "driver.pid"
    pid = int(pid_path.read_text().strip()) if pid_path.exists() else None
    beat = load(STATE / "heartbeat.json", {})
    fresh = (beat and beat.get("pid") == pid and
             (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(beat["time"])).total_seconds() < 180)
    if live(pid):
        print("Adopted", pid, "fresh heartbeat" if fresh else "awaiting heartbeat")
    else:
        argv = [sys.executable, "-B", str(Path(__file__).with_name("run_all.py"))]
        record(subprocess.list2cmdline(argv))
        with (LOGS / "driver.log").open("ab") as log:
            child = subprocess.Popen(argv, cwd=ROOT, env=ENV, close_fds=True, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=log, creationflags=0x00000008 | 0x01000000 | 0x00004000)
        pid_path.write_text(str(child.pid) + "\n", encoding="utf-8")
        print("Started detached driver", child.pid)
finally:
    kernel.ReleaseMutex(ctypes.c_void_p(mutex))
    kernel.CloseHandle(ctypes.c_void_p(mutex))

