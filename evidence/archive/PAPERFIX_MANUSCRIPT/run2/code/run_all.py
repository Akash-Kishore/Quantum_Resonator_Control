
"""Detached, resumable manuscript driver with explicit dependency outcomes."""
from __future__ import annotations

import ctypes
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ROOT.parents[1]
STATE = ROOT / "state"
LOGS = ROOT / "logs"
TMP = ROOT / "tmp"
DATA = ROOT / "data_new"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
ENV = dict(os.environ, GIT_CEILING_DIRECTORIES=str(PROJECTS),
           PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLCONFIGDIR=str(TMP / "matplotlib"))
os.environ.update(ENV)

for directory in (STATE, LOGS, TMP, ROOT / "docs", ROOT / "tables", ROOT / "figures",
                  ROOT / "captions"):
    directory.mkdir(parents=True, exist_ok=True)


def now():
    return dt.datetime.now(IST).isoformat(timespec="milliseconds")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replace(path, contents):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = TMP / (uuid.uuid4().hex + ".pending")
    temp.write_text(contents, encoding="utf-8", newline="\n")
    temp.replace(path)


def save(path, value):
    replace(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def load(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else default


def record(message):
    with (LOGS / "commands.log").open("a", encoding="utf-8") as stream:
        stream.write(now() + " " + message + "\n")


def command(argv, *, timeout=120, cwd=ROOT, **options):
    argv = [str(arg) for arg in argv]
    record(subprocess.list2cmdline(argv))
    return subprocess.run(argv, cwd=cwd, env=ENV, timeout=timeout,
                          encoding="utf-8", errors="replace", **options)


def git(worktree, *args, metadata=None, write=False):
    metadata = metadata or worktree / ".git"
    prefix = ["git", "--no-optional-locks", f"--git-dir={metadata}",
              f"--work-tree={worktree}"]
    if write:
        assert Path(worktree).resolve() == (ROOT / "code").resolve()
        checked = command(prefix + ["rev-parse", "--show-toplevel"], capture_output=True, check=True)
        assert Path(checked.stdout.strip()).resolve() == worktree.resolve()
    return command(prefix + list(args), capture_output=True, check=True).stdout.strip("\n")


def init_repo():
    directory = ROOT / "code"
    metadata = directory / ".git"
    if not metadata.is_dir():
        for name in ("objects", "refs/heads", "refs/tags"):
            (metadata / name).mkdir(parents=True, exist_ok=True)
        replace(metadata / "HEAD", "ref: refs/heads/main\n")
        replace(metadata / "config", "[core]\n\trepositoryformatversion = 0\n\tbare = false\n"
                "[user]\n\tname = PAPERFIX manuscript\n\temail = manuscript@localhost\n")
    assert Path(git(directory, "rev-parse", "--show-toplevel")).resolve() == directory
    return directory


def commit(message, files):
    worktree = init_repo()
    git(worktree, "add", "--force", "--", *files, write=True)
    if git(worktree, "diff", "--cached", "--name-only"):
        git(worktree, "-c", "core.hooksPath=" + str(TMP / "no-hooks"), "-c",
            "commit.gpgsign=false", "commit", "-m", message, write=True)
    return git(worktree, "rev-parse", "HEAD")


def live(pid):
    if not pid:
        return False
    if os.name != "nt":
        try:
            os.kill(int(pid), 0)
            return True
        except OSError:
            return False
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return False
    code = ctypes.c_ulong()
    ok = kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
    kernel.CloseHandle(ctypes.c_void_p(handle))
    return bool(ok and code.value == 259)


def rss():
    if os.name != "nt":
        return None
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in ("peak_rss", "rss", "peak_paged", "paged",
                                               "peak_nonpaged", "nonpaged", "page", "peak_page")]
    value = Counters()
    value.cb = ctypes.sizeof(value)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(kernel.GetCurrentProcess()),
                                               ctypes.byref(value), value.cb):
        return value.rss
    return None


def free(drive):
    try:
        return shutil.disk_usage(drive + ":/").free
    except OSError:
        return None


def priority():
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        if not kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000):
            raise ctypes.WinError()


class Blocked(RuntimeError):
    """A prerequisite is unavailable."""


class Driver:
    def __init__(self, steps, location=STATE, *, scale=1):
        self.steps = steps
        self.location = location
        location.mkdir(parents=True, exist_ok=True)
        self.state_file = location / "steps.json"
        self.entries = load(self.state_file, {})
        self.scale = scale
        self.step = "starting"
        self.progress = None
        self.stop = threading.Event()

    def beat(self):
        save(self.location / "heartbeat.json", {
            "time": now(), "pid": os.getpid(), "step": self.step,
            "progress": self.progress, "rss_bytes": rss(),
            "free_bytes": {drive: free(drive) for drive in ("C", "D")},
        })

    def keep_alive(self):
        while not self.stop.wait(60):
            try:
                self.beat()
            except Exception:
                record("Heartbeat failure\n" + traceback.format_exc())

    def persist(self):
        save(self.state_file, self.entries)
        rows = ["# Resume manuscript run", "", "Run the detached launcher in code/launch.py.",
                "The launcher adopts a live driver. A stale running step is resumed.",
                "", "| Step | State | Attempts | Reason |", "| --- | --- | ---: | --- |"]
        for name in self.steps:
            item = self.entries.get(name, {})
            reason = str(item.get("reason", "")).splitlines()
            rows.append("| " + " | ".join((name, item.get("state", "pending"),
                        str(item.get("attempts", 0)), (reason[0] if reason else "").replace("|", "/"))) + " |")
        replace(self.location / "RESUME.md", "\n".join(rows) + "\n")

    def fingerprint(self, spec):
        paths = sorted({Path(path) for path in spec.get("inputs", lambda: [])()})
        fingerprint = {str(path): sha(path) if path.is_file() else None for path in paths}
        for name in spec.get("needs", ()):
            for path, digest in self.entries[name].get("outputs", {}).items():
                fingerprint[path] = digest
        return fingerprint

    def run(self):
        self.beat()
        for name in self.steps:
            self.entries.setdefault(name, {"state": "pending", "attempts": 0})
        self.persist()
        thread = threading.Thread(target=self.keep_alive, daemon=True)
        thread.start()
        try:
            for name, spec in self.steps.items():
                self.step = name
                self.progress = None
                self.execute(name, spec)
        finally:
            self.stop.set()
            thread.join(timeout=2)

    def execute(self, name, spec):
        item = self.entries[name]
        blocked = [dep for dep in spec.get("needs", ()) if self.entries[dep]["state"] != "done"]
        if blocked:
            item.update(state="blocked", reason="Prerequisite " + ", ".join(blocked), end=now())
            self.persist()
            return
        transient = 0
        logic = 0
        while True:
            try:
                inputs = self.fingerprint(spec)
                if item["state"] == "failed" and item.get("inputs") == inputs:
                    return
                if item["state"] == "done" and item.get("inputs") == inputs and all(
                    Path(path).is_file() and sha(path) == digest for path, digest in item["outputs"].items()
                ):
                    return
                item.update(state="running", start=now(), attempts=item["attempts"] + 1,
                            inputs=inputs, reason="")
                self.persist()
                self.beat()
                if spec.get("heavy") and (free("C") or 0) < 3 * 2**30:
                    for candidate in TMP.glob("*.pending"):
                        candidate.unlink(missing_ok=True)
                    if (free("C") or 0) < 3 * 2**30:
                        raise Blocked("C: has less than 3 GiB free after temporary-file cleanup")
                outputs = spec["run"](self) or ()
                item.update(state="done", outputs={str(path): sha(path) for path in outputs},
                            end=now(), reason="")
                self.persist()
                return
            except BaseException as error:
                history = item.setdefault("errors", [])
                history.append(dict(at=now(), error_class=type(error).__name__,
                                    traceback=traceback.format_exc()))
                item.update(reason=str(error), error_class=type(error).__name__, end=now())
                if isinstance(error, Blocked):
                    item["state"] = "blocked"
                elif isinstance(error, (OSError, MemoryError, TimeoutError, subprocess.TimeoutExpired)) and transient < 3:
                    pause = (5, 30, 120)[transient]
                    transient += 1
                    if isinstance(error, MemoryError):
                        chunk = int(os.environ.get("PAPERFIX_CHUNK", "500"))
                        os.environ["PAPERFIX_CHUNK"] = str(max(1, chunk // 2))
                        ENV["PAPERFIX_CHUNK"] = os.environ["PAPERFIX_CHUNK"]
                    self.persist()
                    time.sleep(pause * self.scale)
                    continue
                elif logic == 0 and spec.get("repair"):
                    logic += 1
                    try:
                        spec["repair"](error, self)
                    except BaseException:
                        history.append(dict(at=now(), error_class="RepairError", traceback=traceback.format_exc()))
                    else:
                        self.persist()
                        continue
                    item["state"] = "failed"
                else:
                    item["state"] = "failed"
                self.persist()
                return


def dummy_worker(location):
    def successful(driver):
        result = location / "success.txt"
        replace(result, "ok\n")
        return [result]

    def retry(driver):
        if driver.entries["retry"]["attempts"] == 1:
            raise PermissionError("synthetic file lock")
        return []

    def permanent(driver):
        raise AssertionError("synthetic persistent assertion")

    def repair(error, driver):
        replace(location / "targeted-repair.txt", "Reset the synthetic test fixture.\n")

    def checkpoint(driver):
        marker = location / "checkpoint.json"
        if not marker.exists():
            save(marker, {"stored": True})
            time.sleep(90)

    Driver({
        "success": {"run": successful}, "retry": {"run": retry},
        "always_fails": {"run": permanent, "repair": repair},
        "dependent": {"run": successful, "needs": ("always_fails",)},
        "checkpoint": {"run": checkpoint}, "continues": {"run": successful},
    }, location, scale=0.003).run()


def self_test():
    location = TMP / ("selftest-" + uuid.uuid4().hex)
    location.mkdir()
    argv = [sys.executable, "-B", str(Path(__file__)), "--dummy", str(location)]
    record(subprocess.list2cmdline(argv))
    worker = subprocess.Popen(argv, cwd=ROOT, env=ENV)
    try:
        deadline = time.monotonic() + 20
        while not (location / "checkpoint.json").exists():
            if worker.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("self-test did not reach its kill checkpoint")
            time.sleep(0.05)
        worker.kill()
        worker.wait(timeout=10)
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait(timeout=10)
    before = load(location / "steps.json")
    command(argv, timeout=20, check=True)
    after = load(location / "steps.json")
    checks = {
        "success_retained": before["success"]["outputs"] == after["success"]["outputs"]
                            and after["success"]["attempts"] == 1,
        "transient_retried": after["retry"]["attempts"] == 2 and after["retry"]["state"] == "done"
                             and after["retry"]["errors"][0]["error_class"] == "PermissionError",
        "permanent_failure_recorded": after["always_fails"]["attempts"] == 2
                                      and after["always_fails"]["state"] == "failed",
        "dependency_blocked": after["dependent"]["state"] == "blocked",
        "checkpoint_resumed": before["checkpoint"]["state"] == "running"
                              and after["checkpoint"]["attempts"] == 2
                              and after["checkpoint"]["state"] == "done",
        "independent_step_continued": after["continues"]["state"] == "done",
    }
    save(LOGS / "selftest.json", {"passed": all(checks.values()), "checks": checks,
                                 "before_kill": before, "after_resume": after})
    assert all(checks.values()), checks


def main():
    if sys.argv[1:2] == ["--dummy"]:
        dummy_worker(Path(sys.argv[2]))
        return
    priority()
    if sys.argv[1:2] == ["--self-test"]:
        self_test()
        return
    assert load(LOGS / "selftest.json", {}).get("passed"), "Run the framework self-test first"
    from pipeline import build
    replace(STATE / "driver.pid", str(os.getpid()) + "\n")
    driver = Driver(build())
    driver.run()
    from pipeline import finalize
    finalize(driver)


if __name__ == "__main__":
    main()

