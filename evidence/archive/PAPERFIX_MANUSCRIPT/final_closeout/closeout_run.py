"""Execute reviewed routines against verified copies under the closeout root."""
import ast
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import time
import traceback

ROOT = Path(__file__).resolve(strict=True).parent
INPUTS = ROOT / "inputs"
ARCHIVE = INPUTS / "PAPERFIX_MANUSCRIPT" / "run2"
PROJECTS = Path("C:/Projects")
EXCEPTIONS = ROOT / "EXCEPTIONS.jsonl"
TASK = sys.argv[1]
IST = timezone(timedelta(hours=5, minutes=30))

class BoundaryError(BaseException):
    pass

class IntegrityError(Exception):
    pass

def now():
    return datetime.now(IST).isoformat(timespec="seconds")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def clean_abs(value):
    absolute = Path(os.path.abspath(os.fsdecode(value)))
    for path in (absolute, *absolute.parents):
        try:
            item = path.lstat()
        except FileNotFoundError:
            continue
        if item.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise BoundaryError(f"reparse point {path} resolving {absolute}")
    return absolute

recording = False

def record(kind, message, path=None, expected=None, disposition="blocked", recovery="none", output=None):
    global recording
    if recording:
        raise BoundaryError(f"exception log failed validation: {EXCEPTIONS}")
    recording = True
    try:
        entry = dict(time=now(), type=kind, task=TASK, input=path, expected=expected, observed=message,
                     command=f"{sys.executable} -I -S -B .\\closeout_run.py {TASK}",
                     attempted_recovery=recovery, output=output or {"s2":"s2; S2_CONTROL_RESULTS.md",
                         "original":"replay/tables/flank_followup.csv", "replay":"replay figures, captions and comparison tables",
                         "preflight":"protected input verification", "close":"all dependent outputs"}.get(TASK),
                     disposition=disposition)
        with EXCEPTIONS.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    finally:
        recording = False

def allow_write(value, event):
    try:
        path = clean_abs(value)
        if not path.is_relative_to(ROOT) or path.is_relative_to(INPUTS) or path == ROOT:
            raise BoundaryError(f"attempted {event} outside permitted outputs: {path}")
        if path.is_file() and path.lstat().st_nlink != 1:
            raise BoundaryError(f"attempted {event} on hard-linked output: {path}")
    except BoundaryError as error:
        record("boundary", str(error), str(value), "a new closeout output with no reparse or hard links", "all execution stopped")
        raise

def audit(event, args):
    if event == "open":
        path, _, flags = args
        mask = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
        if not isinstance(path, int) and (flags & mask):
            allow_write(path, event)
    elif event in {"os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.utime", "os.truncate", "os.chflags", "shutil.rmtree"}:
        allow_write(args[0], event)
    elif event in {"os.rename", "shutil.copyfile", "shutil.copymode", "shutil.copystat"}:
        if event == "os.rename":
            allow_write(args[0], event)
        allow_write(args[1], event)
    elif event == "os.chdir":
        if not clean_abs(args[0]).is_relative_to(ROOT):
            record("boundary", "out-of-root working directory", str(args[0]), "closeout working directory", "all execution stopped")
            raise BoundaryError(f"out-of-root working directory: {args[0]}")
    elif event in {"os.link", "os.symlink", "subprocess.Popen", "os.system", "os.startfile",
                   "os.exec", "socket.connect", "winreg.CreateKey", "winreg.DeleteKey",
                   "winreg.SetValue", "winreg.DeleteValue", "winreg.SaveKey", "winreg.LoadKey"}:
        record("boundary", f"unexpected audit event {event}", str(args[:1]), "no links, external processes, network, or registry writes", "all execution stopped")
        raise BoundaryError(event)

if clean_abs(ROOT) != ROOT or Path.cwd() != ROOT or not sys.dont_write_bytecode or not sys.flags.no_site:
    raise BoundaryError("invoke from the resolved closeout root with -I -S -B")
if not ROOT.parent == Path("C:/Projects/PAPERFIX_MANUSCRIPT") or not ROOT.name.startswith("final_closeout"):
    raise BoundaryError(f"unexpected closeout root {ROOT}")
with (ROOT / "protected_inputs_preflight.csv").open(encoding="utf-8-sig", newline="") as file:
    INVENTORY = list(csv.DictReader(file))
EXPECTED = {Path(row["copy"]): row for row in INVENTORY}

sys.addaudithook(audit)
for key in ("TMP", "TEMP", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "APPDATA", "LOCALAPPDATA", "PYTHONPYCACHEPREFIX"):
    path = clean_abs(os.environ[key])
    if not path.is_dir() or not path.is_relative_to(ROOT / "scratch"):
        raise BoundaryError(f"bad {key} resolution: {path}")

def verified(path):
    if clean_abs(path) != path or not path.is_relative_to(INPUTS):
        raise BoundaryError(f"input outside verified copy tree: {path}")
    row = EXPECTED.get(path)
    if not row or row["status"] != "MATCH":
        raise IntegrityError(f"{path}: expected a verified copy; baseline says {row}")
    try:
        actual = sha(path)
    except OSError as error:
        raise IntegrityError(f"{path} from {row['original']}: expected {row['sha256']}; observed {error!r}") from error
    if actual != row["sha256"]:
        raise IntegrityError(f"{path} from {row['original']}: expected {row['sha256']}; observed {actual}")
    return path

def expected_hash(path, digest):
    path = verified(path)
    actual = EXPECTED[path]["sha256"]
    if actual != digest:
        raise IntegrityError(f"{path} from {EXPECTED[path]['original']}: expected {digest}; observed {actual}")
    return actual

def copy_for(original):
    path = Path(original)
    if not path.is_relative_to(PROJECTS):
        raise BoundaryError(f"invalid provenance path {original}")
    return INPUTS / path.relative_to(PROJECTS)

def receipt(path):
    provenance = load(verified(path.with_name(path.name + ".provenance.json")))
    expected_hash(path, provenance["sha256"])
    if provenance["source_status"] != "ARCHIVE":
        raise IntegrityError(f"{path}: expected ARCHIVE provenance; observed {provenance['source_status']}")
    for original, digest in provenance["inputs_sha256"].items():
        copy = copy_for(original)
        if copy in EXPECTED:
            expected_hash(copy, digest)
    return provenance

def functions(path, names, namespace, truncate=None):
    path = verified(path)
    original = ast.parse(path.read_text(encoding="utf-8-sig"), str(path))
    selected = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if set(names) != {node.name for node in selected} or len(selected) != len(names):
        raise ValueError(f"unexpected archived function inventory in {path}")
    if truncate is not None:
        truncate(selected)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace

def arm_metadata(wanted=None):
    plan_file = ARCHIVE / "logs/flank_plan_inputs.json"
    spec = load(verified(plan_file))
    manifest = load(verified(ARCHIVE / "data_new/MANIFEST.json"))
    pilot = load(verified(ARCHIVE / "logs/flank_pilot.json"))
    expected_hash(ARCHIVE / "docs/FLANK_PLAN_ADDENDUM.md", pilot["addendum_sha256"])
    receipt(ARCHIVE / "tables/flank_followup.csv")
    arms = {}
    for row in manifest["arms"]:
        setting, probe = row["setting"], row["probe"]
        if wanted is not None and (setting, probe) not in wanted:
            continue
        rel = f"data_new/{setting}_{probe}.npz"
        if row["path"] != rel or (setting, probe) in arms:
            raise IntegrityError(f"Unexpected manifest arm path or duplicate {row}")
        sidecar = ARCHIVE / rel.replace(".npz", ".json")
        observed = load(verified(sidecar))
        if observed != row:
            raise IntegrityError(f"{sidecar}: expected manifest row {row}; observed {observed}")
        expected_hash(ARCHIVE / rel, row["sha256"])
        expected_hash(plan_file, row["plan_sha256"])
        effective = dict(spec["cfg"], probe=probe)
        effective.update({k:v for k,v in spec["settings"][setting].items() if k != "condition"})
        assert row["cfg"] == effective, (sidecar, "setting configuration", effective, row["cfg"])
        assert row["episodes"] == pilot["main_episodes"] == spec["main_episodes"] == 1000, (sidecar, "episode count")
        assert row["seed_base"] == spec["main_seed_base"] and row["drift_stream_suffix"] == 1, (sidecar, "seed metadata")
        arms[setting, probe] = row
    return spec, arms

def preflight():
    verified_count = 0
    for path in EXPECTED:
        verified(path)
        verified_count += 1
    for name in ("FLANK_PLAN.md", "ANALYSIS_PLAN_FINAL.md"):
        path = ARCHIVE / "docs" / name
        expected_hash(path, verified(path.with_name(path.name + ".sha256")).read_text().split()[0])
    index = verified(INPUTS / "PAPERFIX/docs/PAPER_EVIDENCE_INDEX.md").read_text(encoding="utf-8-sig")
    row, = [line for line in index.splitlines() if "| [tables/T1_Z1_contrasts.csv]" in line]
    expected_hash(INPUTS / "PAPERFIX/tables/T1_Z1_contrasts.csv", row.split(chr(96))[1])
    for name in ("tier2_A1_fidelity.csv", "tier2_A2_paired.csv"):
        receipt(ARCHIVE / "tables/supplement" / name)
    print(f"{verified_count} protected copies match baseline; plans, frozen contrast and Aer tables matched archive records")

def close():
    results = []
    for row in INVENTORY:
        path = Path(row["original"])
        try:
            clean_abs(path)
            actual = sha(path)
            copy_hash = sha(clean_abs(Path(row["copy"])))
            info = path.stat()
            seconds, subsecond = divmod(info.st_mtime_ns, 1_000_000_000)
            mtime = datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{subsecond // 100:07d}Z"
            match = (row["status"] == "MATCH" and row["sha256"] == actual == copy_hash
                     and mtime == row["mtime_utc"] and str(info.st_size) == row["bytes"])
            if not match:
                record("integrity", f"original SHA-256 {actual}, copy SHA-256 {copy_hash}, size {info.st_size}, mtime {mtime}",
                       str(path), f"original and copy SHA-256 {row['sha256']}, size {row['bytes']}, mtime {row['mtime_utc']}",
                       "dependent outputs unverified")
            results.append(dict(original=str(path), expected_sha256=row["sha256"], observed_sha256=actual,
                                copy_sha256=copy_hash, bytes=info.st_size, mtime_utc=mtime, status="MATCH" if match else "BLOCKED"))
        except (OSError, BoundaryError) as error:
            record("integrity or boundary", repr(error), str(path), row["sha256"], "dependent outputs unverified")
            results.append(dict(original=str(path), expected_sha256=row["sha256"], observed_sha256="", copy_sha256="",
                                bytes="", mtime_utc="", status="BLOCKED"))
            if isinstance(error, BoundaryError):
                raise
    with (ROOT / "protected_inputs_closeout.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    matches = sum(row["status"] == "MATCH" for row in results)
    print(f"{matches}/{len(results)} checked protected inputs and private copies matched")
    if matches != len(results):
        raise IntegrityError("protected closeout verification incomplete")

def launch():
    if TASK in {"preflight", "close"}:
        {"preflight":preflight, "close":close}[TASK]()
        return
    conda = clean_abs(Path(sys.executable).parent)
    dlls = os.add_dll_directory(str(clean_abs(conda / "Library/bin")))
    sys.path.extend([str(ROOT), str(clean_abs(conda / "Lib/site-packages"))])
    try:
        if TASK == "s2":
            import s2_control
            s2_control.run(sys.modules[__name__])
        else:
            import replay_closeout
            {"original":replay_closeout.original, "replay":replay_closeout.render}[TASK](sys.modules[__name__])
    finally:
        dlls.close()

if __name__ == "__main__":
    if EXCEPTIONS.exists() and any(json.loads(line)["type"] == "boundary" for line in
                                    EXCEPTIONS.read_text(encoding="utf-8-sig").splitlines() if line.strip()):
        raise SystemExit("Boundary exception is recorded. All execution stopped.")
    start = time.perf_counter()
    try:
        launch()
    except Exception as error:
        kind = "integrity" if isinstance(error, IntegrityError) else "runtime or configuration"
        record(kind, traceback.format_exc(), f"{error!s}")
        raise
    finally:
        print(f"{TASK} elapsed {time.perf_counter() - start:.2f} s")

