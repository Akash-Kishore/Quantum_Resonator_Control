"""Check the data and code of the paper on this computer.

python check.py                  every check, with a sample of the evaluations (about 6 minutes on the original laptop)
python check.py --full           repeats every evaluation (about 7 hours, estimated)
python check.py --train          also trains one model again and compares its weights
python check.py --only tables    one check: versions, files, plans, tables, recompute, figures, first, models or flank

Results go to the folder "results". README.md explains them.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CLOSE = 0.5                     # percentage points of lock; see README.md


def run(*arguments):
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    return subprocess.run([sys.executable, "-B", *map(str, arguments)], cwd=ROOT, env=environment, capture_output=True, text=True, encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.reader(stream))


def versions(_):
    wanted = dict(line.strip().split("==") for line in open(ROOT / "requirements.txt", encoding="utf-8") if "==" in line)
    names = ("numpy", "scipy", "pandas", "matplotlib", "torch", "stable-baselines3", "gymnasium")
    wrong = [f"{n} {importlib.metadata.version(n)} instead of {wanted[n]}" for n in names if importlib.metadata.version(n) != wanted[n]]
    if sys.version_info[:2] != (3, 10):
        wrong.append(f"Python {sys.version.split()[0]} instead of 3.10.19")
    return not wrong, "same as published" if not wrong else ", ".join(wrong)


def files(_):
    rows = read(ROOT / "MANIFEST.csv")[1:]
    bad = [name for name, _, digest in rows if not (ROOT / name).is_file() or sha256(ROOT / name) != digest]
    return not bad, f"{len(rows) - len(bad)} of {len(rows)} match MANIFEST.csv" + "".join(f"\n    missing or changed: {b}" for b in bad[:20])


def plans(_):
    rows = read(ROOT / "PLANS.csv")[1:]
    bad = [row[1] for row in rows if sha256(ROOT / row[1]) != row[3]]
    return not bad, f"{len(rows) - len(bad)} of {len(rows)} plans have the published hash" + "".join(f"\n    changed: {b}" for b in bad)


def compare(new, published, close=None):
    """Compare two folders of CSV files cell by cell. Numbers may differ by 'close' where it is given."""
    bad, names = [], sorted(p.name for p in published.glob("*.csv"))
    def same(a, b):
        if a == b:
            return True
        try:
            return close is not None and abs(float(a) - float(b)) <= close * max(1, abs(float(b)))
        except ValueError:
            return False
    for name in names:
        a, b = read(new / name), read(published / name)
        if len(a) != len(b) or any(len(x) != len(y) or not all(map(same, x, y)) for x, y in zip(a, b)):
            bad.append(name)
    return names, bad


def tables(_):
    done = run("paper/tables.py")
    if done.returncode:
        return False, "the script failed or found a difference:\n" + (done.stdout + done.stderr)[-1500:]
    names, bad = compare(RESULTS / "tables", ROOT / "paper/tables")
    return not bad, f"{len(names) - len(bad)} of {len(names)} tables equal the paper's" + "".join(f"\n    different: {b}" for b in bad)


def recompute(_):
    done = run("paper/recompute.py")
    return done.returncode == 0, "intervals and tests recalculated from the raw scores\n" + (done.stdout.rstrip() if done.stdout else done.stderr[-1500:])


def figures(_):
    for script in ("paper/figure_data.py", "paper/make_figures.py"):
        done = run(script)
        if done.returncode:
            return False, f"{script} failed:\n" + (done.stdout + done.stderr)[-1500:]
    names, bad = compare(RESULTS / "figure_data", ROOT / "paper/figure_data", close=1e-9)
    import numpy as np
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    images = sorted((ROOT / "paper/figures").glob("*.png"))
    def same(path):
        a, b = (np.asarray(Image.open(p).convert("RGB")) for p in (RESULTS / "figures" / path.name, path))
        return a.shape == b.shape and np.array_equal(a, b)
    equal = sum(map(same, images))
    text = f"{len(names) - len(bad)} of {len(names)} data files equal the published ones; {equal} of {len(images)} images identical"
    if equal < len(images):
        text += "\n    images can differ slightly when the computer has other fonts; compare results/figures with paper/figures"
    return not bad, text + "".join(f"\n    different data: {b}" for b in bad)


def judge(rows, what):
    same = sum(row[2] for row in rows)
    largest = max(abs(row[3]) for row in rows)
    different = [row for row in rows if not row[2] and abs(row[3]) > CLOSE]
    text = f"{same} of {len(rows)} {what} identical, {len(rows) - same - len(different)} close, {len(different)} different; lock difference at most {largest:.3f} points"
    return not different, text + "".join(f"\n    different: {row[0]} {row[1]} {row[3]:+.3f}" for row in different[:10])


def scored(script, size, options, what):
    out = RESULTS / (Path(script).stem + ".json")
    done = run(script, size, options.jobs, out)
    if done.returncode:
        return False, "failed:\n" + done.stderr[-1500:]
    return judge(json.loads(out.read_text(encoding="utf-8")), what)


def models(options):
    return scored("checks/score_models.py", 0 if options.full else 3, options, "evaluations of the new and interim models")


def flank(options):
    return scored("checks/run_flank.py", "all" if options.full else "some", options, "runs")


def first(options):
    extra = (["--full"] if options.full else []) + (["--train"] if options.train else [])
    done = run("first_plan/check.py", *extra, "--jobs", options.jobs)
    lines = [line for line in done.stdout.splitlines() if line.startswith(("PASS", "CHECK"))]
    return done.returncode == 0, "see below\n    " + "\n    ".join(lines or [done.stderr[-1500:]])


CHECKS = {"versions": ("Software versions", versions), "files": ("Package files", files), "plans": ("Analysis plans", plans), "tables": ("Tables of the paper", tables),
          "recompute": ("Statistics", recompute), "figures": ("Figures of the paper", figures), "first": ("Models of the first plan", first),
          "models": ("New and interim models", models), "flank": ("Fixed flank follow-up", flank)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="repeat every evaluation")
    parser.add_argument("--train", action="store_true", help="also train one model again")
    parser.add_argument("--only", choices=CHECKS, help="run one check")
    parser.add_argument("--jobs", type=int, default=min(4, max(1, (os.cpu_count() or 2) // 2)), help="processes at the same time (default %(default)s)")
    options = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    lines, passed = [], True
    for key, (title, check) in CHECKS.items():
        if options.only in (None, key):
            print(f"{title} ...", flush=True)
            good, text = check(options)
            passed &= good
            lines.append(f"{'PASS ' if good else 'CHECK'}  {title}: {text}")
            print(lines[-1], flush=True)
    lines.append("All checks passed." if passed else "Some checks need attention. README.md explains the results.")
    (RESULTS / f"summary{'_' + options.only if options.only else ''}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + lines[-1])
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
