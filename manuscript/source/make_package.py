"""Assemble the publisher package from copies of the project's files.

Run with the project's own Python:  C:/Projects/PAPERFIX/venv/Scripts/python.exe -B make_package.py
It only reads the project, builds the package in a new folder next to the target, checks it against the manuscript and then puts it in place.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
P = PAPER.parent
TARGET = P / "QRC_PUBLISHER_PACKAGE"
BUILD = P / "QRC_PUBLISHER_PACKAGE.building"
A = BUILD / "2_data_and_code"
SRC = HERE / "package_src"
D = P / "PAPERFIX/data_new/D"
SKIP = shutil.ignore_patterns("__pycache__", "*.provenance.json", "results", ".git", "runner.pid", "STOP")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def copy(source, target, rename=None):
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target / (rename or source.name))


def adapt(source, target, changes, cut=None):
    """Copy a script and change only the listed lines. Every change must match exactly once."""
    text = source.read_text(encoding="utf-8")
    if cut:
        text = text[:text.index(cut)].rstrip() + "\n"
    for old, new, *times in changes:
        assert text.count(old) == (times[0] if times else 1), (source.name, text.count(old), old)
        text = text.replace(old, new)
    target.write_text(text, encoding="utf-8", newline="\n")


def first_plan():
    source, target = P / "QRC_TESTER", A / "first_plan"
    skip = lambda folder, names: {n for n in names if n in ("__pycache__", ".git") or n == "results" and Path(folder) == source}
    shutil.copytree(source, target, ignore=skip)
    readme = target / "README.md"
    text = readme.read_text(encoding="utf-8")
    a, b = text.index("## 7. What is not covered"), text.index("## 8. Licence")
    text = text[:a] + ("## 7. What is not covered\n\n- The new and interim models, the fixed-flank follow-up and the paper's figures are in the folders beside this one\n"
                       "- Later exploratory studies of other questions, the earlier project phases and the ESP32 hardware are not part of the paper\n\n") + text[b:]
    title = "# Quantum Resonator Control: tester package\n"
    assert text.startswith(title)
    text = text.replace(title, "# Models and scores of the first plan\n\nThis folder also works on its own. The guide one level up covers the whole archive. The paper uses the 90 models whose names start with `rl__`; the other models belong to studies that the paper does not report.\n", 1)
    readme.write_text(text, encoding="utf-8", newline="\n")
    manifest = target / "MANIFEST.csv"
    rows = list(csv.reader(open(manifest, newline="", encoding="utf-8")))
    for row in rows[1:]:
        if row[0] == "README.md":
            row[1:] = [str(readme.stat().st_size), sha256(readme)]
        assert sha256(target / row[0]) == row[2], row[0]
    listed = {row[0] for row in rows[1:]} | {"MANIFEST.csv"}
    for path in sorted(target.rglob("*")):          # a reference table that the tester package's own list leaves out
        name = path.relative_to(target).as_posix()
        if path.is_file() and name not in listed:
            print("added to the first plan's list:", name)
            rows.append([name, str(path.stat().st_size), sha256(path)])
    with open(manifest, "w", newline="", encoding="utf-8") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)


def new_models():
    source, target = P / "PAPERFIX_SEEDS", A / "new_models"
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "runner.pid", "STOP", "README.md"))
    for line in (target / "FROZEN.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(" *")
        assert sha256(target / name) == digest, name


def interim_models():
    target = A / "interim_models"
    for probe in ("dither", "rabi"):
        shutil.copytree(D / "runs" / f"rl__{probe}__plain", target / "runs" / f"rl__{probe}__plain", ignore=SKIP)
        copy(D / f"{probe}_advancing_config.json", target / "configs")
    docs = P / "PAPERFIX/docs"
    for name in ("PREREG_AMENDMENT_1.md", "PREREG_AMENDMENT_1.sha256", "amendment_2_revision/PREREG_AMENDMENT_2.md", "amendment_2_revision/PREREG_AMENDMENT_2.sha256",
                 "amendment_2_revision/D_TRAINING_OVERLAP.md", "amendment_2_revision/D_TRAINING_OVERLAP.sha256"):
        copy(docs / name, target / "plans")
    (target / "paired_scores").mkdir()

    def steps(path):          # locked steps (of 180) in each episode, which gives the stored share exactly
        with np.load(path) as z:
            share = z["lock_w1000"]
        whole = np.rint(share * 180)
        assert np.array_equal(whole / 180, share), path
        return whole.astype(np.uint8)
    for probe in ("dither", "rabi", "ramsey_iq"):
        folder = D / "eval" / probe
        conditions = sorted(p.stem.removeprefix("new_s101_") for p in folder.glob("new_s101_*.npz"))
        tests = [c for c in conditions if c != "nom"]
        assert len(tests) == (40 if probe == "ramsey_iq" else 34)
        out = {"seeds": np.arange(101, 111), "conditions": np.array(tests)}
        with ThreadPoolExecutor(12) as pool:
            for name, prefix in (("interim", "new"), ("original", "frozen")):
                found = list(pool.map(steps, [folder / f"{prefix}_s{s}_{c}.npz" for s in range(101, 111) for c in tests]))
                out[f"{name}_one_factor"] = np.stack(found).reshape(10, len(tests), -1)
                out[f"{name}_nominal"] = np.stack(list(pool.map(steps, [folder / f"{prefix}_s{s}_nom.npz" for s in range(101, 111)])))
        np.savez_compressed(target / "paired_scores" / f"{probe}.npz", **out)


def aer():
    target, source = A / "aer_check", P / "PAPERFIX/data_new/A"
    target.mkdir()
    loop, single = {}, {}
    for path in sorted(source.glob("A2_*.npz")):
        probe, arm = re.fullmatch(r"A2_(dither|rabi|ramsey_iq)_(.+)", path.stem).groups()
        key = f"{probe}__" + (f"plain_s{arm[5:]}" if arm.startswith("seed_") else arm)
        with np.load(path) as z:
            for engine in ("aer", "surrogate"):
                share = z[f"{engine}_lock_w1000"]
                loop[f"{key}__{engine}"] = np.rint(share * 180).astype(np.uint8)
                assert np.array_equal(loop[f"{key}__{engine}"] / 180, share)
    channels = {"rabi": ["rabi"], "dither": ["plus", "minus"], "ramsey_iq": ["I", "Q"]}
    for path in sorted(source.glob("A1_*.npz")):
        probe, detuning = re.fullmatch(r"A1_(dither|rabi|ramsey_iq)_(-?\d+)", path.stem).groups()
        with np.load(path) as z:
            for engine in ("aer", "surrogate"):
                counts = z[f"{engine}_counts"].reshape(200, -1)
                for i, channel in enumerate(channels[probe]):
                    single[f"{probe}__{detuning}__{channel}__{engine}"] = counts[:, i] / (1024 // len(channels[probe]))
    np.savez_compressed(target / "loop_lock.npz", **loop)
    np.savez_compressed(target / "single_measurements.npz", **single)


def flank():
    target = A / "flank"
    for path in sorted((PAPER / "run2/data_new").glob("S*")):
        copy(path, target / "data")
    for path in (PAPER / "final_closeout/s2").iterdir():
        copy(path, target / "calibrated")
    for name in ("controllers", "engines", "envs", "qphysics", "qphysics_ext"):
        copy(PAPER / f"run2/code/flank_simulator/{name}.py", target / "simulator")
    copy(PAPER / "run2/code/flank.py", target / "original_scripts")
    copy(PAPER / "final_closeout/s2_control.py", target / "original_scripts")
    for path in (PAPER / "run2/docs/FLANK_PLAN.md", PAPER / "run2/docs/FLANK_PLAN.md.sha256", PAPER / "run2/docs/FLANK_PLAN_ADDENDUM.md", PAPER / "run2/logs/flank_plan_inputs.json",
                 PAPER / "final_closeout/S2_CONTROL_PLAN.md", PAPER / "final_closeout/S2_CONTROL_PLAN.md.sha256"):
        copy(path, target / "plans")


def scripts():
    paper = A / "paper"
    shutil.copytree(SRC / "paper", paper)
    for name in ("T8_independent_seed_comparisons", "T8_independent_seed_per_model", "tier2_A1_fidelity", "tier2_A2_paired", "tier2_D_paired"):
        copy(PAPER / f"run2/tables/supplement/{name}.csv", paper / "reference")
    for name in ("probe_response", "flank_followup", "lock_results", "hill_cells"):
        copy(PAPER / f"run2/tables/{name}.csv", paper / "reference")
    copy(PAPER / "final_closeout/s2/s2_readout_calibration_followup.csv", paper / "reference")
    adapt(HERE / "results_reference.py", paper / "results.py", [
        ('"""Collect every main result of the paper from the raw score files.\n\nRun:  python -B results_reference.py     writes RESULTS_REFERENCE.md\nIt only reads the sealed scores. check_text.py uses the same numbers to check the sections.\n"""',
         '"""Collect every main result of the paper from the raw scores.\n\nRun:  python -B paper/results.py     writes results/RESULTS_REFERENCE.md\n"""'),
        ("from scipy.stats import t as student\n", "from scipy.stats import t as student\n\nfrom stored import stored\n"),
        ("ROOT = HERE.parents[1]\nSEALED = ROOT / \"MiniProject_Sem4/qstudy/results/sealed\"\nEVAL = ROOT / \"PAPERFIX_SEEDS/eval\"\nFLANK = HERE.parent / \"run2/data_new\"\nCALIBRATED = HERE.parent / \"final_closeout/s2\"\n",
         "ROOT = HERE.parent\nEVAL = ROOT / \"new_models/eval\"\nFLANK = ROOT / \"flank/data\"\nCALIBRATED = ROOT / \"flank/calibrated\"\n"),
        ("with np.load(SEALED / f\"{stem}__{c if c[:2] == 'g2' else 'ofat_' + c}.npz\") as z:", "with stored(f\"{stem}__{c if c[:2] == 'g2' else 'ofat_' + c}\") as z:"),
        ("        with np.load(path) as z:\n            assert z[key].shape", "        with (np.load(path) if isinstance(path, Path) else stored(path)) as z:\n            assert z[key].shape"),
        ('SEALED / f"z1__rl__{probe}__plain_s{s}__nom.npz"', 'f"z1__rl__{probe}__plain_s{s}__nom"'), ('SEALED / f"z1__base_ctrl_{stem}__nom.npz"', 'f"z1__base_ctrl_{stem}__nom"'),
        ("Written by `results_reference.py` from the raw score files. Lock in percent, differences in percentage points, 95% intervals in brackets.\",\n         \"Every section of the paper takes its numbers from here. Do not edit by hand.\", \"\"]",
         "Written by `paper/results.py` from the raw scores. Lock in percent, differences in percentage points, 95% intervals in brackets.\", \"\"]"),
        ('    (HERE / "RESULTS_REFERENCE.md")', '    (ROOT / "results").mkdir(exist_ok=True)\n    (ROOT / "results/RESULTS_REFERENCE.md")'),
        ('print("wrote RESULTS_REFERENCE.md")', 'print("wrote results/RESULTS_REFERENCE.md")')])
    source = HERE / "supplement_tables.py"
    text = source.read_text(encoding="utf-8")
    trimmed = text[:text.index("    @staticmethod\n    def check_paired")]
    temporary = paper / "tables.tmp"
    temporary.write_text(trimmed, encoding="utf-8", newline="\n")
    adapt(temporary, paper / "tables.py", [
        ('"""Compute every table of the Supplement from the raw score files.\n\nRun:  python -B supplement_tables.py     writes supplement_tables.md, which build.py places in the Supplement,\n      and compares each table with the project\'s own result tables. It only reads the scores.\n"""',
         '"""Compute Table 3 and Tables S1 to S14 of the paper from the raw scores.\n\nRun:  python -B paper/tables.py     writes results/tables/*.csv and compares the values with the project\'s own result tables\n"""'),
        ("import csv\nimport sys\n", "import csv\nimport re\nimport sys\n"),
        ("from check_text import check, iv as span, n, pts\nfrom results_reference import HERE, JOINT, NOMINAL, ONE, READOUT, ROOT, SEALED, SEEDS, SIGMA, WIDTHS, Scores, interval\n",
         "from results import HERE, JOINT, NOMINAL, ONE, READOUT, ROOT, SEEDS, SETS, SIGMA, WIDTHS, Scores, interval\nfrom stored import stored\n"),
        ('RESCORED = ROOT / "PAPERFIX/data_new/DR_rescore/sealed"          # the sealed DR files were scored under the wrong conditions\nRUN2 = HERE.parent / "run2/tables"\n',
         'REFERENCE, FIRST = HERE / "reference", ROOT / "first_plan/tables"\n'),
        ('def lock(folder, stem, cond):\n    with np.load(folder / f"{stem}__{cond}.npz") as z:\n', 'def lock(stem, cond):\n    with stored(f"{stem}__{cond}") as z:\n'),
        ('                folder = RESCORED if "__DR" in name else SEALED\n', ""), ("pool.submit(lock, folder, ", "pool.submit(lock, "), ("pool.submit(lock, SEALED, ", "pool.submit(lock, "),
        ("self.s, self.table, self.hill = s, {}, s.data", "self.s, self.table, self.rows, self.hill = s, {}, {}, s.data"),
        ("        dash = lambda w, i:", '        self.rows[f"S{number}"] = [head, *body]\n        dash = lambda w, i:'),
        ('RUN2 / "supplement/', 'REFERENCE / "', 3), ('RUN2 / "hill_cells.csv"', 'REFERENCE / "hill_cells.csv"'), ('ROOT / "PAPERFIX/tables/', 'FIRST / "', 3)])
    temporary.unlink()
    with open(paper / "tables.py", "a", encoding="utf-8", newline="\n") as stream:
        stream.write((SRC / "tables_end.py").read_text(encoding="utf-8"))
    adapt(PAPER / "paper_figures/build_data.py", paper / "figure_data.py", [
        ('"""Collect the numbers behind the paper figures from the saved evaluation scores.\n\nReads only. Writes data/*.csv next to this file, then compares them with the verified tables.\nRun:  python -B build_data.py\n"""',
         '"""Collect the numbers behind the paper\'s figures from the raw scores.\n\nRun:  python -B paper/figure_data.py     writes results/figure_data/*.csv\n"""'),
        ("from pathlib import Path\nimport json\n", "from pathlib import Path\nimport sys\n"), ("from scipy.stats import t as student\n", "from scipy.stats import t as student\n\nfrom stored import evaluations, stored\n"),
        ('ROOT = HERE.parents[1]\nSEALED = ROOT / "MiniProject_Sem4/qstudy/results/sealed"\nNEW = ROOT / "PAPERFIX_SEEDS/eval"\nRUN2 = ROOT / "PAPERFIX_MANUSCRIPT/run2/tables"\nCALIBRATED = ROOT / "PAPERFIX_MANUSCRIPT/final_closeout/s2/s2_readout_calibration_followup.csv"\nOUT = HERE / "data"\n',
         'ROOT = HERE.parent\nNEW = ROOT / "new_models/eval"\nREFERENCE = HERE / "reference"\nOUT = ROOT / "results/figure_data"\nsys.path.append(str(ROOT / "first_plan/qstudy"))\nimport stress\n'),
        ('found = sorted(p.stem.split("__")[-1] for p in SEALED.glob("z1__base_ctrl_bayes_nominal_dither__*.npz"))', 'found = sorted(name.split("__")[-1] for name in evaluations() if name.startswith("z1__base_ctrl_bayes_nominal_dither__"))'),
        ('SEALED / f"z1__base_ctrl_{name}__{c}.npz")', 'f"z1__base_ctrl_{name}__{c}")'), ('SEALED / f"z1__rl__{probe}__plain_s{s}__{c}.npz")', 'f"z1__rl__{probe}__plain_s{s}__{c}")'),
        ("        with np.load(path) as f:\n", "        with stored(path) as f:\n"),
        ('    cfg = json.loads((SEALED / f"z1__base_ctrl_bayes_nominal_dither__g2_sigmaRO_{value}.json").read_text(encoding="utf-8-sig"))["cfg"]\n', '    cfg = stress.cond_cfg(f"g2_sigmaRO_{value}")\n'),
        ('RUN2 / "supplement/', 'REFERENCE / "', 2), ('RUN2 / "', 'REFERENCE / "', 3), ("pd.read_csv(CALIBRATED)", 'pd.read_csv(REFERENCE / "s2_readout_calibration_followup.csv")'),
        ("    OUT.mkdir(exist_ok=True)", "    OUT.mkdir(parents=True, exist_ok=True)")])
    figures = PAPER / "paper_figures/make_figures.py"
    text = figures.read_text(encoding="utf-8")
    a, b = text.index('    parts = [f"## Figure {i}'), text.index('    print("\\n".join(["Layout problems:"')
    adapt(figures, paper / "make_figures.py", [
        (text[a:b], ""), ('"""Draw the results figures of the paper from data/*.csv (see build_data.py).\n\nRun:  python -B make_figures.py\nOutput: figures/*.pdf (vector) and figures/*.png (600 dpi), plus CAPTIONS.md with numbers read from the data.\n"""',
                          '"""Draw the figures of the paper from results/figure_data (run figure_data.py first).\n\nRun:  python -B paper/make_figures.py     writes results/figures/*.pdf (vector) and *.png (600 dpi)\n"""'),
        ('DATA, OUT = HERE / "data", HERE / "figures"', 'DATA, OUT = HERE.parent / "results/figure_data", HERE.parent / "results/figures"'), ("    OUT.mkdir(exist_ok=True)", "    OUT.mkdir(parents=True, exist_ok=True)")])
    shutil.copytree(SRC / "checks", A / "checks", ignore=SKIP)


def top():
    for path in (SRC / "top").iterdir():
        copy(path, A)
    copy(SRC / "PACKAGE_README.md", BUILD, "README.md")
    for name in ("requirements.txt", "LICENSE"):
        copy(P / "QRC_TESTER" / name, A)
    study = P / "MiniProject_Sem4/qstudy"
    copy(study / "docs/tuning.md", A / "records")
    copy(study / "tune_pid.py", A / "records")
    copy(P / "PAPERFIX/docs/CORRECTION_DR_2026-12-23.md", A / "records")
    plans = [("First plan", "first_plan/qstudy/PREREG.md", "2026-10-15", "original models, eight comparisons", "first_plan/qstudy/PREREG.sha256"),
             ("Amendment 1", "interim_models/plans/PREREG_AMENDMENT_1.md", "2026-11-29", "interim dither models (section D)", "interim_models/plans/PREREG_AMENDMENT_1.sha256"),
             ("Amendment 2", "interim_models/plans/PREREG_AMENDMENT_2.md", "2026-11-30", "interim models of all three probes (section D)", "interim_models/plans/PREREG_AMENDMENT_2.sha256"),
             ("Flank plan", "flank/plans/FLANK_PLAN.md", "2026-12-06", "fixed flank follow-up", "flank/plans/FLANK_PLAN.md.sha256"),
             ("Calibration plan", "flank/plans/S2_CONTROL_PLAN.md", "2026-12-06", "repeat with the true readout error", "flank/plans/S2_CONTROL_PLAN.md.sha256"),
             ("Second plan", "new_models/ANALYSIS_PLAN.md", "2026-12-23", "new models, four comparisons", "new_models/FROZEN.sha256")]
    with open(A / "PLANS.csv", "w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(["plan", "file", "fixed_on", "sha256", "covers"])
        for name, file, date, covers, record in plans:
            digest = sha256(A / file)
            assert digest in (A / record).read_text(encoding="utf-8-sig"), (file, record)
            out.writerow([name, file, date, digest, covers])


def publish_tables():
    """Run the packaged scripts, compare what they write with the manuscript, and store it as the published version."""
    import os
    environment = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    for script in ("tables", "recompute", "figure_data", "make_figures"):
        done = subprocess.run([sys.executable, "-B", str(A / f"paper/{script}.py")], capture_output=True, text=True, encoding="utf-8", env=environment)
        print(done.stdout.rstrip())
        assert done.returncode == 0, done.stderr[-3000:]
    results = A / "results"
    clean = lambda c: re.sub(r"\^a\^|\*", "", c).replace("^−", "^−").replace("^ ", " ").strip().rstrip("^")
    manuscript = (HERE / "supplement_tables.md").read_text(encoding="utf-8") + (HERE / "4_results.md").read_text(encoding="utf-8")
    lines = {tuple(clean(c) for c in line.strip().strip("|").split("|")) for line in manuscript.splitlines() if line.startswith("|") and not line.startswith("|:")}
    count = 0
    for path in sorted((results / "tables").glob("*.csv")):
        for row in list(csv.reader(open(path, newline="", encoding="utf-8")))[1:]:
            options = [tuple(row), ("", *row[1:])]
            assert any(o in lines for o in options), (path.name, row)
            count += 1
    print(f"{count} table rows equal the manuscript's")
    figures = PAPER / "paper_figures"
    for path in (figures / "data").glob("*.csv"):
        assert path.read_text(encoding="utf-8").split() == (results / "figure_data" / path.name).read_text(encoding="utf-8").split(), path.name
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    for path in (figures / "figures").glob("*.png"):
        assert np.array_equal(np.asarray(Image.open(path)), np.asarray(Image.open(results / "figures" / path.name))), path.name
    print("figure data and images equal the manuscript's")
    shutil.copytree(results / "tables", A / "paper/tables")
    shutil.copytree(results / "figure_data", A / "paper/figure_data")
    shutil.copytree(figures / "figures", A / "paper/figures")
    shutil.rmtree(results)


def manuscript():
    target = BUILD / "1_manuscript"
    for name in ("Manuscript", "Supplement"):
        copy(HERE / f"{name}.docx", target)
        copy(HERE / f"latex/{name}.pdf", target)
        copy(HERE / f"latex/{name}.tex", target / "latex")
    for path in sorted([HERE / "latex/references.bib", HERE / "latex/sn-jnl.cls", HERE / "latex/sn-basic.bst", *(HERE / "latex").glob("*.bbl"), *(HERE / "latex").glob("Fig[1-7].pdf")]):
        copy(path, target / "latex")
    copy(HERE / "package_src/LICENCE_OF_THE_MANUSCRIPT.md", target)
    for path in sorted((PAPER / "paper_figures/figures").iterdir()):
        copy(path, target / "figures", f"Fig{path.stem[3]}{path.suffix}")


def manifest():
    files = sorted(p for p in A.rglob("*") if p.is_file() and p.name not in ("MANIFEST.csv", "CITATION.cff") or p == A / "first_plan/MANIFEST.csv")
    with open(A / "MANIFEST.csv", "w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(["path", "bytes", "sha256"])
        out.writerows([p.relative_to(A).as_posix(), p.stat().st_size, sha256(p)] for p in files)
    print(len(files), "files,", round(sum(p.stat().st_size for p in files) / 1e6), "MB")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    assert not BUILD.exists(), f"{BUILD} is left from an earlier attempt; look at it and remove it first"
    BUILD.mkdir()
    A.mkdir()
    with ThreadPoolExecutor(5) as pool:
        for job in [pool.submit(f) for f in (first_plan, new_models, interim_models, aer, flank)]:
            job.result()
    scripts(), top(), publish_tables(), manuscript(), manifest()
    if TARGET.exists():
        assert (TARGET / "2_data_and_code/MANIFEST.csv").is_file(), f"{TARGET} was not made by this script"
        for path in TARGET.rglob("*"):          # some copies kept the read-only mark of their originals
            path.chmod(0o666 if path.is_file() else 0o777)
        shutil.rmtree(TARGET)
    BUILD.rename(TARGET)
    print("ready:", TARGET)


if __name__ == "__main__":
    main()
