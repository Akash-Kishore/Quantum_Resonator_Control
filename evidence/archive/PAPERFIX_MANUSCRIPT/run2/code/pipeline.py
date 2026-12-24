
"""Ordered manuscript stages and closeout."""
import importlib.util
from pathlib import Path
import time

from run_all import ROOT, LOGS, STATE, Blocked, commit, now, replace, sha
from integrity import audit

CODE = ROOT / "code"


def plan(driver):
    source = CODE / "plan_text.md"
    output = ROOT / "docs/ANALYSIS_PLAN_FINAL.md"
    replace(output, source.read_text(encoding="utf-8"))
    sha_file = output.with_suffix(".md.sha256")
    replace(sha_file, sha(output) + "  ANALYSIS_PLAN_FINAL.md\n")
    plan_hash_in_repo = CODE / "ANALYSIS_PLAN_FINAL.sha256"
    replace(plan_hash_in_repo, sha_file.read_text(encoding="utf-8"))
    commit_hash = commit("Prespecify retrospective analysis before computation",
        ["plan_text.md", "ANALYSIS_PLAN_FINAL.sha256", "run_all.py", "launch.py",
         "integrity.py", "pipeline.py", "source_access.py"])
    receipt = ROOT / "docs/ANALYSIS_PLAN_FINAL.commit"
    replace(receipt, commit_hash + "\n")
    return [output, sha_file, receipt]


def stage(name, func):
    def run(driver):
        path = CODE / (name + ".py")
        deadline = time.monotonic() + 3600
        while not path.is_file():
            if time.monotonic() > deadline:
                raise Blocked(f"Stage implementation {path.name} unavailable")
            driver.progress = "Waiting for " + path.name + " implementation"
            time.sleep(1)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, func)(driver)
    return run


def build():
    def unit(file, method, needs=(), heavy=False):
        return {"run": stage(file, method), "needs": needs, "heavy": heavy,
                "inputs": lambda: [CODE / (file + ".py")]}
    return {
        "A1_initial_integrity": {"run": lambda driver: audit("start", driver), "inputs": lambda: [CODE / "integrity.py"]},
        "A2_committed_plan": {"run": plan, "inputs": lambda: [CODE / "plan_text.md"]},
        "A3_raw_extraction": unit("analysis", "extract", ("A1_initial_integrity", "A2_committed_plan"), True),
        "A3_integrity_after_raw": {"run": lambda driver: audit("after_raw", driver), "inputs": lambda: [CODE / "integrity.py"]},
        "A3_A6_recomputation": unit("analysis", "analyze", ("A3_raw_extraction",), True),
        "A7_hill_climb": unit("analysis", "hill", ("A3_A6_recomputation",)),
        "A7_integrity_after_raw": {"run": lambda driver: audit("after_hill", driver), "inputs": lambda: [CODE / "integrity.py"]},
        "A8_probe_information": unit("publication", "physics", ("A1_initial_integrity", "A2_committed_plan")),
        "A9_figures": unit("publication", "figures", ("A3_A6_recomputation", "A8_probe_information"), True),
        "A11_references": unit("references", "run"),
        "A12_supplement": unit("publication", "supplement", ("A1_initial_integrity",)),
        "A10_number_ledger": unit("publication", "ledger", ("A3_A6_recomputation", "A12_supplement")),
        "A13_verify": unit("publication", "verify", ("A9_figures", "A10_number_ledger")),
        "B1_plan": unit("flank", "plan", ("A2_committed_plan", "A3_raw_extraction", "A3_A6_recomputation", "A8_probe_information")),
        "B2_simulator_tests": unit("flank", "test", ("B1_plan",)),
        "B3_pilot": unit("flank", "pilot", ("B2_simulator_tests",), True),
        "B4_fixed_controller_runs": unit("flank", "evaluate", ("B3_pilot",), True),
        "B5_followup_analysis": unit("flank", "analyze", ("B4_fixed_controller_runs",), True),
        "final_integrity": {"run": lambda driver: audit("finish", driver), "inputs": lambda: [CODE / "integrity.py"]},
        "final_report": dict(unit("closeout", "report"), inputs=lambda:[CODE / "closeout.py", LOGS / "flank_result.json", LOGS / "integrity_finish.json", LOGS / "verification.json"]),
        "backup": unit("closeout", "backup", ("final_report",)),
    }


def finalize(driver):
    if not (ROOT / "docs/FINAL_REPORT.md").is_file():
        raise RuntimeError("Closeout did not write FINAL_REPORT.md")
    from closeout import BACKUP, finish
    from run_all import load
    marker = STATE / "DONE"
    if not marker.is_file() or marker.stat().st_mtime_ns < (ROOT / "docs/FINAL_REPORT.md").stat().st_mtime_ns:
        finish(driver)
        timestamp = f"Closed {now()}\n"
        receipt = load(LOGS / "backup_verification.json", {})
        if receipt.get("verdict") == "MATCH":
            (BACKUP / "run2/state/DONE").write_text(timestamp,encoding="utf-8",newline="\n")
            assert (BACKUP / "run2/state/DONE").read_text(encoding="utf-8") == timestamp
        replace(marker, timestamp)

