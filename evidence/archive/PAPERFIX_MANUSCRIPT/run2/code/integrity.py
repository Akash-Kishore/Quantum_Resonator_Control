
"""Read-only validation of protected data, repositories, and loose Git objects."""
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import zlib

from run_all import ROOT, PROJECTS as P, LOGS, STATE, Blocked, IST, git, load, now, replace, save, sha

PAPER = P / "PAPERFIX"
GRID = P / "PAPERFIX_GRID"
FIGS = P / "PAPERFIX_FIGS"
BACKUP = Path("D:/Projects/PROTECTED_BACKUP_20261201")
FIGS_BACKUP = Path("D:/Projects/PAPERFIX_FIGS_20261202")
OLD = ("_LEGACY_MiniProject_Sem4", "_AUDIT_INDEPENDENT_20261127")
INDEX = PAPER / "docs/PAPER_EVIDENCE_INDEX.md"
PACKAGE = PAPER / "paper_package/MANIFEST.csv"
GRID_REPORT = GRID / "docs/ANALYSIS_REPORT.md"
PREVIOUS = ROOT.parent / "logs/preflight.json"
PRESERVATION = PAPER / "logs/preservation_snapshot_before.json"
FIGS_CLOSEOUT = FIGS / "logs/closeout.json"
EXPECTED_TAG = "b17bbb45092d0fa044ddedde98f07cc44a4064c0"
EXPECTED_INDEX = "30fd6e17ab470f12e96943935126f54da8304db135433e307c547800a7e13fb5"
OBJECT_NAME = re.compile("[0-9a-f]{40}")


def key(path):
    return os.path.normcase(os.path.abspath(path))


def birth(info):
    return getattr(info, "st_birthtime_ns", info.st_ctime_ns)


def iso(ns):
    return datetime.fromtimestamp(ns / 1e9, IST).isoformat(timespec="microseconds")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def repo_dir(path):
    dot = path / ".git"
    if dot.is_dir():
        return dot
    reference = dot.read_text(encoding="utf-8").strip()
    assert reference.startswith("gitdir: "), str(dot)
    return (path / reference[8:]).resolve()


def content_and_metadata(root, *, include_git):
    pending = [root]
    while pending:
        folder = pending.pop()
        with os.scandir(folder) as stream:
            entries = sorted(stream, key=lambda e: e.name)
        children = []
        for entry in entries:
            if not include_git and entry.name == ".git":
                continue
            if entry.is_dir():
                if not entry.is_symlink() and not entry.is_junction():
                    children.append(entry.path)
            else:
                yield Path(entry.path), entry.stat(follow_symlinks=False)
        pending.extend(reversed(children))


def loose_result(path):
    named = path.parent.name + path.name
    verifier = hashlib.sha1(usedforsecurity=False)
    decompressor = zlib.decompressobj()
    header = b""
    size = 0
    try:
        with path.open("rb") as stream:
            while block := stream.read(65536):
                while block:
                    data = decompressor.decompress(block, max_length=2**20)
                    verifier.update(data)
                    size += len(data)
                    if b"\0" not in header:
                        header = (header + data)[:96]
                    block = decompressor.unconsumed_tail
        kind, n = header.split(b"\0", 1)[0].decode("ascii").split(" ")
        actual = verifier.hexdigest()
        valid = (decompressor.eof and not decompressor.unused_data and actual == named
                 and size - header.index(b"\0") - 1 == int(n)
                 and kind in {"blob", "tree", "commit", "tag"})
        return dict(type=kind, object_id=actual, valid=valid)
    except (ValueError, UnicodeError, zlib.error) as error:
        return dict(type="unreadable", object_id=None, valid=False, reason=str(error))


def repo_state(path):
    metadata = repo_dir(path)
    common = metadata / "commondir"
    if common.is_file():
        common = (metadata / common.read_text().strip()).resolve()
    else:
        common = metadata
    def digest(file):
        return sha(file) if file.is_file() else None
    get = lambda *args: git(path, "-c", "core.fsmonitor=false", *args, metadata=metadata)
    return {
        "head": get("rev-parse", "HEAD"),
        "head_file_sha256": digest(metadata / "HEAD"),
        "refs": get("for-each-ref", "--format=%(refname) %(objectname) %(symref)").splitlines(),
        "index_sha256": digest(metadata / "index"),
        "packed_refs_sha256": digest(common / "packed-refs"),
        "tracked_status": get("status", "--porcelain=v1", "--untracked-files=no").splitlines(),
    }, common


def record_objects(object_dirs, first_paths, cutoff, first_command, driver):
    cache_path = ROOT / "tmp/object_checkpoint.jsonl"
    cached = {}
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cached[key(row["path"])] = row
    rows = {}
    changes = []
    already = set()
    def check(path, repo):
        normalized = key(path)
        if normalized in already:
            return
        already.add(normalized)
        if not path.is_file():
            if path in first_paths:
                changes.append(dict(path=str(path), issue="Previously flagged loose object is missing"))
            return
        info = path.stat()
        if info.st_mtime_ns <= cutoff and path not in first_paths:
            return
        identity = [info.st_size, birth(info), info.st_mtime_ns]
        prior = cached.get(normalized)
        details = (dict(type=prior["type"], valid=prior["valid"], object_id=prior["object_id"])
                   if prior and prior["identity"] == identity else loose_result(path))
        row = dict(path=str(path), repository=str(repo), identity=identity,
                   creation_time=iso(birth(info)), last_write=iso(info.st_mtime_ns),
                   classification="freshened" if birth(info) < cutoff else "new",
                   before_first_command=info.st_mtime_ns < first_command, **details)
        rows[normalized] = row
        if not details["valid"]:
            changes.append(dict(path=str(path), issue="Loose Git object failed zlib/header/SHA-1 validation",
                                expected=path.parent.name + path.name, observed=details))
        return row if not prior or prior["identity"] != identity else None

    for path in first_paths:
        check(path, P)
    save(LOGS / "initial_objects.json", list(rows.values()))
    chunk = int(os.environ.get("PAPERFIX_CHUNK", "500"))
    from concurrent.futures import ThreadPoolExecutor
    from itertools import islice

    def candidates():
        visited_objects_dirs = set()
        for repo, directory in object_dirs.items():
            normalized = key(directory)
            if normalized in visited_objects_dirs or not directory.is_dir():
                continue
            visited_objects_dirs.add(normalized)
            for bucket in sorted(directory.iterdir()):
                if len(bucket.name) != 2 or not bucket.is_dir():
                    continue
                for path in sorted(bucket.iterdir()):
                    if OBJECT_NAME.fullmatch(bucket.name + path.name):
                        yield path, repo

    with ThreadPoolExecutor(max_workers=16) as executor:
        with cache_path.open("a", encoding="utf-8", newline="\n") as checkpoint:
            paths = candidates()
            while jobs := list(islice(paths, chunk)):
                updates = executor.map(lambda item: check(*item), jobs)
                checkpoint.writelines(json.dumps(row, ensure_ascii=True) + "\n" for row in updates if row)
                checkpoint.flush()
                driver.progress = f"{len(rows):,} loose objects checked"
    return list(rows.values()), changes


def historic_hash(path, mode):
    if mode == "full":
        return sha(path)
    if mode == "edges_1m":
        block = 2**20
        with path.open("rb") as stream:
            prefix = stream.read(block)
            stream.seek(-block, os.SEEK_END)
            return hashlib.sha256(prefix + stream.read(block)).hexdigest()
    raise ValueError("Unsupported preservation hash mode " + str(mode))


def check_content(roots, cutoff, figs, driver):
    historical = load(PRESERVATION)["files"]
    by_tree = {}
    for row in historical:
        by_tree.setdefault(row["tree"], {})[row["path"].replace("\\", "/").casefold()] = row
    del historical
    packaged = {}
    for row in csv_rows(PACKAGE):
        packaged[key(PACKAGE.parent / row["path"])] = row["sha256"]
        source = row["source_path"].split(" + ", 1)[0]
        candidate = PAPER / source
        if source and Path(row["path"]).name.casefold()==candidate.name.casefold() and candidate.is_file():
            packaged.setdefault(key(candidate), row["sha256"])
    trusted = {key(INDEX): EXPECTED_INDEX, key(PACKAGE): figs["package_manifest"],
               key(GRID_REPORT): figs["grid_report"]}
    for record in load(PREVIOUS)["ReadOnlyFingerprints"]:
        trusted[key(record["Path"])] = record["SHA256"]
    for row in csv_rows(GRID / "data/raw_inputs.csv"):
        trusted.setdefault(key(row["path"]), row["sha256"])
    alerts, stats, trusted_late = [], {}, {}
    cache_path = ROOT / "tmp/content_checkpoint.jsonl"
    cached = {}
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cached[str(row[0])] = row[1:]
    chunk = int(os.environ.get("PAPERFIX_CHUNK", "500"))

    for root in roots:
        driver.progress = f"Scanning protected content in {root.name}"
        driver.beat()
        baseline = by_tree.get(root.name, {})
        seen = set()
        metadata = hashlib.sha256()
        report = stats[root.name] = dict(files=0, late_files=0, full_or_edge_compared=0,
                                        unlisted=0, mismatch=0)
        if root.name in figs["protected_working_trees"]:
            for path, info in content_and_metadata(root, include_git=True):
                relative = path.relative_to(root).as_posix()
                row = (relative, info.st_size, info.st_mtime_ns, birth(info), info.st_file_attributes)
                metadata.update((json.dumps(row, ensure_ascii=True) + "\n").encode("ascii"))
        archived_metadata = figs["protected_working_trees"].get(root.name, {}).get("timestamp_sha256")
        report["archived_metadata_match"] = (metadata.hexdigest() == archived_metadata
                                             if archived_metadata else None)
        from concurrent.futures import ThreadPoolExecutor
        pending = []
        tasks = []

        def hash_file(item):
            path, relative, info, saved, normalized, old_size, mode = item
            expected = saved["sha256"] if saved else trusted.get(normalized, packaged.get(normalized))
            if not expected and root == FIGS:
                replica = FIGS_BACKUP / relative
                if replica.is_file() and relative != "logs/backup_verification.json":
                    expected = sha(replica)
            signature = [info.st_size, info.st_mtime_ns, birth(info), mode]
            previous = cached.get(normalized)
            digest = previous[1] if previous and previous[0] == signature else historic_hash(path, mode)
            return item, expected, signature, digest, (not previous or previous[0] != signature)

        def collect(batch, workers, checkpoint):
            for item, expected, signature, digest, changed in workers.map(hash_file, batch):
                path, relative, info, saved, normalized, old_size, mode = item
                trusted_late[normalized] = [signature, digest]
                if changed:
                    pending.append([normalized, signature, digest])
                if expected and digest == expected and (old_size is None or info.st_size == old_size):
                    report["full_or_edge_compared"] += 1
                elif expected:
                    alerts.append(dict(path=str(path), issue="Protected file size or hash mismatch",
                                       expected=expected, observed=digest, expected_size=old_size,
                                       observed_size=info.st_size))
                    report["mismatch"] += 1
                else:
                    report["unlisted"] += 1
                    if archived_metadata and not report["archived_metadata_match"]:
                        alerts.append(dict(path=str(path), issue="Post-cutoff file has no historical SHA-256 and bundle metadata changed",
                                           observed=digest))
            checkpoint.writelines(json.dumps(row) + "\n" for row in pending)
            checkpoint.flush()
            pending.clear()
            driver.progress = f"Hashing {root.name}: {report['files']:,} files scanned"

        with ThreadPoolExecutor(max_workers=12) as workers, cache_path.open("a", encoding="utf-8", newline="\n") as checkpoint:
            for path, info in content_and_metadata(root, include_git=False):
                relative = path.relative_to(root).as_posix()
                folded = relative.casefold()
                seen.add(folded)
                report["files"] += 1
                saved = baseline.get(folded)
                normalized = key(path)
                old_size = saved["size"] if saved else None
                if info.st_mtime_ns <= cutoff and (old_size is None or old_size == info.st_size):
                    if baseline and not saved and not report["archived_metadata_match"]:
                        alerts.append(dict(path=str(path), issue="File absent from historical baseline"))
                        report["unlisted"] += 1
                    continue
                report["late_files"] += (info.st_mtime_ns > cutoff)
                mode = saved["hash_mode"] if saved else "full"
                tasks.append((path, relative, info, saved, normalized, old_size, mode))
                if len(tasks) >= chunk:
                    collect(tasks, workers, checkpoint)
                    tasks.clear()
            collect(tasks, workers, checkpoint)
        for relative, saved in baseline.items():
            if relative not in seen and ".git" not in Path(relative).parts:
                current = root / saved["path"]
                if not current.is_file():
                    alerts.append(dict(path=str(current), issue="Manifest-listed protected file missing",
                                       expected=saved["sha256"]))
                    report["mismatch"] += 1
    return alerts, stats, trusted_late


def audit(stage, driver):
    previous = load(PREVIOUS)
    frozen = load(FIGS_CLOSEOUT)["snapshot"]
    first_log = (LOGS / "commands.log").open(encoding="utf-8")
    with first_log:
        first_command = int(datetime.fromisoformat(first_log.readline().split()[0]).timestamp() * 1e9)
    cutoff = int(datetime.fromisoformat(previous["Cutoff"]).timestamp() * 1e9)
    git_archive = load(PAPER / "logs/integrity_final_git.json")
    first_paths = [Path(row["Path"]) for row in next(
        entry["Latest"] for entry in previous["TimestampScan"] if entry["Root"] == ".git")]
    repos = {P: frozen["outer_git_state"]}
    repos.update({P / name: report for name, report in frozen["nested_git"].items()})
    first = load(LOGS / "integrity_start.json", {})
    roots = sorted(path for path in P.iterdir() if path.is_dir() and (
        path.name in (*OLD, "PAPERFIX", "PAPERFIX_GRID", "PAPERFIX_FIGS", "AI-Vault", "GLM Chat Exports")
        or path.name.startswith("MiniProject_Sem4")))
    for root in roots:
        for directory, subdirs, files in os.walk(root):
            if ".git" in subdirs or ".git" in files:
                repos.setdefault(Path(directory), {})
            if ".git" in subdirs:
                subdirs.remove(".git")
    object_dirs = {}
    git_reports = {}
    alerts = []
    for path, expected in repos.items():
        try:
            observed, common = repo_state(path)
        except Exception as error:
            alerts.append(dict(path=str(path / ".git"), issue="Could not inspect Git state", observed=str(error)))
            continue
        object_dirs.setdefault(path, common / "objects")
        for known in git_archive.values():
            if not known.get("path") or key(known["path"]) != key(path):
                continue
            old_head = known.get("head") or known.get("observed", {}).get("head")
            if old_head and old_head.strip() != observed["head"]:
                alerts.append(dict(path=str(path / ".git/HEAD"), issue="Preserved HEAD differs",
                                   expected=old_head.strip(), observed=observed["head"]))
        baseline = dict(first.get("git", {}).get(str(path), {}), **expected)
        for field in ("head", "head_file_sha256", "refs", "index_sha256",
                      "packed_refs_sha256", "tracked_status"):
            if field in baseline and observed[field] != baseline[field]:
                alerts.append(dict(path=str(path / ".git"), issue=f"Git {field} differs",
                                   expected=baseline[field], observed=observed[field]))
        git_reports[str(path)] = observed
    loose, object_alerts = record_objects(object_dirs, first_paths, cutoff, first_command, driver)
    alerts.extend(object_alerts)
    content_alerts, stats, hashes = check_content(roots, cutoff, frozen, driver)
    alerts.extend(content_alerts)
    started_hashes = load(ROOT / "tmp/start_content.json", {})
    if stage == "start" and not started_hashes:
        save(ROOT / "tmp/start_content.json", hashes)
    else:
        for path in started_hashes.keys() | hashes.keys():
            if started_hashes.get(path) != hashes.get(path):
                alerts.append(dict(path=path, issue="Post-cutoff protected file changed during run2",
                                   expected=started_hashes.get(path), observed=hashes.get(path)))
    manifests = {str(path): sha(path) for path in (INDEX, PACKAGE, GRID_REPORT,
                  FIGS / "FIGURE_CATALOG.csv", FIGS_CLOSEOUT, GRID / "logs/closeout.json")}
    manifests["frozen_tag"] = git(PAPER / "code", "rev-parse", "paperfix-final-20261201^{commit}")
    expected_manifests = {str(INDEX): EXPECTED_INDEX, str(PACKAGE): frozen["package_manifest"],
                          str(GRID_REPORT): frozen["grid_report"], "frozen_tag": EXPECTED_TAG}
    expected_manifests.update(first.get("manifests", {}))
    for path, expected in expected_manifests.items():
        if manifests.get(path) != expected:
            alerts.append(dict(path=path, issue="Frozen manifest or tag differs",
                               expected=expected, observed=manifests.get(path)))
    output = LOGS / f"integrity_{stage}.json"
    save(output, dict(time=now(), cutoff=previous["Cutoff"], tier0=alerts,
         tier1_count=sum(row["valid"] for row in loose), new_loose=sum(
             row["classification"] == "new" and row["valid"] for row in loose),
         preceding_commands=sum(row["before_first_command"] and row["valid"] for row in loose),
         first_two=[row for row in loose if key(row["path"]) in {key(p) for p in first_paths}],
         git=git_reports, content=stats, manifests=manifests))
    columns = ("path", "repository", "creation_time", "last_write", "classification", "type",
               "object_id", "before_first_command", "valid")
    inventory = LOGS / f"loose_objects_{stage}.csv"
    with inventory.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(loose)
    deviations = ROOT / "docs/DEVIATIONS.md"
    if not deviations.exists():
        replace(deviations, "# Verified loose Git object deviations\n")
    with deviations.open("a", encoding="utf-8") as stream:
        stream.write(f"\n## {stage} ({now()})\n\n"
                     f"{sum(row['valid'] for row in loose):,} loose objects passed zlib, Git header and SHA-1 checks. "
                     f"See [the per-object inventory](../logs/{inventory.name}).\n\n")
        for row in loose:
            if key(row["path"]) in {key(path) for path in first_paths}:
                text = "predates the first logged command" if row["before_first_command"] else "follows the first logged command"
                stream.write(f"- {row['path']} · {row['classification']} {row['type']} · "
                             f"created {row['creation_time']} · written {row['last_write']} · "
                             f"{text} · {'VERIFIED' if row['valid'] else 'INVALID'}\n")
    if alerts:
        alert = ROOT / "docs/INTEGRITY_ALERT.md"
        if not alert.exists():
            replace(alert, "# Tier 0 integrity alert\n")
        with alert.open("a", encoding="utf-8") as stream:
            stream.write(f"\n- {stage}: {len(alerts):,} finding(s). Exact paths, expected state "
                         f"and observations are in [the audit log](../logs/{output.name}).\n")
    return [output, inventory]


def source(path):
    """Resolve an affected historical source only through a full D: manifest hash."""
    path = Path(path)
    name = key(path)
    alerts = [item for audit_file in LOGS.glob("integrity_*.json")
              for item in load(audit_file, {}).get("tier0", [])]
    if name not in {key(item["path"]) for item in alerts}:
        return path
    try:
        relative = path.relative_to(P)
    except ValueError:
        raise Blocked(f"Tier 0 source cannot be resolved through the backup: {path}")
    manifest = BACKUP / "PROTECTED_BACKUP_MANIFEST.csv"
    if manifest.is_file():
        candidate = BACKUP / relative
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if key(BACKUP / row["tree"] / row["path"]) != key(candidate):
                    continue
                if row["hash_mode"] == "full" and candidate.is_file() and sha(candidate) == row["sha256"]:
                    return candidate
                break
    raise Blocked(f"Tier 0 source has no full-SHA-256 verified D: replacement: {path}")

