
"""Cache the latest integrity routing map for bulk reads."""
from pathlib import Path
import csv
import threading
import time

from integrity import BACKUP, P, key
from run_all import LOGS, Blocked, load, sha

_lock=threading.Lock()
_signature=None
_affected=set()
_backups=None
_last_check=0


def source(path):
    global _signature,_affected,_backups,_last_check
    path=Path(path)
    actual=key(path)
    with _lock:
        current=time.monotonic()
        if current-_last_check>=3:
            reports=sorted(LOGS.glob("integrity_*.json"))
            timestamp=tuple((report,report.stat().st_mtime_ns) for report in reports)
            if _signature!=timestamp:
                _affected={key(item["path"]) for report in reports
                           for item in load(report,{}).get("tier0",[])}
                _signature=timestamp
            _last_check=current
        if actual not in _affected:
            return path
        if _backups is None:
            _backups={}
            catalog=BACKUP/"PROTECTED_BACKUP_MANIFEST.csv"
            if catalog.is_file():
                with catalog.open(encoding="utf-8-sig",newline="") as stream:
                    _backups={key(P/row["tree"]/row["path"]):(BACKUP/row["tree"]/row["path"],row["sha256"])
                              for row in csv.DictReader(stream) if row["hash_mode"]=="full"}
        replacement=_backups.get(actual)
    if replacement and replacement[0].is_file() and sha(replacement[0])==replacement[1]:
        return replacement[0]
    raise Blocked(f"Tier 0 source has no full-SHA-256 verified D: replacement: {path}")

