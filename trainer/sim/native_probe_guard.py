"""Fail closed after isolated CH-0.7 execution, before counting any result."""
from pathlib import Path
import re


def runtime_faults(folder):
    faults = []
    for name in ("unity-player.log", "ws_train.log", "LogOutput.log"):
        path = Path(folder) / name
        if not path.is_file() or not path.stat().st_size:
            faults.append((name, 0, "missing log"))
            continue
        with path.open(encoding="utf-8-sig", errors="replace") as stream:
            for line_no, line in enumerate(stream, 1):
                match = re.search(r"\b(?:[A-Za-z0-9_.]*Exception:|Crash!!!|SYNC_ABORT|MIXED_REJECT|COUNTER_NULL)", line)
                if match:
                    faults.append((name, line_no, match.group()))
    return faults
