# WHY: RUA's /state has no servo voltage or temperature; the controller writes
# them to its trace each cycle. Both stations run from one RUA checkout and share
# a trace folder, so each arm's trace is the live one whose joints match its own.
import json
import time
from collections.abc import Sequence
from pathlib import Path

TAIL_BYTES = 16_384
JOINT_MATCH_RADIANS = 0.005
LIVE_TRACE_SECONDS = 3.0


def latest_row(path: Path) -> dict[str, object] | None:
    try:
        with path.open("rb") as trace:
            trace.seek(0, 2)
            size = trace.tell()
            trace.seek(max(0, size - TAIL_BYTES))
            lines = trace.read().decode(errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            return row
    return None


def _joints_match(row: dict[str, object] | None, joints: Sequence[float]) -> bool:
    positions = row.get("positions") if row else None
    if not isinstance(positions, list) or len(positions) < len(joints):
        return False
    return all(
        abs(float(position) - joint) <= JOINT_MATCH_RADIANS
        for position, joint in zip(positions, joints, strict=False)
    )


def trace_for_arm(candidates: Sequence[Path], joints: Sequence[float]) -> Path | None:
    matches = [path for path in candidates if _joints_match(latest_row(path), joints)]
    return matches[0] if len(matches) == 1 else None


def live_traces(folder: Path) -> list[Path]:
    cutoff = time.time() - LIVE_TRACE_SECONDS
    return [path for path in folder.glob("*.jsonl") if path.stat().st_mtime >= cutoff]


def arm_reading(
    folder: Path, joints: Sequence[float] | None
) -> dict[str, object] | None:
    if not joints:
        return None
    trace = trace_for_arm(live_traces(folder), joints)
    row = latest_row(trace) if trace else None
    if row is None:
        return None
    return {
        "voltages": row.get("voltagesVolts"),
        "temperatures": row.get("temperaturesCelsius"),
    }
