"""Terminal-state guard of one PIV campaign run (CPU, read-only).

An evaluation may start only when the run is *scientifically terminal*:
  * ``stopped_early_plateau`` (any epoch count), or
  * ``completed`` / ``reached_max_epochs`` at the FINAL budget (1200 epochs, after the single authorised continuation).
A run that is ``completed`` at the initial 1000 epochs (continuation pending), ``stopped_wall_time``, running, missing its
summary, or whose last ledger attempt did not end with rc 0 is NOT terminal. Used as an extra ``afterok`` dependency of every
evaluation job so that a half-trained / half-extended run can never be evaluated as if it were finished.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

INITIAL_EPOCHS = 1000
FINAL_EPOCHS = 1200


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def check_run_terminal(
    out_root: str | Path, run_id: str, *, initial: int = INITIAL_EPOCHS, final: int = FINAL_EPOCHS
) -> tuple[bool, list[str]]:
    out_root = Path(out_root)
    run_dir = out_root / run_id
    problems: list[str] = []
    summary = _read_json(run_dir / "summary.json")
    progress = _read_json(run_dir / "progress.json") or {}
    epochs = None
    if not isinstance(summary, dict):
        problems.append("summary.json missing or unreadable")
    else:
        st, stop = summary.get("status"), summary.get("stop_reason")
        epochs = summary.get("epochs_completed")
        if st == "stopped_early_plateau":
            pass
        elif st == "completed" and stop == "reached_max_epochs":
            if epochs == initial:
                problems.append(f"continuation {initial}->{final} pending (completed at {initial})")
            elif epochs != final:
                problems.append(f"completed at unexpected epoch count {epochs}")
        else:
            problems.append(f"not terminal: status={st!r} stop_reason={stop!r}")
    if epochs is not None and progress.get("epoch") is not None and int(progress["epoch"]) != int(epochs):
        problems.append(f"progress epoch {progress['epoch']} != summary epochs {epochs}")
    for name in ("best.pt", "last.pt"):
        if not (run_dir / "checkpoints" / name).is_file():
            problems.append(f"checkpoints/{name} missing")
    ledger = out_root / "_ledger" / f"{run_id}.jsonl"
    events: list[dict[str, Any]] = []
    try:
        for line in ledger.read_text().splitlines():
            if line.strip():
                events.append(json.loads(line))
    except (OSError, json.JSONDecodeError):
        problems.append("ledger missing or unreadable")
    steps = [e for e in events if e.get("event") in {"attempt_start", "attempt_end"}]
    if not steps:
        problems.append("ledger has no attempts")
    elif steps[-1].get("event") != "attempt_end" or str(steps[-1].get("rc")) != "0":
        problems.append(f"last ledger attempt did not end cleanly: {steps[-1].get('event')} rc={steps[-1].get('rc')}")
    return (not problems), problems
