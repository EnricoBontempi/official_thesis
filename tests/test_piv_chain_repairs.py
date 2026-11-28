"""Operational repairs of the PIV campaign chain: terminal guard, extension decision, launcher code identity."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from combustion_recon.training.piv_chain_guard import check_run_terminal

ROOT = Path(__file__).resolve().parents[1]
RUN = "PIV-T1-unet-s0"


def _mk(root: Path, *, status="stopped_early_plateau", stop="x", epochs=800, progress_epoch=None, rc="0", last_event="attempt_end",
        ckpts=("best.pt", "last.pt"), summary=True):
    d = root / RUN
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    for c in ckpts:
        (d / "checkpoints" / c).write_bytes(b"x")
    if summary:
        (d / "summary.json").write_text(json.dumps({"status": status, "stop_reason": stop, "epochs_completed": epochs}))
    (d / "progress.json").write_text(json.dumps({"epoch": epochs if progress_epoch is None else progress_epoch}))
    (root / "_ledger").mkdir(exist_ok=True)
    rows = [{"event": "attempt_start", "slurm_job_id": "1"}]
    if last_event == "attempt_end":
        rows.append({"event": "attempt_end", "slurm_job_id": "1", "rc": rc})
    (root / "_ledger" / f"{RUN}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_guard_accepts_plateau_and_final_budget(tmp_path):
    _mk(tmp_path)
    assert check_run_terminal(tmp_path, RUN) == (True, [])
    _mk(tmp_path, status="completed", stop="reached_max_epochs", epochs=1200)
    assert check_run_terminal(tmp_path, RUN)[0]


@pytest.mark.parametrize(
    "kw,frag",
    [
        (dict(status="completed", stop="reached_max_epochs", epochs=1000), "continuation"),
        (dict(status="stopped_wall_time", stop="wall_time_cap", epochs=600), "not terminal"),
        (dict(summary=False), "summary.json missing"),
        (dict(last_event="attempt_start"), "did not end cleanly"),
        (dict(rc="143"), "did not end cleanly"),
        (dict(progress_epoch=1091, status="completed", stop="reached_max_epochs", epochs=1200), "progress epoch"),
        (dict(ckpts=("best.pt",)), "last.pt missing"),
    ],
)
def test_guard_blocks_non_terminal_runs(tmp_path, kw, frag):
    _mk(tmp_path, **kw)
    ok, problems = check_run_terminal(tmp_path, RUN)
    assert not ok and any(frag in p for p in problems), problems


def _tip(tmp_path: Path, marker: Path) -> Path:
    tip = tmp_path / "tip"
    (tip / "scripts" / "engaging").mkdir(parents=True)
    (tip / "scripts" / "engaging" / "s7_plan.py").symlink_to(ROOT / "scripts" / "engaging" / "s7_plan.py")
    (tip / "scripts" / "engaging" / "s7_run_task.sh").write_text(
        f'#!/bin/bash\necho "EXEC $S7_TASK $S7_EXTEND_N_EPOCHS adopt=${{S7_ADOPT_JOB_ID:-}}" > {marker}\n'
    )
    return tip


def _run_extend(tmp_path, *, restart=0, job="555", adopt="", ledger=(), summary=None):
    out = tmp_path / "runs"
    (out / RUN).mkdir(parents=True, exist_ok=True)
    (out / "_ledger").mkdir(exist_ok=True)
    (out / "_ledger" / f"{RUN}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ledger))
    if summary is not None:
        (out / RUN / "summary.json").write_text(json.dumps(summary))
    marker = tmp_path / "marker.txt"
    marker.unlink(missing_ok=True)
    env = dict(os.environ, S7_OUT_ROOT=str(out), S7_TIP=str(_tip(tmp_path, marker)), PIV_RUN_ID=RUN, SLURM_JOB_ID=job,
               SLURM_RESTART_COUNT=str(restart), PY=sys.executable, S7_ADOPT_JOB_ID=adopt)
    env.pop("SLURM_ARRAY_TASK_ID", None)
    r = subprocess.run(["bash", str(ROOT / "scripts/engaging/piv_extend.sbatch")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True)
    return r, marker, out


DONE1000 = {"status": "completed", "stop_reason": "reached_max_epochs", "epochs_completed": 1000}


def test_extend_v2_decisions(tmp_path):
    r, m, _ = _run_extend(tmp_path / "a")  # no summary, first attempt -> nothing to do
    assert r.returncode == 0 and not m.exists() and "decision=none" in r.stdout
    r, m, _ = _run_extend(tmp_path / "b", summary=DONE1000)  # eligible -> extension
    assert "decision=extend" in r.stdout and "EXEC PIV-T1-unet-s0 1200" in m.read_text()
    plateau = {"status": "stopped_early_plateau", "stop_reason": "x", "epochs_completed": 700}
    r, m, _ = _run_extend(tmp_path / "c", summary=plateau)
    assert not m.exists() and "decision=skip" in r.stdout


def test_extend_v2_requeued_extension_continues_instead_of_exiting_zero(tmp_path):
    led = [{"event": "extension_start", "slurm_job_id": "555"}]
    r, m, _ = _run_extend(tmp_path / "a", restart=1, ledger=led)  # the v1 bug: no summary -> exit 0
    assert "decision=continue_requeued_extension" in r.stdout and m.exists()
    r, m, _ = _run_extend(tmp_path / "b", restart=1, ledger=led, summary={"status": "stopped_wall_time"})
    assert m.exists()
    # a requeued job that never started an extension must not invent one
    r, m, _ = _run_extend(tmp_path / "c", restart=1, ledger=[])
    assert not m.exists()
    # extension started by ANOTHER job id is not continued by an unrelated restarted job
    r, m, _ = _run_extend(tmp_path / "d", restart=1, job="999", ledger=led)
    assert not m.exists()


def test_extend_v2_adoption_is_ledgered(tmp_path):
    r, m, out = _run_extend(tmp_path, adopt="555", job="777")
    assert "decision=continue_adopted" in r.stdout and m.exists() and "adopt=555" in m.read_text()
    rows = [json.loads(x) for x in (out / "_ledger" / f"{RUN}.jsonl").read_text().splitlines()]
    assert rows[-1]["event"] == "extension_adopted" and rows[-1]["adopted_job_id"] == "555"


def _git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], check=True, stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()


def test_code_identity_allows_launcher_only_changes(tmp_path):
    repo = tmp_path / "r"
    (repo / "src").mkdir(parents=True)
    (repo / "scripts/engaging").mkdir(parents=True)
    (repo / "src/train.py").write_text("a")
    (repo / "scripts/engaging/x.sh").write_text("a")
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.email=a@b", "-c", "user.name=t", "add", "-A")
    _git(repo, "-c", "user.email=a@b", "-c", "user.name=t", "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "scripts/engaging/x.sh").write_text("b")
    _git(repo, "-c", "user.email=a@b", "-c", "user.name=t", "commit", "-qam", "launcher")
    plan = ROOT / "scripts/engaging/s7_plan.py"
    ok = subprocess.run([sys.executable, str(plan), "code-identity", base, str(repo)], stdout=subprocess.PIPE, universal_newlines=True)
    assert ok.returncode == 0
    (repo / "src/train.py").write_text("changed training code")
    _git(repo, "-c", "user.email=a@b", "-c", "user.name=t", "commit", "-qam", "science")
    bad = subprocess.run([sys.executable, str(plan), "code-identity", base, str(repo)], stdout=subprocess.PIPE, universal_newlines=True)
    assert bad.returncode == 1 and "src/train.py" in bad.stdout
