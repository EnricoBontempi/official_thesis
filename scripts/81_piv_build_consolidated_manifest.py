#!/usr/bin/env python3
"""Build the consolidated post-processing manifest (piv_postproc_manifest_v1) for Mission 02.

Preserves all original evaluation and training directories untouched, while adding:
  - ``slurm_accounting`` with exact ``sacct -D`` path, Mission-02 prefix filter, and full
    job/array -> run_id mapping (including extensions, guards, evaluations, and migration);
  - ``t7_e0_eval_root`` pointing to the homogeneous E0 evaluation of T7 checkpoints;
  - ``mission00_baseline_csv`` and ``phase3_macro_csv`` for matched T7 bridge comparisons.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-manifest", type=Path, required=True, help="Original piv_manifest.json")
    ap.add_argument("--ledger-dir", type=Path, required=True, help="Directory with assignment.json, eval_jobs_map.json, chain_repair_2026-11-28.json")
    ap.add_argument("--sacct-psv", type=Path, required=True)
    ap.add_argument("--t7-e0-eval-root", type=Path, required=True)
    ap.add_argument("--mission00-csv", type=Path, required=True)
    ap.add_argument("--phase3-macro-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    man = json.loads(args.base_manifest.read_text(encoding="utf-8"))
    assign = json.loads((args.ledger_dir / "assignment.json").read_text(encoding="utf-8"))
    eval_map = json.loads((args.ledger_dir / "eval_jobs_map.json").read_text(encoding="utf-8"))
    repair = json.loads((args.ledger_dir / "chain_repair_2026-11-28.json").read_text(encoding="utf-8"))

    normal_runs = list(assign["_arrays"]["normal:30791379"]["runs"])
    preempt_runs = list(assign["_arrays"]["preempt:30791395"]["runs"])
    migr_runs = list(assign["_arrays"]["normal:31217896"]["runs"])

    array_run_map = {
        "30791379": normal_runs,
        "30791380": normal_runs,
        "30791395": preempt_runs,
        "30791396": preempt_runs,
        "30873485": preempt_runs,
        "30873486": preempt_runs,
        "31217896": migr_runs,
    }
    job_run_map: dict[str, str] = {}
    for rid, d in eval_map.get("eval_jobs", {}).items():
        job_run_map[str(d["eval_job"])] = rid
    for rid, jid in repair.get("new_extension_jobs", {}).items():
        job_run_map[str(jid)] = rid
    for rid, jid in repair.get("guards", {}).items():
        job_run_map[str(jid)] = rid

    man["mission00_baseline_csv"] = str(args.mission00_csv)
    man["t7_e0_eval_root"] = str(args.t7_e0_eval_root)
    man["phase3_macro_csv"] = str(args.phase3_macro_csv)
    man["slurm_accounting"] = {
        "sacct_psv": str(args.sacct_psv),
        "job_name_prefixes": ["piv_"],
        "array_run_map": array_run_map,
        "job_run_map": job_run_map,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"wrote consolidated manifest: {args.out} (runs={len(man['runs'])}, mapped_jobs={len(job_run_map)}, mapped_arrays={len(array_run_map)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
