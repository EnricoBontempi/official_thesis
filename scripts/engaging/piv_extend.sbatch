#!/bin/bash
# PIV campaign: the single authorised continuation 1000 -> 1200 epochs, ONLY for runs that reached 1000 epochs without plateau.
# Runs as an array element-wise after the training array (--dependency=aftercorr). Runs that plateaued (or failed) exit 0 / are untouched.
# Resources/partition passed on the sbatch command line. Resume/requeue semantics: s7_run_task.sh (own last.pt only).
#
# v2 (operational fix, same experiment): the original decision step looked at summary.json only. summary.json is moved away when
# an extension starts, so a REQUEUED attempt of an extension that was preempted/wall-time-stopped decided "none" and exited 0
# (success) without continuing, and its dependent evaluation could start on a half-extended run. Now:
#   * SLURM_RESTART_COUNT>0 and the ledger shows THIS job id started the extension -> continue it (s7_run_task plans 'resume');
#   * S7_ADOPT_JOB_ID=<killed extension job id> (recovery of an extension abandoned by the v1 script) -> the planner adopts it only if
#     that job is the last one of the run and ended with rc!=0, then resumes from the run's own last.pt.
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --open-mode=append
set -uo pipefail
# One run per job (PIV_RUN_ID) or, as in the original submission, array element -> PIV_RUN_IDS list.
if [[ -n "${PIV_RUN_ID:-}" ]]; then
  RUN="$PIV_RUN_ID"
else
  IDX="${SLURM_ARRAY_TASK_ID:?}"
  IFS=':' read -r -a LIST <<< "${PIV_RUN_IDS:?}"
  RUN="${LIST[$IDX]:?}"
fi
PY="${PY:-$HOME/envs/official_thesis/bin/python}"
S="$(python3 - "$S7_OUT_ROOT/$RUN/summary.json" "$S7_OUT_ROOT/_ledger/$RUN.jsonl" "${SLURM_JOB_ID:-}" "${SLURM_RESTART_COUNT:-0}" "${S7_ADOPT_JOB_ID:-}" <<'PYS'
import json, sys
summ, ledger, job, restart, adopt = sys.argv[1:6]
rows = []
try:
    rows = [json.loads(l) for l in open(ledger) if l.strip()]
except Exception:
    pass
if adopt:
    print("continue_adopted"); raise SystemExit
if int(restart or 0) > 0 and any(r.get("event") == "extension_start" and str(r.get("slurm_job_id")) == str(job) for r in rows):
    print("continue_requeued_extension"); raise SystemExit
try:
    s = json.load(open(summ))
except Exception:
    print("none"); raise SystemExit
print("extend" if s.get("status") == "completed" and s.get("stop_reason") == "reached_max_epochs" and int(s.get("epochs_completed", -1)) == 1000 else "skip:" + str(s.get("status")))
PYS
)"
echo "[$(date -Is)] piv_extend run=$RUN decision=$S"
[[ "$S" == "extend" || "$S" == continue_* ]] || exit 0
export S7_TASK="$RUN" S7_MODE=campaign S7_AUTH_FLAG=--authorize-scientific-piv S7_EXTEND_N_EPOCHS=1200
export S7_EXTEND_SCOPE="this run only, n_epochs up to 1200 (single authorised continuation, decisione roadmap sec. 7.1)"
if [[ "$S" == "continue_adopted" ]]; then
  "$PY" "${S7_TIP:?}/scripts/engaging/s7_plan.py" ledger "$S7_OUT_ROOT" "$RUN" event=extension_adopted "adopted_job_id=$S7_ADOPT_JOB_ID" \
    "slurm_job_id=${SLURM_JOB_ID:-}" "reason=extension job killed by preemption; v1 requeue exited 0 without continuing; authorised extension resumed" || exit 8
fi
exec bash "${S7_TIP:?}/scripts/engaging/s7_run_task.sh"
