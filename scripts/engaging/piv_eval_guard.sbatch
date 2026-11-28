#!/bin/bash
# CPU guard in front of one evaluation: succeeds only if the run is terminal (plateau, or completed at the final 1200 epochs).
# Submitted with --dependency=afterok:<the run's extension job> --kill-on-invalid-dep=yes; the evaluation depends on it (afterok).
# Env: PIV_TIP EXPECT_SHA PIV_RUN_ID S7_OUT_ROOT
#SBATCH --account=mit_amf_advanced_cpu
#SBATCH --partition=mit_normal
#SBATCH --qos=mit_amf_advanced_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -uo pipefail
cd "${PIV_TIP:?}" || exit 2
[[ "$(git rev-parse HEAD)" == "${EXPECT_SHA:?}" ]] || { echo "REFUSE sha"; exit 5; }
PY="${PY:-$HOME/envs/official_thesis/bin/python}"
echo "[$(date -Is)] piv_eval_guard run=${PIV_RUN_ID:?} job=${SLURM_JOB_ID:-na}"
exec "$PY" -I "$PIV_TIP/scripts/engaging/piv_eval_guard.py" "${S7_OUT_ROOT:?}" "$PIV_RUN_ID"
