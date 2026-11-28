#!/usr/bin/env python3
"""piv_eval_guard.py <out_root> <run_id>: exit 0 only if the run is scientifically terminal (see piv_chain_guard)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from combustion_recon.training.piv_chain_guard import check_run_terminal  # noqa: E402

ok, problems = check_run_terminal(sys.argv[1], sys.argv[2])
print(json.dumps({"run_id": sys.argv[2], "terminal": ok, "problems": problems}))
sys.exit(0 if ok else 1)
