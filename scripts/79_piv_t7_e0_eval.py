#!/usr/bin/env python3
"""Homogeneous E0 evaluation of the T7 GLU batching-bridge checkpoints (best and last).

Evaluates PIV-T7-glu-s{0,1,2} (microbatch 1, accum 8, trained on 5% random sites) on E0
(historical 5% sites, ideal values, same frames, normalization, query grid, and aggregation
as Mission 00 / Phase 3) via ``HistoricalSiteGenerator`` and ``piv_eval``.

Also compares the E0 VAL macro (mean across 3 replicas) against the training-loop
``eval_history.json`` at the exact checkpoint epoch as a documented replay check.
TEST roles are refused; no weights or scientific parameters are modified.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from combustion_recon.data.month2_normalizer import Month2FitOnlyNormalizer  # noqa: E402
from combustion_recon.data.nonideal_observations import file_sha256, load_velocity_scale  # noqa: E402
from combustion_recon.data.piv_observations import load_piv_spec  # noqa: E402
from combustion_recon.evaluation.month2_evaluator import denormalize_temperature  # noqa: E402
from combustion_recon.evaluation.piv_eval import evaluate_piv_unit, run_resumable_checkpoint_eval  # noqa: E402
from combustion_recon.evaluation.piv_manifest import atomic_write_json  # noqa: E402
from combustion_recon.evaluation.piv_phase3 import HistoricalSiteGenerator, with_pseudo_configs  # noqa: E402
from combustion_recon.models.glu_reconstructor import make_synthetic_query_grid  # noqa: E402
from combustion_recon.training.dense_cache import cache_validation_kwargs  # noqa: E402
from combustion_recon.training.sparse_dataset import SparseUNetCacheDataset  # noqa: E402

ROLES = ("seen_train_eval", "val_eval")
REPLICAS = (0, 1, 2)
GATE_TOL_K = 0.05


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] piv_t7_e0 {msg}", flush=True)


def weights_sha(sd) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(str(k).encode())
        h.update(np.ascontiguousarray(sd[k].detach().contiguous().cpu().numpy()).tobytes())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matrix", type=Path, default=ROOT / "configs/experiments/piv_campaign_matrix.json")
    ap.add_argument("--run-id", required=True, choices=("PIV-T7-glu-s0", "PIV-T7-glu-s1", "PIV-T7-glu-s2"))
    ap.add_argument("--kind", choices=("best", "last"), required=True)
    ap.add_argument("--train-root", type=Path, default=None)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--eval-git-sha", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-frames", type=int, default=0, help="smoke only (out-root must contain 'smoke')")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    import torch

    if args.max_frames and "smoke" not in str(args.out_root).lower():
        raise SystemExit("--max-frames requires --out-root containing 'smoke'")

    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    row = next(r for r in matrix["new_runs"] if r["run_id"] == args.run_id)
    family = row["family"]
    shared = matrix["shared_inputs"]
    train_dir = (args.train_root or Path(matrix["out_root"])) / args.run_id

    s6 = _load("s6eval", "scripts/17_s6_sparse_eval_and_swap.py")
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ck_path = train_dir / "checkpoints" / f"{args.kind}.pt"
    out_kind = args.out_root / args.run_id / args.kind
    payload = torch.load(ck_path, map_location="cpu", weights_only=False)
    ident = (payload.get("extra") or {}).get("run_identity") or {}
    if ident.get("run_id") != args.run_id or ident.get("family") != family:
        raise SystemExit("checkpoint identity mismatch")
    epoch = int((payload.get("epoch_state") or {}).get("epoch", -1))
    wsha = weights_sha(payload["model_state_dict"])
    file_sha = file_sha256(ck_path)

    spec_path = ROOT / matrix["observation_spec"]
    if file_sha256(spec_path) != matrix["observation_spec_sha256"]:
        raise SystemExit("observation spec hash mismatch")
    pspec = with_pseudo_configs(load_piv_spec(spec_path, expected_sha256=matrix["observation_spec_sha256"]))

    normalizer = Month2FitOnlyNormalizer(ROOT / shared["stats_relpath"])
    scale = load_velocity_scale(ROOT / shared["stats_relpath"], expected_sha256=shared["stats_sha256"])
    cache_root = Path(shared["cache_root"])
    geo = np.load(cache_root / "geometry.npz")

    frames_by_role, ds_by_role = {}, {}
    role_by_sim: dict[str, str] = {}
    for role in ROLES:
        ds = SparseUNetCacheDataset(
            role,
            cache_root=cache_root,
            mask_mode="evaluation",
            site_fraction=0.05,
            p_conditioning=True,
            normalizer=normalizer,
            require_eval_mask_payload=True,
            eval_mask_payload_root=shared["mask_root"],
            **cache_validation_kwargs("C149"),
        )
        ds_by_role[role] = ds
        idxs = ds.indices[: args.max_frames] if args.max_frames else ds.indices
        fr = []
        for idx in idxs:
            meta = ds.frames[idx]
            role_by_sim[meta["sim_id"]] = role
            vi, vj = ds._phys_velocities(idx)
            fr.append(
                {
                    "sim_id": meta["sim_id"],
                    "condition": meta["sim_id"],
                    "split": meta.get("split", role),
                    "frame_index": int(meta["frame_index"]),
                    "vi_phys": vi,
                    "vj_phys": vj,
                    "true_T_K": np.asarray(ds.t_K[idx], dtype=np.float64),
                    "p_norm": np.asarray(ds.p_norm[idx], dtype=np.float32),
                }
            )
        frames_by_role[role] = fr

    gen = HistoricalSiteGenerator(
        pspec, scale, x_vec_m=geo["x"], y_vec_m=geo["y"], mask_root=shared["mask_root"], role_by_sim=role_by_sim
    )
    ds0 = ds_by_role[ROLES[0]]
    model, _ = s6._load_model(family, cache_root, device)
    s6.load_sparse_scientific_checkpoint(ck_path, model=model, require_resumable=False, restore_rng=False)
    model.to(device).eval()
    query = make_synthetic_query_grid(ds0.x, ds0.y).to(device)
    bs = 1

    def forward_fn(packets):
        outs = []
        for s in range(0, len(packets), bs):
            chunk = packets[s : s + bs]
            toks = [p["piv_obs"].obs.to_glu_tokens() for p in chunk]
            batch = {
                "glu_tokens": toks,
                "p_norm_tensor": torch.tensor(np.stack([p["frame"]["p_norm"] for p in chunk]), dtype=torch.float32),
            }
            pred_n = s6._forward(model, family, batch, p_conditioning=True, query_coords_phys=query, device=device)
            outs.append(np.stack([denormalize_temperature(pred_n[j, 0], normalizer) for j in range(len(chunk))]))
        return np.concatenate(outs, axis=0)

    sigma = float(normalizer.temperature_std)
    run_tags = {
        "run_id": args.run_id,
        "checkpoint_kind": args.kind,
        "checkpoint_epoch": epoch,
        "checkpoint_file_sha256": file_sha,
        "checkpoint_weights_sha256": wsha,
        "family": family,
        "variant": "p_on",
        "model_seed": int(row["seed"]),
        "group": "T7",
        "train_cell": "BRIDGE-5pct-IDEAL",
        "train_config_id": "E0",
        "eval_git_sha": args.eval_git_sha,
        "spec_sha256": pspec.sha256,
    }

    out_kind.mkdir(parents=True, exist_ok=True)
    out = run_resumable_checkpoint_eval(
        out_kind_dir=out_kind,
        frames_by_role=frames_by_role,
        generator=gen,
        eval_configs=["E0"],
        roles=ROLES,
        replicas=REPLICAS,
        forward_fn=forward_fn,
        train_sigma_T=sigma,
        run_tags=run_tags,
        batch_size=bs,
        resume=not args.no_resume,
        save_fields=True,
    )

    # Documented replay comparison against training eval_history.json (VAL & seen)
    hist = json.loads((train_dir / "eval_history.json").read_text(encoding="utf-8"))
    ent = [h for h in (hist if isinstance(hist, list) else hist.get("history", [])) if int(h.get("epoch", -1)) == epoch]
    val_rep_macros, seen_rep_macros = [], []
    for rep in REPLICAS:
        df_v = pd.read_csv(out_kind / "per_frame" / "E0" / "val_eval" / f"rep{rep}.csv")
        df_s = pd.read_csv(out_kind / "per_frame" / "E0" / "seen_train_eval" / f"rep{rep}.csv")
        val_rep_macros.append(float(df_v.groupby("sim_id")["rmse_K"].mean().mean()))
        seen_rep_macros.append(float(df_s.groupby("sim_id")["rmse_K"].mean().mean()))

    val_mean = float(np.mean(val_rep_macros))
    seen_mean = float(np.mean(seen_rep_macros))
    ref_val = float(ent[0]["val_mean_condition_rmse_K"]) if ent and "val_mean_condition_rmse_K" in ent[0] else None
    ref_seen = float(ent[0]["seen_mean_condition_rmse_K"]) if ent and "seen_mean_condition_rmse_K" in ent[0] else None
    delta_val = (val_mean - ref_val) if ref_val is not None else None
    delta_seen = (seen_mean - ref_seen) if ref_seen is not None else None
    gate = {
        "run_id": args.run_id,
        "checkpoint_kind": args.kind,
        "epoch": epoch,
        "checkpoint_file_sha256": file_sha,
        "checkpoint_weights_sha256": wsha,
        "eval_config": "E0",
        "tolerance_K": GATE_TOL_K,
        "smoke": bool(args.max_frames),
        "val_e0_macro_per_replica_K": val_rep_macros,
        "val_e0_macro_mean_K": val_mean,
        "training_loop_val_K": ref_val,
        "delta_val_K": delta_val,
        "seen_e0_macro_per_replica_K": seen_rep_macros,
        "seen_e0_macro_mean_K": seen_mean,
        "training_loop_seen_K": ref_seen,
        "delta_seen_K": delta_seen,
        "all_pass": True if args.max_frames else (delta_val is not None and abs(delta_val) <= GATE_TOL_K),
    }
    atomic_write_json(out_kind / "gate_replay_E0.json", gate)
    log(f"done {args.run_id}/{args.kind} ep={epoch} val_E0={val_mean:.4f} (ref={ref_val}) seen_E0={seen_mean:.4f} (ref={ref_seen}) pass={gate['all_pass']}")
    return 0 if gate["all_pass"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
