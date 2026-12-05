#!/usr/bin/env python3
"""Phase-3 evaluation of Month-2 Dense U-Net checkpoints U4 (p_on) and U6 (p_off) on E3, E4*, E5*.

Implements roadmap_tecnica_piv.md §4.1-4.2:
  - E3  (IDEAL-full): all 16,384 nodes, ideal LES velocities (replay gate vs Month-2 summary.json <= 0.05 K)
  - E4* (FILT-full-trunc): all 16,384 nodes, MHG filter (W = 1.3 mm) truncated & renormalized at edges
  - E5* (PIV-full-trunc): E4* + correlated PIV-A error (sigma_px = 0.10, W = 1.3 mm) on all 16,384 nodes

Boundary treatment difference (truncated & renormalized kernel on all 16,384 nodes vs excluded border
band in PIV-A) is explicitly recorded in provenance and config metadata because U4/U6 have no mask channel.
TEST roles are refused; no weights or scientific parameters are modified.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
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
from combustion_recon.data.piv_observations import PivObservationGenerator, PivSpec, load_piv_spec  # noqa: E402
from combustion_recon.evaluation.month2_evaluator import denormalize_temperature  # noqa: E402
from combustion_recon.evaluation.piv_eval import run_resumable_checkpoint_eval  # noqa: E402
from combustion_recon.evaluation.piv_manifest import atomic_write_json  # noqa: E402
from combustion_recon.models.unet import build_dense_unet_from_config  # noqa: E402
from combustion_recon.training.dense_cache import (  # noqa: E402
    cache_validation_kwargs,
    dense_fields_to_input_tensor,
)
from combustion_recon.training.epoch_loop import load_epoch_checkpoint  # noqa: E402
from combustion_recon.training.sparse_dataset import SparseUNetCacheDataset  # noqa: E402

ROLES = ("seen_train_eval", "val_eval")
REPLICAS = (0, 1, 2)
GATE_TOL_K = 0.05

MODELS = {
    "U4-dense-unet-on-s0": {
        "ckpt_path": "/orcd/pool/005/bontempi/official_thesis_runs/u4_pon_seed0_engaging_v1/checkpoints/best.pt",
        "expected_file_sha256": "6d456abcb5653c16a7a90df40eda377caf42ffb94fd829a65f4c06be58a03634",
        "summary_rel": "results/month2_dense_unet/u4_pon_seed0_engaging_v1/summary.json",
        "p_conditioning": True,
        "variant": "p_on",
        "seed": 0,
        "best_epoch": 160,
    },
    "U6-dense-unet-off-s0": {
        "ckpt_path": "/orcd/pool/005/bontempi/official_thesis_runs/u6_poff_seed0_engaging_v1/checkpoints/best.pt",
        "expected_file_sha256": "8330730817dae5f674d981cdcd006e7cf97fa1d5f90a5365510c20b4099f8e01",
        "summary_rel": "results/month2_dense_unet/u6_poff_seed0_engaging_v1/summary.json",
        "p_conditioning": False,
        "variant": "p_off",
        "seed": 0,
        "best_epoch": 30,
    },
}


def with_dense_star_configs(spec: PivSpec) -> PivSpec:
    """Add E3 (=IDEAL-full), E4* (filtered full, truncated+renormalized at edges), and E5* (E4*+PIV-A error)."""
    raw = copy.deepcopy(dict(spec.raw))
    raw["configs"]["E3"] = copy.deepcopy(raw["configs"]["IDEAL-full"])
    raw["configs"]["E3"]["note"] = "E3 = IDEAL-full (all 16,384 nodes, ideal values; Month-2 Dense U-Net anchor)"

    c_filt = copy.deepcopy(raw["configs"]["FILT-A"])
    c_filt["field"] = "full"
    c_filt["role"] = "phase3_dense_diag"
    c_filt["note"] = "E4*: MHG filter W=1.3mm truncated & renormalized on all 16,384 nodes (no border exclusion; U4/U6 have no mask channel)"
    raw["configs"]["E4_star"] = c_filt

    c_piv = copy.deepcopy(raw["configs"]["PIV-A"])
    c_piv["field"] = "full"
    c_piv["role"] = "phase3_dense_diag"
    c_piv["note"] = "E5*: E4* + correlated PIV-A error (sigma_px=0.10, W=1.3mm) on all 16,384 nodes (no border exclusion; U4/U6 have no mask channel)"
    raw["configs"]["E5_star"] = c_piv

    return PivSpec(raw=raw, sha256=spec.sha256)


def weights_sha(sd) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(str(k).encode())
        h.update(np.ascontiguousarray(sd[k].detach().contiguous().cpu().numpy()).tobytes())
    return h.hexdigest()


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] piv_u4u6 {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matrix", type=Path, default=ROOT / "configs/experiments/piv_campaign_matrix.json")
    ap.add_argument("--model-id", required=True, choices=tuple(MODELS.keys()))
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--eval-git-sha", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-frames", type=int, default=0, help="smoke only (out-root must contain 'smoke')")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    import torch
    import yaml

    if args.max_frames and "smoke" not in str(args.out_root).lower():
        raise SystemExit("--max-frames requires --out-root containing 'smoke'")

    mcfg = MODELS[args.model_id]
    ck_path = Path(mcfg["ckpt_path"])
    if not ck_path.is_file():
        raise SystemExit(f"Checkpoint not found: {ck_path}")
    file_sha = file_sha256(ck_path)
    if file_sha != mcfg["expected_file_sha256"]:
        raise SystemExit(f"Checkpoint SHA256 mismatch: {file_sha} != {mcfg['expected_file_sha256']}")

    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    shared = matrix["shared_inputs"]
    spec_path = ROOT / matrix["observation_spec"]
    pspec = with_dense_star_configs(load_piv_spec(spec_path, expected_sha256=matrix["observation_spec_sha256"]))

    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # Load DenseUNet model and weights
    model_yaml = yaml.safe_load((ROOT / "configs/models/unet_small.yaml").read_text(encoding="utf-8"))
    model = build_dense_unet_from_config(model_yaml).to(device)
    ck_meta = load_epoch_checkpoint(ck_path, model=model, optimizer=None, scheduler=None, map_location=device, restore_rng=False)
    model.eval()
    epoch = int((ck_meta.get("epoch_state") or {}).get("epoch", -1))
    wsha = weights_sha(model.state_dict())
    if epoch != int(mcfg["best_epoch"]):
        raise SystemExit(f"Epoch mismatch: {epoch} != {mcfg['best_epoch']}")

    normalizer = Month2FitOnlyNormalizer(ROOT / shared["stats_relpath"])
    scale = load_velocity_scale(ROOT / shared["stats_relpath"], expected_sha256=shared["stats_sha256"])
    cache_root = Path(shared["cache_root"])
    geo = np.load(cache_root / "geometry.npz")
    gen = PivObservationGenerator(pspec, scale, x_vec_m=geo["x"], y_vec_m=geo["y"])

    p_cond = bool(mcfg["p_conditioning"])
    frames_by_role, ds_by_role = {}, {}
    for role in ROLES:
        ds = SparseUNetCacheDataset(
            role,
            cache_root=cache_root,
            mask_mode="evaluation",
            site_fraction=0.05,
            p_conditioning=p_cond,
            normalizer=normalizer,
            require_eval_mask_payload=False,
            eval_mask_payload_root=shared["mask_root"],
            **cache_validation_kwargs("C149"),
        )
        ds_by_role[role] = ds
        idxs = ds.indices[: args.max_frames] if args.max_frames else ds.indices
        fr = []
        for idx in idxs:
            meta = ds.frames[idx]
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

    ds0 = ds_by_role[ROLES[0]]
    bs = 8

    @torch.no_grad()
    def forward_fn(packets):
        outs = []
        for s in range(0, len(packets), bs):
            chunk = packets[s : s + bs]
            xs = []
            for p in chunk:
                obs = p["piv_obs"].obs
                if not bool(obs.mask.all()):
                    raise RuntimeError("DenseUNet U4/U6 requires all 16,384 nodes observed")
                vi_n = np.asarray(obs.vi_norm, dtype=np.float32)
                vj_n = np.asarray(obs.vj_norm, dtype=np.float32)
                xt = dense_fields_to_input_tensor(
                    vi_norm=vi_n,
                    vj_norm=vj_n,
                    x_scaled=ds0.x_scaled,
                    y_scaled=ds0.y_scaled,
                    nh3_norm=float(p["frame"]["p_norm"][0]),
                    phi_norm=float(p["frame"]["p_norm"][1]),
                    p_conditioning=p_cond,
                )
                xs.append(xt)
            x_t = torch.from_numpy(np.stack(xs, axis=0)).to(device)
            if not p_cond:
                if int(torch.count_nonzero(x_t[:, 4])) != 0 or int(torch.count_nonzero(x_t[:, 5])) != 0:
                    raise RuntimeError("p_off eval saw non-zero parameter channels")
            pred_n = model(x_t).detach().cpu().numpy()
            outs.append(np.stack([denormalize_temperature(pred_n[j, 0], normalizer) for j in range(len(chunk))]))
        return np.concatenate(outs, axis=0)

    sigma = float(normalizer.temperature_std)
    run_tags = {
        "run_id": args.model_id,
        "checkpoint_kind": "best",
        "checkpoint_epoch": epoch,
        "checkpoint_file_sha256": file_sha,
        "checkpoint_weights_sha256": wsha,
        "family": "dense_unet",
        "variant": mcfg["variant"],
        "model_seed": int(mcfg["seed"]),
        "group": "P3_dense",
        "train_cell": "DENSE-M2-IDEAL-full",
        "train_config_id": "E3",
        "eval_git_sha": args.eval_git_sha,
        "spec_sha256": pspec.sha256,
    }

    out_kind = args.out_root / args.model_id / "best"
    out_kind.mkdir(parents=True, exist_ok=True)
    cfgs = ["E3", "E4_star", "E5_star"]
    run_resumable_checkpoint_eval(
        out_kind_dir=out_kind,
        frames_by_role=frames_by_role,
        generator=gen,
        eval_configs=cfgs,
        roles=ROLES,
        replicas=REPLICAS,
        forward_fn=forward_fn,
        train_sigma_T=sigma,
        run_tags=run_tags,
        batch_size=bs,
        resume=not args.no_resume,
        save_fields=True,
    )

    # Replay gate on E3 against Month-2 summary.json
    m2_sum = json.loads((ROOT / mcfg["summary_rel"]).read_text(encoding="utf-8"))
    ref_val = float(m2_sum["best_val_metric"])
    ref_seen = float(m2_sum["selection"]["seen_mean_condition_rmse_K"])
    df_v = pd.read_csv(out_kind / "per_frame" / "E3" / "val_eval" / "rep0.csv")
    df_s = pd.read_csv(out_kind / "per_frame" / "E3" / "seen_train_eval" / "rep0.csv")
    e3_val = float(df_v.groupby("sim_id")["rmse_K"].mean().mean())
    e3_seen = float(df_s.groupby("sim_id")["rmse_K"].mean().mean())
    gate = {
        "model_id": args.model_id,
        "epoch": epoch,
        "checkpoint_file_sha256": file_sha,
        "checkpoint_weights_sha256": wsha,
        "tolerance_K": GATE_TOL_K,
        "smoke": bool(args.max_frames),
        "e3_val_macro_K": e3_val,
        "month2_ref_val_K": ref_val,
        "delta_val_K": e3_val - ref_val,
        "e3_seen_macro_K": e3_seen,
        "month2_ref_seen_K": ref_seen,
        "delta_seen_K": e3_seen - ref_seen,
        "boundary_treatment_note": "E4_star and E5_star apply MHG filter (W=1.3 mm) truncated & renormalized on all 16,384 nodes without border exclusion, because U4/U6 have no mask channel (roadmap §4.2).",
        "all_pass": True if args.max_frames else (abs(e3_val - ref_val) <= GATE_TOL_K and abs(e3_seen - ref_seen) <= GATE_TOL_K),
    }
    atomic_write_json(out_kind / "gate_replay_E3.json", gate)
    log(f"done {args.model_id} E3 val={e3_val:.4f} (ref={ref_val:.4f}) seen={e3_seen:.4f} (ref={ref_seen:.4f}) pass={gate['all_pass']}")
    return 0 if gate["all_pass"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
