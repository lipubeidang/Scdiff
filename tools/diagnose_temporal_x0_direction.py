import argparse
import csv
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")

if sys.platform == "win32" and "resource" not in sys.modules:
    sys.modules["resource"] = types.ModuleType("resource")

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from src.layer.nsdiff_utils import (  # noqa: E402
    EPS,
    cal_forward_noise,
    correct_epsilon_theta_temporal,
    extract,
    q_sample,
)
from diagnose_reverse_error import (  # noqa: E402
    build_experiment,
    load_args_dict,
    prepare_batch,
    resolve_checkpoint_dir,
)


def _candidate_configs():
    return [
        {
            "name": "shrink_s002_p2",
            "strength": 0.02,
            "time_power": 2.0,
            "time_mode": "high",
            "correction_mode": "prior_shrinkage",
            "smooth_weight": 0.0,
            "clip_ratio": 0.0,
        },
        {
            "name": "shrink_s004_p2",
            "strength": 0.04,
            "time_power": 2.0,
            "time_mode": "high",
            "correction_mode": "prior_shrinkage",
            "smooth_weight": 0.0,
            "clip_ratio": 0.0,
        },
        {
            "name": "shrink_s006_p2",
            "strength": 0.06,
            "time_power": 2.0,
            "time_mode": "high",
            "correction_mode": "prior_shrinkage",
            "smooth_weight": 0.0,
            "clip_ratio": 0.0,
        },
        {
            "name": "shrink_s008_p2",
            "strength": 0.08,
            "time_power": 2.0,
            "time_mode": "high",
            "correction_mode": "prior_shrinkage",
            "smooth_weight": 0.0,
            "clip_ratio": 0.0,
        },
        {
            "name": "shrink_s010_p2",
            "strength": 0.10,
            "time_power": 2.0,
            "time_mode": "high",
            "correction_mode": "prior_shrinkage",
            "smooth_weight": 0.0,
            "clip_ratio": 0.0,
        },
        {
            "name": "shrink_s008_p2_sm025",
            "strength": 0.08,
            "time_power": 2.0,
            "time_mode": "high",
            "correction_mode": "prior_shrinkage",
            "smooth_weight": 0.25,
            "clip_ratio": 0.0,
        },
        {
            "name": "legacy_s020",
            "strength": 0.20,
            "time_mode": "late",
            "correction_mode": "legacy",
            "highfreq_weight": 0.0,
        },
        {
            "name": "legacy_s030",
            "strength": 0.30,
            "time_mode": "late",
            "correction_mode": "legacy",
            "highfreq_weight": 0.0,
        },
        {
            "name": "late_delta_s020_hf000",
            "strength": 0.20,
            "highfreq_weight": 0.0,
            "raw_weight": 1.0,
            "boundary_weight": 0.5,
            "prior_weight": 0.5,
            "time_power": 1.0,
            "time_mode": "late",
            "correction_mode": "late_delta",
            "clip_ratio": 0.5,
            "gate_tau": 0.1,
            "xt_gate_tau": 1.0,
        },
        {
            "name": "late_delta_s020_hf025",
            "strength": 0.20,
            "highfreq_weight": 0.25,
            "raw_weight": 1.0,
            "boundary_weight": 0.5,
            "prior_weight": 0.5,
            "time_power": 1.0,
            "time_mode": "late",
            "correction_mode": "late_delta",
            "clip_ratio": 0.5,
            "gate_tau": 0.1,
            "xt_gate_tau": 1.0,
        },
        {
            "name": "late_delta_s020_hf025_xtoff",
            "strength": 0.20,
            "highfreq_weight": 0.25,
            "time_mode": "late",
            "correction_mode": "late_delta",
            "clip_ratio": 0.5,
            "gate_tau": 0.1,
            "xt_gate_tau": -1.0,
        },
    ]


def _select_candidates(names):
    candidates = _candidate_configs()
    if not names:
        return candidates
    keep = {name.strip() for name in names.split(",") if name.strip()}
    missing = keep - {cfg["name"] for cfg in candidates}
    if missing:
        raise ValueError(f"unknown candidate_names: {sorted(missing)}")
    return [cfg for cfg in candidates if cfg["name"] in keep]


def _sampler_noise_std(exp, y_t, gx, sigma_theta, t_vec):
    model = exp.model
    if not getattr(exp, "use_sigma_y0", True):
        betas_bar = extract(model.betas_bar, t_vec, y_t)
        return torch.sqrt((betas_bar * gx).clamp_min(EPS))

    alpha_t = extract(model.alphas, t_vec, y_t)
    betas_tiled_m_1 = extract(model.betas_tilde_m_1, t_vec, y_t)
    betas_bar_m_1 = extract(model.betas_bar_m_1, t_vec, y_t)
    betas_tiled = extract(model.betas_tilde, t_vec, y_t)
    betas_bar = extract(model.betas_bar, t_vec, y_t)

    lambda_0 = alpha_t * (1 - alpha_t) * betas_tiled_m_1
    lambda_1 = (
        ((1 - alpha_t) ** 2 * betas_tiled_m_1
         + alpha_t * (1 - alpha_t) * (betas_bar_m_1 - betas_tiled_m_1)) * gx
        - sigma_theta * (alpha_t * betas_tiled_m_1 + alpha_t * (1 - alpha_t))
    )
    lambda_2 = (
        gx ** 2 * (1 - alpha_t) ** 2 * (betas_bar_m_1 - betas_tiled_m_1)
        - sigma_theta * gx
        * (alpha_t * betas_bar_m_1 - alpha_t * betas_tiled_m_1 + (1 - alpha_t) ** 2)
    )
    disc = (lambda_1 ** 2 - 4 * lambda_0 * lambda_2).clamp_min(0.0)
    sigma_y0_hat = (-lambda_1 + disc.sqrt()) / (2 * lambda_0.clamp_min(EPS))
    noise = (betas_bar - betas_tiled) * gx + betas_tiled * sigma_y0_hat
    return torch.sqrt(noise.clamp_min(EPS))


def _init_accumulator(T, candidates):
    raw = {
        "raw_sse": np.zeros(T, dtype=np.float64),
        "raw_l1": np.zeros(T, dtype=np.float64),
        "target_norm_sq": np.zeros(T, dtype=np.float64),
        "count": np.zeros(T, dtype=np.float64),
    }
    by_cfg = {}
    for cfg in candidates:
        by_cfg[cfg["name"]] = {
            "corr_sse": np.zeros(T, dtype=np.float64),
            "corr_l1": np.zeros(T, dtype=np.float64),
            "dot": np.zeros(T, dtype=np.float64),
            "delta_norm_sq": np.zeros(T, dtype=np.float64),
            "improved_count": np.zeros(T, dtype=np.float64),
            "sample_count": np.zeros(T, dtype=np.float64),
            "delta_abs_sum": np.zeros(T, dtype=np.float64),
            "count": np.zeros(T, dtype=np.float64),
        }
    return raw, by_cfg


def _rows(raw, by_cfg):
    rows = []
    T = len(raw["count"])
    for name, acc in by_cfg.items():
        for t in range(T):
            cnt = max(raw["count"][t], 1.0)
            scnt = max(acc["sample_count"][t], 1.0)
            raw_mse = raw["raw_sse"][t] / cnt
            corr_mse = acc["corr_sse"][t] / cnt
            mse_delta = corr_mse - raw_mse
            mse_improve_pct = (raw_mse - corr_mse) / max(raw_mse, 1e-12) * 100.0
            dot = acc["dot"][t]
            denom = (acc["delta_norm_sq"][t] * raw["target_norm_sq"][t]) ** 0.5
            cosine = dot / max(denom, 1e-12)
            rows.append({
                "config": name,
                "t": t,
                "raw_mse": raw_mse,
                "corr_mse": corr_mse,
                "mse_delta_corr_minus_raw": mse_delta,
                "mse_improve_pct": mse_improve_pct,
                "raw_mae": raw["raw_l1"][t] / cnt,
                "corr_mae": acc["corr_l1"][t] / cnt,
                "alignment_dot_mean": dot / cnt,
                "alignment_cosine": cosine,
                "sample_improve_rate": acc["improved_count"][t] / scnt,
                "mean_abs_correction": acc["delta_abs_sum"][t] / cnt,
            })
    return rows


def _summary(rows):
    out = {}
    configs = sorted({row["config"] for row in rows})
    for name in configs:
        cfg_rows = [row for row in rows if row["config"] == name]
        out[name] = {
            "mean_raw_mse": float(np.mean([r["raw_mse"] for r in cfg_rows])),
            "mean_corr_mse": float(np.mean([r["corr_mse"] for r in cfg_rows])),
            "mean_mse_delta": float(np.mean([r["mse_delta_corr_minus_raw"] for r in cfg_rows])),
            "mean_mse_improve_pct": float(np.mean([r["mse_improve_pct"] for r in cfg_rows])),
            "mean_alignment_cosine": float(np.mean([r["alignment_cosine"] for r in cfg_rows])),
            "mean_sample_improve_rate": float(np.mean([r["sample_improve_rate"] for r in cfg_rows])),
            "mean_abs_correction": float(np.mean([r["mean_abs_correction"] for r in cfg_rows])),
        }
    return out


@torch.no_grad()
def diagnose(exp, loader, candidates, num_batches, seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = exp.model
    device = exp.device
    T = int(model.num_timesteps)
    raw, by_cfg = _init_accumulator(T, candidates)

    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()

    done = 0
    for batch in loader:
        if num_batches > 0 and done >= num_batches:
            break
        batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
        prep = prepare_batch(exp, batch_x, batch_y, batch_x_mark, batch_y_mark)
        bx, bxm = prep["batch_x"], prep["batch_x_mark"]
        Y0 = prep["Y0"]
        y_sigma = prep["y_sigma"]
        y_0_hat = prep["y_0_hat"]
        gx = prep["gx"].clamp_min(EPS)
        y_sigma_used = y_sigma if getattr(exp, "use_sigma_y0", True) else gx
        B = Y0.shape[0]

        for step in range(T):
            t_vec = torch.full((B,), step, dtype=torch.long, device=device)
            true_eps = torch.randn_like(Y0)
            forward_noise = cal_forward_noise(
                model.betas_tilde, model.betas_bar, gx, y_sigma_used, t_vec
            )
            y_t = q_sample(
                Y0,
                y_0_hat,
                model.alphas_bar_sqrt,
                model.one_minus_alphas_bar_sqrt,
                t_vec,
                noise=true_eps * torch.sqrt(forward_noise.clamp_min(EPS)),
            )
            eps_pred, sigma_theta = model(bx, bxm, y_t, y_0_hat, gx, t_vec)
            sqrt_alpha = extract(model.alphas_bar_sqrt, t_vec, y_t).clamp_min(EPS)
            noise_std = _sampler_noise_std(exp, y_t, gx, sigma_theta, t_vec)
            x0_raw = (
                y_t - (1.0 - sqrt_alpha) * y_0_hat - eps_pred * noise_std
            ) / sqrt_alpha

            target_delta = Y0 - x0_raw
            raw_err = x0_raw - Y0
            raw_sse_sample = raw_err.square().sum(dim=(1, 2))
            raw["raw_sse"][step] += float(raw_err.square().sum())
            raw["raw_l1"][step] += float(raw_err.abs().sum())
            raw["target_norm_sq"][step] += float(target_delta.square().sum())
            raw["count"][step] += raw_err.numel()

            logical_t = 1 if step == 0 else step
            for cfg in candidates:
                eps_corr = correct_epsilon_theta_temporal(
                    eps_pred,
                    y_t,
                    bx,
                    y_0_hat,
                    gx,
                    sqrt_alpha,
                    noise_std,
                    logical_t,
                    T,
                    cfg,
                )
                x0_corr = (
                    y_t - (1.0 - sqrt_alpha) * y_0_hat - eps_corr * noise_std
                ) / sqrt_alpha
                corr_err = x0_corr - Y0
                correction = x0_corr - x0_raw

                acc = by_cfg[cfg["name"]]
                acc["corr_sse"][step] += float(corr_err.square().sum())
                acc["corr_l1"][step] += float(corr_err.abs().sum())
                acc["dot"][step] += float((correction * target_delta).sum())
                acc["delta_norm_sq"][step] += float(correction.square().sum())
                acc["delta_abs_sum"][step] += float(correction.abs().sum())
                corr_sse_sample = corr_err.square().sum(dim=(1, 2))
                acc["improved_count"][step] += float((corr_sse_sample < raw_sse_sample).sum())
                acc["sample_count"][step] += float(B)
                acc["count"][step] += corr_err.numel()

        done += 1
        print(f"processed batch {done} (B={B})", flush=True)

    return _rows(raw, by_cfg), done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default="")
    parser.add_argument("--data_path", default="")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--num_batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260709)
    parser.add_argument("--candidate_names", default="")
    parser.add_argument("--out_dir", default="diagnostics/temporal_x0_direction")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    ckpt_dir = resolve_checkpoint_dir(args.checkpoint)
    config_arg = str(Path(args.config).resolve()) if args.config else ""
    data_path_override = str(Path(args.data_path).resolve()) if args.data_path else ""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    args_dict = load_args_dict(config_arg, ckpt_dir)
    exp = build_experiment(
        args_dict,
        ckpt_dir,
        args.device,
        data_path_override,
        fast=args.fast,
    )
    candidates = _select_candidates(args.candidate_names)
    loader = {"train": exp.train_loader, "val": exp.val_loader, "test": exp.test_loader}[args.split]
    rows, done = diagnose(exp, loader, candidates, args.num_batches, args.seed)
    summary = _summary(rows)

    csv_path = out_dir / f"temporal_x0_direction_{args.split}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    result = {
        "checkpoint": str(ckpt_dir),
        "split": args.split,
        "num_batches": done,
        "seed": args.seed,
        "use_sigma_y0": bool(getattr(exp, "use_sigma_y0", True)),
        "summary": summary,
        "csv": str(csv_path),
    }
    json_path = out_dir / f"temporal_x0_direction_{args.split}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"[temporal-x0-direction] wrote {json_path}")
    print(f"[temporal-x0-direction] wrote {csv_path}")


if __name__ == "__main__":
    main()
