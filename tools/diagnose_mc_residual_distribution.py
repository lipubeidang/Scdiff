"""
Diagnostic-only check for marginal-consistency sampling.

It compares, on real train/val/test batches:
  1. true forward residual z from q(x_{t-1}|x0), which should be N(0, I)
  2. free-running inference eps_theta
  3. free-running normalized residual
       (x_{t-1}^{infer} - M_{t-1}(x0_hat)) / sqrt(beta_bar_{t-1} * gx)
     before and after the MC projection.

No training and no parameter updates are performed.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from diagnose_reverse_error import (  # noqa: E402
    resolve_checkpoint_dir,
    load_args_dict,
    build_experiment,
    prepare_batch,
)
from tools.paired_sssc_eval import load_checkpoint  # noqa: E402
from src.layer.nsdiff_utils import (  # noqa: E402
    EPS,
    q_sample,
    calc_gammas,
    extract,
    adapt_terminal_start,
    cal_forward_noise,
)
from src.layer.marginal_consistent_sampling import _standardize_residual  # noqa: E402


def _stats(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "n": 0, "mean": float("nan"), "std": float("nan"),
            "abs_mean": float("nan"), "skew": float("nan"),
            "excess_kurtosis": float("nan"), "jb": float("nan"),
            "q01": float("nan"), "q05": float("nan"),
            "q50": float("nan"), "q95": float("nan"), "q99": float("nan"),
        }
    mean = float(arr.mean())
    std = float(arr.std())
    centered = arr - mean
    denom = std if std > 1e-12 else 1.0
    skew = float(np.mean((centered / denom) ** 3))
    excess = float(np.mean((centered / denom) ** 4) - 3.0)
    jb = float(arr.size / 6.0 * (skew ** 2 + 0.25 * excess ** 2))
    qs = np.quantile(arr, [0.01, 0.05, 0.50, 0.95, 0.99])
    return {
        "n": int(arr.size),
        "mean": mean,
        "std": std,
        "abs_mean": abs(mean),
        "skew": skew,
        "excess_kurtosis": excess,
        "jb": jb,
        "q01": float(qs[0]),
        "q05": float(qs[1]),
        "q50": float(qs[2]),
        "q95": float(qs[3]),
        "q99": float(qs[4]),
    }


def _append(store, key, tensor):
    store.setdefault(key, []).append(tensor.detach().float().cpu().reshape(-1).numpy())


def _cat(items):
    if not items:
        return np.array([], dtype=np.float32)
    return np.concatenate(items, axis=0)


@torch.no_grad()
def _one_reverse_step_pe(exp, y_t, prep, step, strength, norm_mode):
    model = exp.model
    device = exp.device
    bx, bxm = prep["batch_x"], prep["batch_x_mark"]
    y_0_hat, gx = prep["y_0_hat"], prep["gx"]
    y_T_mean = y_0_hat
    B = y_t.shape[0]

    t_vec = torch.full((B,), int(step), dtype=torch.long, device=device)
    eps_theta, sigma_theta = model(bx, bxm, y_t, y_0_hat, gx, t_vec)
    eps_theta = eps_theta.detach()
    sigma_theta = sigma_theta.detach()

    sqrt_one_minus = extract(model.one_minus_alphas_bar_sqrt, t_vec, y_t)
    sqrt_alpha = (1.0 - sqrt_one_minus.square()).sqrt()
    betas_bar_t = extract(model.betas_bar, t_vec, y_t)
    noise_t = (betas_bar_t * gx).clamp_min(EPS)

    x0_hat = (
        y_t - (1.0 - sqrt_alpha) * y_T_mean - eps_theta * noise_t.sqrt()
    ) / sqrt_alpha.clamp_min(EPS)

    gamma_0, gamma_1, gamma_2 = calc_gammas(
        model.alphas,
        model.alphas_cumprod,
        model.alphas_cumprod_sum,
        model.alphas_cumprod_prev,
        model.alphas_cumprod_sum_prev,
        model.betas_tilde_m_1,
        model.betas_bar_m_1,
        gx,
        gx,
        t_vec,
    )
    posterior_mean = gamma_0 * x0_hat + gamma_1 * y_t + gamma_2 * y_T_mean
    y_next = posterior_mean + sigma_theta.clamp_min(EPS).sqrt() * torch.randn_like(y_t)

    t_prev = torch.full((B,), max(int(step) - 1, 0), dtype=torch.long, device=device)
    sqrt_alpha_prev = extract(model.alphas_cumprod.sqrt(), t_prev, y_t)
    betas_bar_prev = extract(model.betas_bar, t_prev, y_t)
    marginal_mean = sqrt_alpha_prev * x0_hat + (1.0 - sqrt_alpha_prev) * y_T_mean
    target_std = (betas_bar_prev * gx).clamp_min(EPS).sqrt()

    residual = y_next - marginal_mean
    residual_z = residual / target_std.clamp_min(EPS)
    corrected = _standardize_residual(residual, target_std, norm_mode)
    corrected_z = corrected / target_std.clamp_min(EPS)
    projected = marginal_mean + corrected
    y_mc = y_next + float(strength) * (projected - y_next)
    residual_mc_z = (y_mc - marginal_mean) / target_std.clamp_min(EPS)

    return y_next, y_mc, {
        "eps_theta": eps_theta,
        "residual_z": residual_z,
        "residual_mc_z": residual_mc_z,
    }


@torch.no_grad()
def diagnose(exp, loader, num_batches, n_paths, strength, norm_mode):
    model = exp.model
    device = exp.device
    T = int(model.num_timesteps)

    by_step = {
        t: {
            "train_forward_z": [],
            "eps_theta": [],
            "infer_residual_z": [],
            "mc_residual_z": [],
        }
        for t in range(1, T)
    }

    done = 0
    for batch in loader:
        if done >= num_batches:
            break
        batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
        prep = prepare_batch(exp, batch_x, batch_y, batch_x_mark, batch_y_mark)
        Y0 = prep["Y0"]
        y_sigma = prep["y_sigma"]
        y_0_hat = prep["y_0_hat"]
        gx = prep["gx"]
        B = Y0.shape[0]

        for step in range(1, T):
            t_prev = torch.full((B,), step - 1, dtype=torch.long, device=device)
            true_z = torch.randn_like(Y0)
            forward_noise = cal_forward_noise(
                model.betas_tilde, model.betas_bar, gx, y_sigma, t_prev
            )
            y_prev_train = q_sample(
                Y0,
                y_0_hat,
                model.alphas_bar_sqrt,
                model.one_minus_alphas_bar_sqrt,
                t_prev,
                noise=true_z * forward_noise.sqrt(),
            )
            sqrt_alpha_prev = extract(model.alphas_cumprod.sqrt(), t_prev, Y0)
            train_mean = sqrt_alpha_prev * Y0 + (1.0 - sqrt_alpha_prev) * y_0_hat
            train_z_measured = (y_prev_train - train_mean) / forward_noise.sqrt().clamp_min(EPS)
            _append(by_step[step], "train_forward_z", train_z_measured)

        for _ in range(n_paths):
            y_t = adapt_terminal_start(
                y_0_hat,
                gx,
                getattr(exp, "terminal_adapter", None),
                getattr(exp, "_terminal_start_scale_value", 1.0),
                getattr(exp, "prior_terminal_bridge", None),
            ).to(device)
            for step in reversed(range(1, T)):
                y_next, y_mc, vals = _one_reverse_step_pe(
                    exp, y_t, prep, step, strength=strength, norm_mode=norm_mode
                )
                _append(by_step[step], "eps_theta", vals["eps_theta"])
                _append(by_step[step], "infer_residual_z", vals["residual_z"])
                _append(by_step[step], "mc_residual_z", vals["residual_mc_z"])
                y_t = y_next

        done += 1
        print(f"processed train batch {done}/{num_batches} (B={B})", flush=True)

    rows = []
    for step in range(1, T):
        row = {"t": step}
        for key in ["train_forward_z", "eps_theta", "infer_residual_z", "mc_residual_z"]:
            s = _stats(_cat(by_step[step][key]))
            for sk, sv in s.items():
                row[f"{key}_{sk}"] = sv
        rows.append(row)

    return rows, done


def _mean_rows(rows, key_prefix, field, steps=None):
    vals = []
    for r in rows:
        if steps is not None and r["t"] not in steps:
            continue
        vals.append(float(r[f"{key_prefix}_{field}"]))
    return float(np.mean(vals)) if vals else float("nan")


def summarize(rows):
    T = max(r["t"] for r in rows) + 1
    high_steps = list(range(max(1, int(math.floor(T * 0.75))), T))
    out = {}
    for prefix in ["train_forward_z", "eps_theta", "infer_residual_z", "mc_residual_z"]:
        out[prefix] = {
            "mean_abs_mean_all_t": _mean_rows(rows, prefix, "abs_mean"),
            "mean_std_all_t": _mean_rows(rows, prefix, "std"),
            "mean_abs_std_minus_1_all_t": float(np.mean([
                abs(float(r[f"{prefix}_std"]) - 1.0) for r in rows
            ])),
            "mean_abs_skew_all_t": float(np.mean([
                abs(float(r[f"{prefix}_skew"])) for r in rows
            ])),
            "mean_abs_excess_kurtosis_all_t": float(np.mean([
                abs(float(r[f"{prefix}_excess_kurtosis"])) for r in rows
            ])),
            "high_t_mean_abs_mean": _mean_rows(rows, prefix, "abs_mean", high_steps),
            "high_t_mean_std": _mean_rows(rows, prefix, "std", high_steps),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data_path", default="")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--num_batches", type=int, default=4)
    parser.add_argument("--n_paths", type=int, default=2)
    parser.add_argument("--strength", type=float, default=0.5)
    parser.add_argument("--norm_mode", default="channel")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--output_dir", default="diagnostics/mc_residual_distribution")
    args = parser.parse_args()

    ckpt_dir = resolve_checkpoint_dir(args.checkpoint)
    args_dict = load_args_dict(args.config, ckpt_dir)
    exp = build_experiment(args_dict, ckpt_dir, args.device, args.data_path, fast=args.fast)
    load_checkpoint(exp, ckpt_dir)
    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()
    if getattr(exp, "prior_terminal_bridge", None) is not None:
        exp.prior_terminal_bridge.eval()

    loader = {"train": exp.train_loader, "val": exp.val_loader, "test": exp.test_loader}[args.split]
    rows, batches = diagnose(
        exp, loader, args.num_batches, args.n_paths,
        strength=args.strength, norm_mode=args.norm_mode,
    )
    summary = summarize(rows)
    result = {
        "checkpoint": str(ckpt_dir),
        "split": args.split,
        "num_batches": batches,
        "n_paths": args.n_paths,
        "strength": args.strength,
        "norm_mode": args.norm_mode,
        "summary": summary,
        "rows": rows,
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "mc_residual_distribution.json"
    csv_path = out_dir / "mc_residual_distribution_by_t.csv"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({
        "checkpoint": str(ckpt_dir),
        "split": args.split,
        "num_batches": batches,
        "n_paths": args.n_paths,
        "summary": summary,
        "json": str(json_path),
        "csv": str(csv_path),
    }, indent=2))


if __name__ == "__main__":
    main()
