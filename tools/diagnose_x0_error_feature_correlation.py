"""
Diagnose whether denoiser clean-estimate errors are conditionally predictable.

For teacher-forced forward states Y_t = q(Y_0, t), this script computes

    e_x0(t,h,c) = x0_hat(Y_t,t,h,c) - Y_0(h,c)

and measures how much that error correlates with inference-available time-series
features from the history and conditional prior:

  - history last value
  - history local slope
  - history volatility
  - linear history anchor last + h*slope
  - prior mean f_phi(x)
  - prior trend from f_phi(x)
  - prior gap f_phi(x) - linear history anchor

It is diagnostic only: no training, no parameter updates, no sampler changes.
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
from src.layer.nsdiff_utils import EPS, cal_forward_noise, extract, q_sample  # noqa: E402


FEATURE_NAMES = [
    "history_last",
    "history_slope",
    "history_volatility",
    "history_linear_anchor",
    "prior_mean",
    "prior_trend",
    "prior_gap_to_history_anchor",
]


def _as_numpy(x):
    return x.detach().float().cpu().reshape(-1).numpy()


def _pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 3:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    den = math.sqrt(float((x * x).sum() * (y * y).sum()))
    if den <= 1e-12:
        return float("nan")
    return float((x * y).sum() / den)


def _rankdata_average(x):
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_x = x[order]
    n = x.size
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def _spearman(x, y, max_points=200000):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 3:
        return float("nan")
    if x.size > max_points:
        idx = np.linspace(0, x.size - 1, max_points).astype(np.int64)
        x = x[idx]
        y = y[idx]
    return _pearson(_rankdata_average(x), _rankdata_average(y))


def _linear_r2(X, y, ridge=1e-4):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(X).all(axis=1)
    X = X[mask]
    y = y[mask]
    if y.size < X.shape[1] + 3:
        return float("nan")
    X_mean = X.mean(axis=0, keepdims=True)
    X_std = X.std(axis=0, keepdims=True)
    X_std[X_std < 1e-12] = 1.0
    Xn = (X - X_mean) / X_std
    A = np.concatenate([np.ones((Xn.shape[0], 1)), Xn], axis=1)
    reg = ridge * np.eye(A.shape[1], dtype=np.float64)
    reg[0, 0] = 0.0
    coef = np.linalg.solve(A.T @ A + reg, A.T @ y)
    pred = A @ coef
    sse = float(((y - pred) ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    if sst <= 1e-12:
        return float("nan")
    return float(1.0 - sse / sst)


def _history_features(batch_x, y_0_hat):
    B, H, C = y_0_hat.shape
    tail = batch_x[:, -min(48, batch_x.shape[1]):, :]
    local = batch_x[:, -min(24, batch_x.shape[1]):, :]

    last = batch_x[:, -1:, :].expand(B, H, C)
    if local.shape[1] > 1:
        slope = (local[:, -1:, :] - local[:, :1, :]) / float(local.shape[1] - 1)
    else:
        slope = torch.zeros_like(batch_x[:, -1:, :])
    slope_h = slope.expand(B, H, C)
    steps = torch.arange(1, H + 1, device=batch_x.device, dtype=batch_x.dtype)
    history_anchor = last[:, :1, :] + steps.view(1, H, 1) * slope

    volatility = tail.std(dim=1, keepdim=True, unbiased=False).expand(B, H, C)
    if H > 1:
        prior_slope = (y_0_hat[:, -1:, :] - y_0_hat[:, :1, :]) / float(H - 1)
    else:
        prior_slope = torch.zeros_like(y_0_hat[:, :1, :])
    prior_trend = prior_slope.expand(B, H, C)

    return {
        "history_last": last,
        "history_slope": slope_h,
        "history_volatility": volatility,
        "history_linear_anchor": history_anchor,
        "prior_mean": y_0_hat,
        "prior_trend": prior_trend,
        "prior_gap_to_history_anchor": y_0_hat - history_anchor,
    }


@torch.no_grad()
def diagnose(exp, loader, num_batches, max_regression_points):
    model = exp.model
    device = exp.device
    T = int(model.num_timesteps)

    by_step = {
        t: {
            "x0_error": [],
            "abs_x0_error": [],
            "x0_squared_error": [],
            **{name: [] for name in FEATURE_NAMES},
        }
        for t in range(T)
    }

    done = 0
    for batch in loader:
        if done >= num_batches:
            break
        batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
        prep = prepare_batch(exp, batch_x, batch_y, batch_x_mark, batch_y_mark)
        bx, bxm = prep["batch_x"], prep["batch_x_mark"]
        Y0 = prep["Y0"]
        y_sigma = prep["y_sigma"]
        y_0_hat = prep["y_0_hat"]
        gx = prep["gx"]
        B = Y0.shape[0]
        feats = _history_features(bx, y_0_hat)

        for step in range(T):
            t_vec = torch.full((B,), step, dtype=torch.long, device=device)
            true_eps = torch.randn_like(Y0)
            fwd_noise = cal_forward_noise(model.betas_tilde, model.betas_bar, gx, y_sigma, t_vec)
            y_t = q_sample(
                Y0,
                y_0_hat,
                model.alphas_bar_sqrt,
                model.one_minus_alphas_bar_sqrt,
                t_vec,
                noise=true_eps * fwd_noise.sqrt(),
            )
            eps_pred, _sigma = model(bx, bxm, y_t, y_0_hat, gx, t_vec)
            sqrt_alpha = extract(model.alphas_bar_sqrt, t_vec, Y0).clamp_min(EPS)
            x0_hat = (
                y_t
                - (1.0 - sqrt_alpha) * y_0_hat
                - eps_pred * fwd_noise.sqrt().clamp_min(EPS)
            ) / sqrt_alpha
            err = x0_hat - Y0

            by_step[step]["x0_error"].append(_as_numpy(err))
            by_step[step]["abs_x0_error"].append(_as_numpy(err.abs()))
            by_step[step]["x0_squared_error"].append(_as_numpy(err.square()))
            for name in FEATURE_NAMES:
                by_step[step][name].append(_as_numpy(feats[name]))

        done += 1
        print(f"processed batch {done}/{num_batches} (B={B})", flush=True)

    if done == 0:
        raise RuntimeError("no batches were processed")

    rows = []
    for step in range(T):
        err = np.concatenate(by_step[step]["x0_error"], axis=0)
        abs_err = np.concatenate(by_step[step]["abs_x0_error"], axis=0)
        sq_err = np.concatenate(by_step[step]["x0_squared_error"], axis=0)
        feature_arrays = {
            name: np.concatenate(by_step[step][name], axis=0)
            for name in FEATURE_NAMES
        }
        n = err.size
        if n > max_regression_points:
            idx = np.linspace(0, n - 1, max_regression_points).astype(np.int64)
        else:
            idx = np.arange(n)
        X = np.stack([feature_arrays[name][idx] for name in FEATURE_NAMES], axis=1)

        row = {
            "t": step,
            "n": int(n),
            "x0_error_mean": float(np.mean(err)),
            "x0_error_std": float(np.std(err)),
            "x0_abs_error_mean": float(np.mean(abs_err)),
            "x0_mse": float(np.mean(sq_err)),
            "linear_r2_signed_error": _linear_r2(X, err[idx]),
            "linear_r2_abs_error": _linear_r2(X, abs_err[idx]),
            "linear_r2_squared_error": _linear_r2(X, sq_err[idx]),
        }
        for name in FEATURE_NAMES:
            x = feature_arrays[name]
            row[f"pearson_err__{name}"] = _pearson(x, err)
            row[f"spearman_abs_err__{name}"] = _spearman(x, abs_err)
            row[f"pearson_abs_err__{name}"] = _pearson(x, abs_err)
        rows.append(row)

    return rows, done


def _region(rows, frac=0.25):
    n = len(rows)
    k = max(1, int(round(n * frac)))
    return {
        "low_t_clean": rows[:k],
        "mid_t": rows[max(0, n // 2 - k // 2): min(n, n // 2 + k // 2)],
        "high_t_start": rows[-k:],
        "all": rows,
    }


def summarize(rows):
    summary = {}
    for region_name, region_rows in _region(rows).items():
        if not region_rows:
            continue
        item = {
            "x0_mse": float(np.mean([r["x0_mse"] for r in region_rows])),
            "x0_abs_error_mean": float(np.mean([r["x0_abs_error_mean"] for r in region_rows])),
            "linear_r2_signed_error": float(np.mean([r["linear_r2_signed_error"] for r in region_rows])),
            "linear_r2_abs_error": float(np.mean([r["linear_r2_abs_error"] for r in region_rows])),
            "linear_r2_squared_error": float(np.mean([r["linear_r2_squared_error"] for r in region_rows])),
        }
        abs_corrs = {}
        signed_corrs = {}
        for name in FEATURE_NAMES:
            vals_abs = [abs(r[f"spearman_abs_err__{name}"]) for r in region_rows]
            vals_signed = [abs(r[f"pearson_err__{name}"]) for r in region_rows]
            abs_corrs[name] = float(np.nanmean(vals_abs))
            signed_corrs[name] = float(np.nanmean(vals_signed))
        item["mean_abs_spearman_with_abs_error"] = abs_corrs
        item["mean_abs_pearson_with_signed_error"] = signed_corrs
        item["top_abs_error_features"] = sorted(
            abs_corrs.items(), key=lambda kv: kv[1], reverse=True
        )[:5]
        item["top_signed_error_features"] = sorted(
            signed_corrs.items(), key=lambda kv: kv[1], reverse=True
        )[:5]
        summary[region_name] = item
    summary["top_steps_by_x0_mse"] = sorted(
        [{"t": int(r["t"]), "x0_mse": r["x0_mse"]} for r in rows],
        key=lambda x: x["x0_mse"],
        reverse=True,
    )[:5]
    return summary


def write_outputs(outdir, rows, summary, args, batches_done):
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "x0_error_feature_correlation_by_t.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "args": vars(args),
        "batches_done": batches_done,
        "feature_names": FEATURE_NAMES,
        "summary": summary,
    }
    with open(outdir / "x0_error_feature_correlation_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--num_batches", type=int, default=8)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="")
    parser.add_argument("--data_path", default="")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--max_regression_points", type=int, default=200000)
    args = parser.parse_args()

    ckpt_dir = resolve_checkpoint_dir(args.checkpoint)
    args_dict = load_args_dict(args.config, ckpt_dir)
    exp = build_experiment(args_dict, ckpt_dir, args.device, args.data_path, fast=args.fast)
    loader = {
        "train": exp.train_loader,
        "val": exp.val_loader,
        "test": exp.test_loader,
    }[args.split]

    rows, batches_done = diagnose(exp, loader, args.num_batches, args.max_regression_points)
    summary = summarize(rows)
    write_outputs(Path(args.output_dir), rows, summary, args, batches_done)

    print("\n============== X0 ERROR FEATURE CORRELATION SUMMARY ==============")
    for region in ["low_t_clean", "mid_t", "high_t_start", "all"]:
        item = summary[region]
        print(
            f"{region}: x0_mse={item['x0_mse']:.6g}, "
            f"R2_signed={item['linear_r2_signed_error']:.4f}, "
            f"R2_abs={item['linear_r2_abs_error']:.4f}, "
            f"R2_sq={item['linear_r2_squared_error']:.4f}"
        )
        print(f"  top abs-error features: {item['top_abs_error_features']}")
        print(f"  top signed-error features: {item['top_signed_error_features']}")
    print("top x0_mse steps:", summary["top_steps_by_x0_mse"])


if __name__ == "__main__":
    main()
