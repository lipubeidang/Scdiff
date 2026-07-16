"""
Analyze the conditional prior mean bias in NsDiff checkpoints.

This is diagnostic-only. It measures how the learned prior mean f(x) is shifted
relative to the true future Y, and, when enabled in the checkpoint, whether the
mean-correction residual f(x)+delta(x) reduces that shift.

Usage:
python tools/analyze_mean_bias.py ^
  --checkpoint results/runs/NsDiff_ETTh1_linear_base/ETTh1/w168h1s192/<run> ^
  --split val --num_batches 20 --device cuda:0
"""

import argparse
import csv
import json
import os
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
    resolve_checkpoint_dir, load_args_dict, build_experiment, EPS,
)
from src.utils.sigma import wv_sigma_trailing  # noqa: E402


def _prepare_prior_batch(exp, batch):
    batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
    device = exp.device
    batch_x = batch_x.to(device).float()
    batch_y = batch_y.to(device).float()
    batch_x_mark = batch_x_mark.to(device).float()
    batch_y_mark = batch_y_mark.to(device).float()

    pred_len = exp.pred_len
    label_len = exp.label_len
    y0 = batch_y[:, -pred_len:, :]

    batch_y_mark_input = torch.cat(
        [batch_x_mark[:, -label_len:, :], batch_y_mark], dim=1
    )
    dec_inp_pred = torch.zeros(
        [batch_x.size(0), pred_len, exp.dataset.num_features], device=device
    )
    dec_inp_label = batch_x[:, -label_len:, :]
    dec_inp = torch.cat([dec_inp_label, dec_inp_pred], dim=1)

    f_raw, _ = exp.cond_pred_model(batch_x, batch_x_mark, dec_inp, batch_y_mark_input)
    gx = exp.cond_pred_model_g(batch_x) + EPS
    if getattr(exp, "mean_corrector", None) is not None:
        f_corr, delta = exp._apply_mean_correction(f_raw, gx, batch_x)
    else:
        f_corr = f_raw
        delta = torch.zeros_like(f_raw)

    y_sigma = wv_sigma_trailing(
        torch.cat([batch_x, batch_y], dim=1), exp.rolling_length
    )
    y_sigma = y_sigma[:, -pred_len:, :] + EPS
    return y0, f_raw, f_corr, delta, gx, y_sigma


def _metric_dict(y0, pred):
    residual = y0 - pred
    sq = residual.square()
    return {
        "bias_mean": float(residual.mean()),
        "bias_abs_mean": float(residual.mean(dim=0).abs().mean()),
        "mae": float(residual.abs().mean()),
        "mse": float(sq.mean()),
        "rmse": float(sq.mean().sqrt()),
        "residual_std": float(residual.std(unbiased=False)),
    }


@torch.no_grad()
def analyze(exp, loader, num_batches):
    y_all, f_all, fc_all, d_all, gx_all, ys_all = [], [], [], [], [], []
    done = 0
    for batch in loader:
        if done >= num_batches:
            break
        y0, f_raw, f_corr, delta, gx, y_sigma = _prepare_prior_batch(exp, batch)
        y_all.append(y0.detach().cpu())
        f_all.append(f_raw.detach().cpu())
        fc_all.append(f_corr.detach().cpu())
        d_all.append(delta.detach().cpu())
        gx_all.append(gx.detach().cpu())
        ys_all.append(y_sigma.detach().cpu())
        done += 1
        print(f"  processed batch {done}/{num_batches}", flush=True)

    if done == 0:
        raise RuntimeError("no batches were processed")

    y = torch.cat(y_all, dim=0)
    f = torch.cat(f_all, dim=0)
    fc = torch.cat(fc_all, dim=0)
    delta = torch.cat(d_all, dim=0)
    gx = torch.cat(gx_all, dim=0)
    y_sigma = torch.cat(ys_all, dim=0)

    base = _metric_dict(y, f)
    corrected = _metric_dict(y, fc)
    summary = {
        "num_batches": done,
        "num_samples": int(y.shape[0]),
        "pred_len": int(y.shape[1]),
        "num_features": int(y.shape[2]),
        "base": base,
        "corrected": corrected,
        "delta_abs_mean": float(delta.abs().mean()),
        "delta_mean": float(delta.mean()),
        "gx_mean": float(gx.mean()),
        "y_sigma_mean": float(y_sigma.mean()),
    }

    return summary, y, f, fc, delta, gx


def write_horizon_csv(path, y, f, fc, delta, gx):
    rows = []
    for h in range(y.shape[1]):
        yy, ff, cc = y[:, h, :], f[:, h, :], fc[:, h, :]
        err = yy - ff
        errc = yy - cc
        rows.append({
            "horizon": h,
            "base_bias": float(err.mean()),
            "corrected_bias": float(errc.mean()),
            "base_mae": float(err.abs().mean()),
            "corrected_mae": float(errc.abs().mean()),
            "base_rmse": float(err.square().mean().sqrt()),
            "corrected_rmse": float(errc.square().mean().sqrt()),
            "delta_mean": float(delta[:, h, :].mean()),
            "delta_abs_mean": float(delta[:, h, :].abs().mean()),
            "gx_mean": float(gx[:, h, :].mean()),
        })
    _write_dict_csv(path, rows)


def write_channel_csv(path, y, f, fc, delta, gx):
    rows = []
    for c in range(y.shape[2]):
        yy, ff, cc = y[:, :, c], f[:, :, c], fc[:, :, c]
        err = yy - ff
        errc = yy - cc
        rows.append({
            "channel": c,
            "base_bias": float(err.mean()),
            "corrected_bias": float(errc.mean()),
            "base_mae": float(err.abs().mean()),
            "corrected_mae": float(errc.abs().mean()),
            "base_rmse": float(err.square().mean().sqrt()),
            "corrected_rmse": float(errc.square().mean().sqrt()),
            "delta_mean": float(delta[:, :, c].mean()),
            "delta_abs_mean": float(delta[:, :, c].abs().mean()),
            "gx_mean": float(gx[:, :, c].mean()),
        })
    _write_dict_csv(path, rows)


def write_error_bucket_csv(path, y, f, fc, gx, n_bins):
    sample_err = (y - f).abs().mean(dim=(1, 2))
    qs = torch.quantile(sample_err, torch.linspace(0, 1, n_bins + 1))
    rows = []
    for i in range(n_bins):
        lo, hi = qs[i], qs[i + 1]
        if i == n_bins - 1:
            mask = (sample_err >= lo) & (sample_err <= hi)
        else:
            mask = (sample_err >= lo) & (sample_err < hi)
        if not bool(mask.any()):
            continue
        yy, ff, cc = y[mask], f[mask], fc[mask]
        rows.append({
            "bucket": i,
            "count": int(mask.sum()),
            "base_abs_error_lo": float(lo),
            "base_abs_error_hi": float(hi),
            "base_mae": float((yy - ff).abs().mean()),
            "corrected_mae": float((yy - cc).abs().mean()),
            "base_bias": float((yy - ff).mean()),
            "corrected_bias": float((yy - cc).mean()),
            "gx_mean": float(gx[mask].mean()),
        })
    _write_dict_csv(path, rows)


def _write_dict_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--num_batches", type=int, default=20)
    ap.add_argument("--device", default="")
    ap.add_argument("--data_path", default="")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_bins", type=int, default=5)
    ap.add_argument("--output_dir", default="./diagnostics/mean_bias")
    args = ap.parse_args()

    ckpt_dir = resolve_checkpoint_dir(args.checkpoint)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    config_arg = str(Path(args.config).resolve()) if args.config else ""
    data_path_override = str(Path(args.data_path).resolve()) if args.data_path else ""

    os.chdir(REPO_ROOT)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    args_dict = load_args_dict(config_arg, ckpt_dir)
    exp = build_experiment(args_dict, ckpt_dir, args.device, data_path_override, fast=args.fast)
    loader = {"train": exp.train_loader, "val": exp.val_loader, "test": exp.test_loader}[args.split]

    print(
        f"[mean_bias] dataset={args_dict.get('dataset_type')} "
        f"model={args_dict.get('model_type')} split={args.split} "
        f"batches={args.num_batches}"
    )
    summary, y, f, fc, delta, gx = analyze(exp, loader, args.num_batches)

    with open(out_dir / "mean_bias_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    write_horizon_csv(out_dir / "mean_bias_by_horizon.csv", y, f, fc, delta, gx)
    write_channel_csv(out_dir / "mean_bias_by_channel.csv", y, f, fc, delta, gx)
    write_error_bucket_csv(out_dir / "mean_bias_by_error_bucket.csv", y, f, fc, gx, args.n_bins)

    print("\nsummary:")
    print(json.dumps(summary, indent=2))
    print(f"\n[written] {out_dir}")


if __name__ == "__main__":
    main()
