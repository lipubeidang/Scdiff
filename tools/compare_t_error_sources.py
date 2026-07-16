"""
compare_t_error_sources.py
==========================
Compare two NsDiff checkpoints with different diffusion step counts, e.g. T=20
vs T=100, and decompose where the worse result comes from.

This is diagnostic-only: eval/no_grad, no training, no parameter updates.

What it measures per checkpoint
-------------------------------
1. terminal_prior_gap
   Does q_T(Y|Y0,X) really get closer to the sampler start prior N(f_x, g_x)?
   Reported as a diagonal Gaussian W2 proxy:
       ||mean_T - f_x||^2 + ||sqrt(var_T) - sqrt(g_x)||^2

2. denoiser single-step ability
   Teacher-forced eps MSE and reverse mean error on forward states built from
   the true future. This answers: can the denoiser handle the states it was
   trained on?

3. prior-state mismatch
   Same eps/reverse error on pseudo futures sampled from N(f_x, g_x). This is
   the mismatch MSM is meant to reduce.

4. chain accumulation / exposure bias
   Teacher-forced one-step posterior mean vs free-running one-step posterior
   mean, both compared to the same forward-state target. This answers: does
   the sampler drift because it conditions on its own previous outputs?

Usage
-----
python tools/compare_t_error_sources.py ^
  --checkpoint_a results/runs/NsDiff_ETTh1_linear_base/ETTh1/w168h1s192/<hash> ^
  --checkpoint_b results/runs/NsDiff_ETTh1_linear_base100/ETTh1/w168h1s192/<hash> ^
  --num_batches 10 --split val --device cuda:0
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

from src.layer.nsdiff_utils import (  # noqa: E402
    q_sample, cal_forward_noise, p_sample_loop, p_sample_loop_pe, extract,
    calc_gammas,
)
from diagnose_reverse_error import (  # noqa: E402
    resolve_checkpoint_dir, load_args_dict, build_experiment, prepare_batch,
    reverse_mean_from_eps, schedule_scalars,
)


EPS = 1e-8


def _bucket_slices(T):
    """Return comparable low/mid/high normalized schedule buckets."""
    edge = max(int(round(T * 0.2)), 1)
    mid_lo = int(round(T * 0.4))
    mid_hi = max(int(round(T * 0.6)), mid_lo + 1)
    return {
        "low_t_clean": slice(0, edge),
        "mid_t": slice(mid_lo, mid_hi),
        "high_t_start": slice(T - edge, T),
        "all": slice(0, T),
    }


def _nanmean(x):
    return float(np.nanmean(np.asarray(x, dtype=float)))


def _bucket_means(arr):
    T = len(arr)
    out = {}
    for name, sl in _bucket_slices(T).items():
        out[name] = _nanmean(arr[sl])
    return out


def _forward_state(model, Y0, y_T_mean, gx, y_sigma_used, t_vec):
    e = torch.randn_like(Y0)
    fwd_noise = cal_forward_noise(model.betas_tilde, model.betas_bar, gx, y_sigma_used, t_vec)
    return q_sample(
        Y0, y_T_mean, model.alphas_bar_sqrt, model.one_minus_alphas_bar_sqrt,
        t_vec, noise=e * fwd_noise.sqrt(),
    ), e, fwd_noise


def _reverse_mean_from_eps_pe(model, y_t, t_vec, step, gx, y_T_mean, eps):
    """gx-only posterior mean, matching p_sample_pe / p_sample_t_1to0_pe."""
    sqrt_one_minus_abar_t = extract(model.one_minus_alphas_bar_sqrt, t_vec, y_t)
    sqrt_alpha_bar_t = (1 - sqrt_one_minus_abar_t.square()).sqrt()
    betas_bar = extract(model.betas_bar, t_vec, y_t)
    noise = (betas_bar * gx).clamp(min=0.0)
    y0_reparam = 1.0 / sqrt_alpha_bar_t * (
        y_t - (1 - sqrt_alpha_bar_t) * y_T_mean - eps * noise.sqrt()
    )
    if step == 0:
        return y0_reparam
    gamma_0, gamma_1, gamma_2 = calc_gammas(
        model.alphas, model.alphas_cumprod, model.alphas_cumprod_sum,
        model.alphas_cumprod_prev, model.alphas_cumprod_sum_prev,
        model.betas_tilde_m_1, model.betas_bar_m_1, gx, gx, t_vec,
    )
    return gamma_0 * y0_reparam + gamma_1 * y_t + gamma_2 * y_T_mean


def _reverse_mean_from_eps(exp, y_t, t_vec, step, gx, y_T_mean, eps, sigma_theta):
    if getattr(exp, "use_sigma_y0", True):
        return reverse_mean_from_eps(exp.model, y_t, t_vec, step, gx, y_T_mean, eps, sigma_theta)
    return _reverse_mean_from_eps_pe(exp.model, y_t, t_vec, step, gx, y_T_mean, eps)


@torch.no_grad()
def _reverse_trajectory(exp, prep):
    model = exp.model
    bx, bxm = prep["batch_x"], prep["batch_x_mark"]
    y_0_hat, gx = prep["y_0_hat"], prep["gx"]
    loop = p_sample_loop if getattr(exp, "use_sigma_y0", True) else p_sample_loop_pe
    seq = loop(
        model, bx, bxm, y_0_hat, gx, y_0_hat,
        model.num_timesteps,
        model.alphas, model.one_minus_alphas_bar_sqrt,
        model.alphas_cumprod, model.alphas_cumprod_sum,
        model.alphas_cumprod_prev, model.alphas_cumprod_sum_prev,
        model.betas_tilde, model.betas_bar,
        model.betas_tilde_m_1, model.betas_bar_m_1,
        terminal_adapter=getattr(exp, "terminal_adapter", None),
        terminal_start_scale=getattr(exp, "_terminal_start_scale_value", 1.0),
    )
    # p_sample_loop returns [Y_{T-1}, ..., Y_1, Y_0]. Map schedule t -> state.
    T = model.num_timesteps
    infer = {}
    for k in range(T):
        infer[T - 1 - k] = seq[k]
    infer[0] = seq[-1]
    return infer


def _one_step_mean(exp, prep, y_in, t_vec, step):
    model = exp.model
    bx, bxm = prep["batch_x"], prep["batch_x_mark"]
    y_0_hat, gx = prep["y_0_hat"], prep["gx"]
    eps_pred, sigma = model(bx, bxm, y_in, y_0_hat, gx, t_vec)
    return _reverse_mean_from_eps(exp, y_in, t_vec, step, gx, y_0_hat, eps_pred, sigma)


@torch.no_grad()
def diagnose_checkpoint(checkpoint, split, num_batches, device, data_path, fast):
    ckpt_dir = resolve_checkpoint_dir(checkpoint)
    args_dict = load_args_dict("", ckpt_dir)
    exp = build_experiment(args_dict, ckpt_dir, device, data_path, fast=fast)
    loader = {"train": exp.train_loader, "val": exp.val_loader, "test": exp.test_loader}[split]
    model = exp.model
    T = model.num_timesteps
    dev = exp.device

    sums = {
        "eps_real": np.zeros(T),
        "eps_prior": np.zeros(T),
        "rev_real": np.zeros(T),
        "rev_prior": np.zeros(T),
        "teacher": np.full(T, np.nan),
        "free": np.full(T, np.nan),
    }
    teacher_sum = np.zeros(T)
    free_sum = np.zeros(T)
    cnt = np.zeros(T)
    cnt_tf = np.zeros(T)

    terminal = {
        "w2_prior_gap": 0.0,
        "mean_gap": 0.0,
        "std_gap": 0.0,
        "dist_fwdT_to_y0": 0.0,
        "dist_prior_to_y0": 0.0,
        "gx_mean": 0.0,
        "y_sigma_mean": 0.0,
    }
    done = 0

    for batch in loader:
        if done >= num_batches:
            break
        batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
        prep = prepare_batch(exp, batch_x, batch_y, batch_x_mark, batch_y_mark)
        bx, bxm = prep["batch_x"], prep["batch_x_mark"]
        Y0, y_sigma = prep["Y0"], prep["y_sigma"]
        y_0_hat, gx = prep["y_0_hat"], prep["gx"]
        y_sigma_used = y_sigma if getattr(exp, "use_sigma_y0", True) else gx
        B = Y0.shape[0]

        tT = T - 1
        saT = model.alphas_cumprod[tT].sqrt()
        t_vec_T = torch.full((B,), tT, dtype=torch.long, device=dev)
        bbar_T = model.betas_bar[tT]
        btilde_T = model.betas_tilde[tT]
        mean_T = saT * Y0 + (1.0 - saT) * y_0_hat
        var_T = (bbar_T - btilde_T) * gx + btilde_T * y_sigma_used
        mean_gap = ((mean_T - y_0_hat) ** 2).mean()
        std_gap = ((var_T.clamp_min(EPS).sqrt() - gx.clamp_min(EPS).sqrt()) ** 2).mean()
        terminal["mean_gap"] += float(mean_gap)
        terminal["std_gap"] += float(std_gap)
        terminal["w2_prior_gap"] += float(mean_gap + std_gap)
        terminal["dist_fwdT_to_y0"] += float(((mean_T - Y0) ** 2 + var_T).mean())
        terminal["dist_prior_to_y0"] += float(((y_0_hat - Y0) ** 2 + gx).mean())
        terminal["gx_mean"] += float(gx.mean())
        terminal["y_sigma_mean"] += float(y_sigma.mean())

        infer = _reverse_trajectory(exp, prep)

        for t in range(T):
            t_vec = torch.full((B,), t, dtype=torch.long, device=dev)

            y_t_real, eps_real, _ = _forward_state(model, Y0, y_0_hat, gx, y_sigma_used, t_vec)
            eps_pred_real, sigma_real = model(bx, bxm, y_t_real, y_0_hat, gx, t_vec)
            mu_pred = _reverse_mean_from_eps(exp, y_t_real, t_vec, t, gx, y_0_hat, eps_pred_real, sigma_real)
            mu_true = _reverse_mean_from_eps(exp, y_t_real, t_vec, t, gx, y_0_hat, eps_real, sigma_real)

            z = torch.randn_like(Y0)
            y0_prior = y_0_hat.detach() + gx.detach().clamp_min(EPS).sqrt() * z
            y_t_prior, eps_prior, _ = _forward_state(model, y0_prior, y_0_hat, gx, y_sigma_used, t_vec)
            eps_pred_prior, sigma_prior = model(bx, bxm, y_t_prior, y_0_hat, gx, t_vec)
            mu_pred_p = _reverse_mean_from_eps(exp, y_t_prior, t_vec, t, gx, y_0_hat, eps_pred_prior, sigma_prior)
            mu_true_p = _reverse_mean_from_eps(exp, y_t_prior, t_vec, t, gx, y_0_hat, eps_prior, sigma_prior)

            n = Y0.numel()
            sums["eps_real"][t] += float(((eps_pred_real - eps_real) ** 2).sum())
            sums["rev_real"][t] += float(((mu_pred - mu_true) ** 2).sum())
            sums["eps_prior"][t] += float(((eps_pred_prior - eps_prior) ** 2).sum())
            sums["rev_prior"][t] += float(((mu_pred_p - mu_true_p) ** 2).sum())
            cnt[t] += n

            if t >= 1:
                tm1_vec = torch.full((B,), t - 1, dtype=torch.long, device=dev)
                target, _, _ = _forward_state(model, Y0, y_0_hat, gx, y_sigma_used, tm1_vec)
                mu_tf = _one_step_mean(exp, prep, y_t_real, t_vec, t)
                mu_fr = _one_step_mean(exp, prep, infer[t], t_vec, t)
                teacher_sum[t] += float(((mu_tf - target) ** 2).sum())
                free_sum[t] += float(((mu_fr - target) ** 2).sum())
                cnt_tf[t] += n

        done += 1
        print(f"  [{ckpt_dir.name}] processed batch {done}/{num_batches}", flush=True)

    if done == 0:
        raise RuntimeError(f"no batches processed for {checkpoint}")

    for key in terminal:
        terminal[key] /= done
    for key in ("eps_real", "eps_prior", "rev_real", "rev_prior"):
        sums[key] = sums[key] / np.maximum(cnt, 1.0)
    valid = cnt_tf > 0
    sums["teacher"] = np.full(T, np.nan)
    sums["free"] = np.full(T, np.nan)
    sums["teacher"][valid] = teacher_sum[valid] / cnt_tf[valid]
    sums["free"][valid] = free_sum[valid] / cnt_tf[valid]
    sums["accum"] = sums["free"] - sums["teacher"]
    sums["prior_eps_ratio"] = sums["eps_prior"] / np.maximum(sums["eps_real"], EPS)
    sums["prior_rev_ratio"] = sums["rev_prior"] / np.maximum(sums["rev_real"], EPS)
    sums["free_teacher_ratio"] = sums["free"] / np.maximum(sums["teacher"], EPS)

    betas, _alphas, abar, _kappa = schedule_scalars(model)
    meta = {
        "checkpoint": str(ckpt_dir),
        "dataset": args_dict.get("dataset_type"),
        "model_type": args_dict.get("model_type"),
        "T": T,
        "beta_schedule": args_dict.get("beta_schedule", "linear"),
        "use_sigma_y0": bool(getattr(exp, "use_sigma_y0", True)),
        "use_terminal_adapter": int(getattr(exp, "use_terminal_adapter", 0)),
        "alpha_bar_T": float(abar[-1]),
        "sqrt_alpha_bar_T": float(np.sqrt(abar[-1])),
        "num_batches": done,
    }
    return meta, terminal, sums


def _flatten_for_csv(label, meta, terminal, sums):
    rows = []
    for k, v in meta.items():
        rows.append([label, "meta", k, v])
    for k, v in terminal.items():
        rows.append([label, "terminal", k, v])
    for metric in (
        "eps_real", "eps_prior", "prior_eps_ratio",
        "rev_real", "rev_prior", "prior_rev_ratio",
        "teacher", "free", "accum", "free_teacher_ratio",
    ):
        for bucket, value in _bucket_means(sums[metric]).items():
            rows.append([label, metric, bucket, value])
    return rows


def print_report(label, meta, terminal, sums):
    print(f"\n==== {label}: {meta['model_type']} ====")
    print(
        f"T={meta['T']} schedule={meta['beta_schedule']} use_sigma_y0={meta['use_sigma_y0']} "
        f"alpha_bar_T={meta['alpha_bar_T']:.6f} sqrt_alpha_bar_T={meta['sqrt_alpha_bar_T']:.6f}"
    )
    print(
        "terminal prior gap: "
        f"W2={terminal['w2_prior_gap']:.6g}, mean_gap={terminal['mean_gap']:.6g}, "
        f"std_gap={terminal['std_gap']:.6g}, "
        f"dist_fwdT_to_y0={terminal['dist_fwdT_to_y0']:.6g}, "
        f"dist_prior_to_y0={terminal['dist_prior_to_y0']:.6g}"
    )
    print("bucket means: low_t_clean | mid_t | high_t_start | all")
    for metric in (
        "eps_real", "eps_prior", "prior_eps_ratio",
        "rev_real", "rev_prior", "prior_rev_ratio",
        "teacher", "free", "accum", "free_teacher_ratio",
    ):
        b = _bucket_means(sums[metric])
        print(
            f"{metric:>18}: "
            f"{b['low_t_clean']:.6g} | {b['mid_t']:.6g} | "
            f"{b['high_t_start']:.6g} | {b['all']:.6g}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_a", required=True, help="first run dir, e.g. T=20")
    ap.add_argument("--checkpoint_b", required=True, help="second run dir, e.g. T=100")
    ap.add_argument("--label_a", default="A")
    ap.add_argument("--label_b", default="B")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--num_batches", type=int, default=10)
    ap.add_argument("--device", default="")
    ap.add_argument("--data_path", default="")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_dir", default="./diagnostics/t_compare")
    args = ap.parse_args()

    os.chdir(REPO_ROOT)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    for label, ckpt in ((args.label_a, args.checkpoint_a), (args.label_b, args.checkpoint_b)):
        print(f"\n[run] {label}: {ckpt}")
        runs.append((label, *diagnose_checkpoint(ckpt, args.split, args.num_batches, args.device, args.data_path, args.fast)))

    for label, meta, terminal, sums in runs:
        print_report(label, meta, terminal, sums)

    csv_path = out_dir / "t_error_source_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "group", "metric", "value"])
        for label, meta, terminal, sums in runs:
            w.writerows(_flatten_for_csv(label, meta, terminal, sums))
    print(f"\n[csv] {csv_path}")

    json_path = out_dir / "t_error_source_summary.json"
    payload = {}
    for label, meta, terminal, sums in runs:
        payload[label] = {
            "meta": meta,
            "terminal": terminal,
            "buckets": {
                k: _bucket_means(v) for k, v in sums.items()
                if isinstance(v, np.ndarray)
            },
        }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[json] {json_path}")

    print("\nReading guide:")
    print("  If terminal W2 drops but eps/rev/teacher get worse, T=100 is closer to prior but denoiser capacity is worse.")
    print("  If teacher is similar but free/teacher and accum rise, the extra error is mainly chain accumulation/exposure bias.")
    print("  If prior_eps_ratio/prior_rev_ratio rises, the prior-state mismatch is still the source MSM should target.")


if __name__ == "__main__":
    main()
