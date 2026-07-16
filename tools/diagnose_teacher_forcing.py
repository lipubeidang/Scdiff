"""
diagnose_teacher_forcing.py
===========================
Isolate EXPOSURE BIAS in the NsDiff reverse chain via the standard
teacher-forcing vs free-running decomposition.

Two chains, same per-step target
--------------------------------
At every transition t -> t-1 we measure how far the denoiser's one-step posterior
MEAN lands from the TRUE forward state Y_{t-1}^q = q_sample(Y0, t-1):

  * teacher-forced : input is the TRUE forward state Y_t^q = q_sample(Y0, t).
        teacher_error(t) = E|| mu(Y_t^q) - Y_{t-1}^q ||^2
    -> pure single-step denoiser ability (the input is in-distribution).

  * free-running   : input is the model's OWN running state Y_hat_t, taken from the
        real stochastic sampler (p_sample chain).
        free_error(t)    = E|| mu(Y_hat_t) - Y_{t-1}^q ||^2
    -> single-step error + accumulated history error.

  accumulated_error(t) = free_error(t) - teacher_error(t)

Both errors are computed against the SAME target Y_{t-1}^q, so the irreducible
posterior-variance floor (and the irreducible forecast error of f_phi) cancels in
the difference -- what survives is the input-distribution mismatch, i.e. exposure
bias, broken down per diffusion step.

Design choices
--------------
* one-step output uses the deterministic posterior MEAN mu (reverse_mean_from_eps),
  i.e. p_sample WITHOUT the injected z -- lower variance, directly comparable.
* the FREE-RUNNING chain itself is advanced by the project's real STOCHASTIC
  sampler (reverse_trajectory -> p_sample / p_sample_t_1to0), so Y_hat_t is a
  faithful inference state, not a deterministic shortcut.
* mu uses the model's PREDICTED eps (real denoiser behaviour), not the true noise.

Diagnostic only: eval()/no_grad(), no training, sampler/MSM untouched.

Usage
-----
    python tools/diagnose_teacher_forcing.py \
        --checkpoint <run_dir> --split val --num_batches 50 \
        --output_dir ./diagnostics/teacher_forcing --device cuda:0
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.layer.nsdiff_utils import q_sample, cal_forward_noise   # noqa: E402
from diagnose_reverse_error import (                              # noqa: E402
    resolve_checkpoint_dir, load_args_dict, build_experiment,
    prepare_batch, schedule_scalars, _mark_high_noise, reverse_mean_from_eps,
)
from diagnose_exposure_bias import reverse_trajectory            # noqa: E402


def forward_state(model, Y0, y_T_mean, gx, y_sigma, t_vec):
    """Y_t^q = q_sample(Y0, t) with the project's own location-scale forward noise."""
    e = torch.randn_like(Y0)
    fwd_noise = cal_forward_noise(model.betas_tilde, model.betas_bar, gx, y_sigma, t_vec)
    return q_sample(Y0, y_T_mean, model.alphas_bar_sqrt,
                    model.one_minus_alphas_bar_sqrt, t_vec, noise=e * fwd_noise.sqrt())


def one_step_mean(model, prep, y_in, t_vec, step):
    """Deterministic reverse posterior mean of Y_{step-1} given input y_in (uses the
    model's predicted eps + sigma -- i.e. p_sample's mean without the injected z)."""
    bx, bxm = prep["batch_x"], prep["batch_x_mark"]
    y_0_hat, gx = prep["y_0_hat"], prep["gx"]
    eps_pred, sigma = model(bx, bxm, y_in, y_0_hat, gx, t_vec)
    return reverse_mean_from_eps(model, y_in, t_vec, step, gx, y_0_hat, eps_pred, sigma)


@torch.no_grad()
def run_diagnostics(exp, loader, num_batches):
    model = exp.model
    device = exp.device
    T = model.num_timesteps

    sum_teacher = np.zeros(T)
    sum_free = np.zeros(T)
    cnt = np.zeros(T)

    n_done = 0
    for batch in loader:
        if n_done >= num_batches:
            break
        batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
        prep = prepare_batch(exp, batch_x, batch_y, batch_x_mark, batch_y_mark)

        Y0, y_sigma = prep["Y0"], prep["y_sigma"]
        y_0_hat, gx = prep["y_0_hat"], prep["gx"]
        y_T_mean = y_0_hat
        B = Y0.shape[0]

        # free-running states Y_hat_t from the REAL stochastic sampler
        infer = reverse_trajectory(model, prep)

        # transitions t -> t-1 for input levels t = 1 .. T-1
        for t in range(1, T):
            t_vec = torch.full((B,), t, dtype=torch.long, device=device)
            tm1_vec = torch.full((B,), t - 1, dtype=torch.long, device=device)

            # shared per-step target: true forward state at level t-1
            target = forward_state(model, Y0, y_T_mean, gx, y_sigma, tm1_vec)

            # teacher-forced input: true forward state at level t
            y_t_q = forward_state(model, Y0, y_T_mean, gx, y_sigma, t_vec)
            mu_tf = one_step_mean(model, prep, y_t_q, t_vec, t)

            # free-running input: the chain's own state at level t
            mu_fr = one_step_mean(model, prep, infer[t], t_vec, t)

            sum_teacher[t] += float(((mu_tf - target) ** 2).sum())
            sum_free[t] += float(((mu_fr - target) ** 2).sum())
            cnt[t] += target.numel()

        n_done += 1
        print(f"  processed batch {n_done}/{num_batches} (B={B})", flush=True)

    if n_done == 0:
        raise RuntimeError("no batches were processed (empty loader?).")

    # t=0 has no t->t-1 transition; leave it as NaN so plots/CSV start at t=1
    cnt_safe = np.where(cnt > 0, cnt, 1.0)
    teacher = sum_teacher / cnt_safe
    free = sum_free / cnt_safe
    teacher[cnt == 0] = np.nan
    free[cnt == 0] = np.nan

    stats = {
        "teacher_error": teacher,
        "free_error": free,
        "accumulated_error": free - teacher,
    }
    return stats, n_done


def write_csv(path, T, betas, abar, stats):
    teacher, free = stats["teacher_error"], stats["free_error"]
    acc = stats["accumulated_error"]
    ratio = free / (teacher + 1e-12)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "beta_t", "alpha_bar_t", "teacher_error", "free_error",
                    "accumulated_error", "ratio_free_over_teacher"])
        for t in range(T):
            w.writerow([t, betas[t], abar[t], teacher[t], free[t], acc[t], ratio[t]])
    return ratio


def make_plots(out_dir, T, stats, ratio):
    ts = np.arange(T)
    teacher, free = stats["teacher_error"], stats["free_error"]
    acc = stats["accumulated_error"]

    # 1) teacher vs free overlay
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ts, teacher, "-s", ms=3, label="teacher-forced (single-step ability)")
    ax.plot(ts, free, "-o", ms=3, label="free-running (single-step + accumulation)")
    ax.set_xlabel("input level t  (transition t -> t-1; t=T-1 = X_T start)")
    ax.set_ylabel("one-step error vs true forward state")
    ax.set_title("Teacher-forced vs free-running one-step error")
    _mark_high_noise(ax, T); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "teacher_vs_free_vs_t.png"), dpi=150); plt.close(fig)

    # 2) accumulated error (free - teacher) = exposure bias per step
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ts, acc, "-o", ms=3, color="crimson")
    ax.axhline(0.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("input level t  (transition t -> t-1; t=T-1 = X_T start)")
    ax.set_ylabel("free - teacher")
    ax.set_title("Accumulated error per step  (exposure bias)")
    _mark_high_noise(ax, T); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "accumulated_error_vs_t.png"), dpi=150); plt.close(fig)

    # 3) ratio
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ts, ratio, "-o", ms=3, color="darkorange")
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("input level t  (transition t -> t-1; t=T-1 = X_T start)")
    ax.set_ylabel("free / teacher")
    ax.set_title("Free/teacher one-step error ratio  (>1 = exposure bias)")
    _mark_high_noise(ax, T); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "free_teacher_ratio_vs_t.png"), dpi=150); plt.close(fig)


def print_summary(stats, ratio):
    teacher, free = stats["teacher_error"], stats["free_error"]
    acc = stats["accumulated_error"]
    T = len(acc)

    def region(arr):
        v = arr[1:]  # t=0 is NaN
        n = len(v)
        lo = max(int(round(n * 0.25)), 1)
        return (float(np.nanmean(v[:lo])), float(np.nanmean(v[n - lo:])))

    print("\n============== TEACHER-FORCING / EXPOSURE-BIAS SUMMARY ==============")
    print("(transition t->t-1; t=T-1 = X_T start / high noise, t=1 = end of sampling)\n")
    lo, hi = region(teacher)
    print("teacher_error      -> low-t(end) {:.4e} | high-t(start) {:.4e}".format(lo, hi))
    lo, hi = region(free)
    print("free_error         -> low-t(end) {:.4e} | high-t(start) {:.4e}".format(lo, hi))
    lo, hi = region(acc)
    print("accumulated_error  -> low-t(end) {:.4e} | high-t(start) {:.4e}".format(lo, hi))
    bad = int(np.nanargmax(acc))
    print("\nMax accumulated_error step: t={} ({:.4e})".format(bad, float(acc[bad])))
    bad = int(np.nanargmax(ratio))
    print("Max free/teacher ratio step: t={} ({:.3f})".format(bad, float(ratio[bad])))
    print("====================================================================\n")


def main():
    ap = argparse.ArgumentParser(description="Teacher-forcing vs free-running exposure-bias diagnostic for NsDiff.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--num_batches", type=int, default=50)
    ap.add_argument("--output_dir", default="./diagnostics/teacher_forcing")
    ap.add_argument("--device", default="")
    ap.add_argument("--data_path", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fast", action="store_true")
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
    print(f"[config] dataset={args_dict.get('dataset_type')} windows={args_dict.get('windows')} "
          f"pred_len={args_dict.get('pred_len')} T={args_dict.get('diffusion_steps')}")
    print(f"[checkpoint] {ckpt_dir}")

    exp = build_experiment(args_dict, ckpt_dir, args.device, data_path_override, fast=args.fast)
    loader = {"train": exp.train_loader, "val": exp.val_loader,
              "test": exp.test_loader}[args.split]
    print(f"[split] {args.split} | num_batches={args.num_batches} | T={exp.model.num_timesteps} | device={exp.device}")

    stats, n_done = run_diagnostics(exp, loader, args.num_batches)
    print(f"[done] aggregated over {n_done} batches")

    T = exp.model.num_timesteps
    betas, _alphas, abar, _kappa = schedule_scalars(exp.model)

    csv_path = out_dir / "teacher_forcing_stats.csv"
    ratio = write_csv(csv_path, T, betas, abar, stats)
    print(f"[csv] {csv_path}")

    make_plots(str(out_dir), T, stats, ratio)
    print(f"[plots] written to {out_dir}")

    print_summary(stats, ratio)


if __name__ == "__main__":
    main()
