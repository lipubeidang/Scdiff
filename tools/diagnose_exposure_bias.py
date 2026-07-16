"""
diagnose_exposure_bias.py
=========================
Measure EXPOSURE BIAS along the NsDiff reverse (inference) chain.

The question
------------
During sampling we start from X_T (the conditional prior) and run the REAL reverse
sampler all the way down to X_0. At every step the denoiser conditions on its OWN
previously generated state, so errors accumulate and the actual trajectory drifts
away from the noised states the model was trained on. This drift is "exposure bias".

This script compares, at every diffusion level t:

  * Y_t^infer : the ACTUAL state held by the reverse chain at level t
                (produced by repeatedly calling the project's own p_sample /
                 p_sample_t_1to0 -- i.e. exactly what inference does).

  * Y_t^fwd   : the state the TRAINING objective assumes at level t, built by
                noising the TRUE future Y0 with the project's own forward diffusion
                (q_sample + cal_forward_noise) -- "我们实际上用公式加噪的噪声状态".

If there were no exposure bias the two would match in distribution at every t. The
gap (especially near the high-noise / reverse-startup end) is the bias we want to
quantify and, eventually, fix with an X-adaptive noise schedule.

What is reported per t
----------------------
  dist_infer = E|| Y_t^infer - Y0 ||^2     (realized "noise magnitude" of the chain)
  dist_fwd   = E|| Y_t^fwd   - Y0 ||^2     (schedule-assumed noise magnitude)
  exposure_gap   = dist_infer - dist_fwd
  exposure_ratio = dist_infer / dist_fwd
  state_mean / state_std : the global mean & std of each state distribution per t

Diagnostic only: eval()/no_grad(), no training, no parameter updates, the sampler
itself is the project's unmodified p_sample loop.

Usage
-----
    python tools/diagnose_exposure_bias.py \
        --checkpoint <run_dir> --split val --num_batches 50 \
        --output_dir ./diagnostics/exposure_bias --device cuda:0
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
# allow importing the sibling diagnostic module (shared checkpoint/data plumbing)
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.layer.nsdiff_utils import (                          # noqa: E402
    q_sample, cal_forward_noise, p_sample, p_sample_t_1to0,
)
# reuse the exact same checkpoint/data/model plumbing as the reverse-error tool
from diagnose_reverse_error import (                          # noqa: E402
    resolve_checkpoint_dir, load_args_dict, build_experiment,
    prepare_batch, schedule_scalars, _mark_high_noise,
)


# =====================================================================
# the actual reverse (inference) chain, instrumented per level t
# =====================================================================
@torch.no_grad()
def reverse_trajectory(model, prep):
    """Run the project's real reverse sampler and capture the state at every level.

    Returns infer[t] = Y_t^infer for t in {0, ..., T-1}, where infer[t] (t>=1) is the
    state FED INTO p_sample(t) and infer[0] is the final p_sample_t_1to0 output.
    This mirrors p_sample_loop exactly (same prior start, same per-step calls).
    """
    bx, bxm = prep["batch_x"], prep["batch_x_mark"]
    y_0_hat, gx = prep["y_0_hat"], prep["gx"]
    y_T_mean = y_0_hat
    T = model.num_timesteps

    z = torch.randn_like(y_T_mean)
    cur_y = gx.sqrt() * z + y_T_mean          # Y_{T-1}: prior sample (sampler start)

    infer = {}
    for t in reversed(range(1, T)):           # t = T-1, ..., 1
        infer[t] = cur_y                      # state at level t (input to p_sample(t))
        cur_y = p_sample(
            model, bx, bxm, cur_y, y_0_hat, gx, y_T_mean, t,
            model.alphas, model.one_minus_alphas_bar_sqrt,
            model.alphas_cumprod, model.alphas_cumprod_sum,
            model.alphas_cumprod_prev, model.alphas_cumprod_sum_prev,
            model.betas_tilde, model.betas_bar,
            model.betas_tilde_m_1, model.betas_bar_m_1,
        )
    # final 1 -> 0 refinement (the sampler's actual X_0 output)
    infer[0] = p_sample_t_1to0(
        model, bx, bxm, cur_y, y_0_hat, gx, y_T_mean,
        model.one_minus_alphas_bar_sqrt, model.alphas,
        model.alphas_cumprod, model.alphas_cumprod_sum,
        model.alphas_cumprod_prev, model.alphas_cumprod_sum_prev,
        model.betas_tilde, model.betas_bar,
        model.betas_tilde_m_1, model.betas_bar_m_1,
    )
    return infer


# =====================================================================
# main diagnostic loop
# =====================================================================
@torch.no_grad()
def run_diagnostics(exp, loader, num_batches):
    model = exp.model
    device = exp.device
    T = model.num_timesteps

    # accumulators (per level t)
    sum_dist_infer = np.zeros(T)
    sum_dist_fwd = np.zeros(T)
    sum_state_infer = np.zeros(T)   # sum of values  -> mean
    sumsq_state_infer = np.zeros(T)  # sum of squares -> std
    sum_state_fwd = np.zeros(T)
    sumsq_state_fwd = np.zeros(T)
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

        # 1) the REAL inference trajectory (stochastic, conditions on its own states)
        infer = reverse_trajectory(model, prep)

        # 2) per level: compare to the forward (formula-noised) state from TRUE Y0
        B = Y0.shape[0]
        for t in range(T):
            t_vec = torch.full((B,), t, dtype=torch.long, device=device)
            e = torch.randn_like(Y0)
            fwd_noise = cal_forward_noise(model.betas_tilde, model.betas_bar,
                                          gx, y_sigma, t_vec)
            y_fwd = q_sample(Y0, y_T_mean, model.alphas_bar_sqrt,
                             model.one_minus_alphas_bar_sqrt, t_vec,
                             noise=e * fwd_noise.sqrt())
            y_inf = infer[t]

            d_inf = (y_inf - Y0) ** 2
            d_fwd = (y_fwd - Y0) ** 2

            sum_dist_infer[t] += float(d_inf.sum())
            sum_dist_fwd[t] += float(d_fwd.sum())
            sum_state_infer[t] += float(y_inf.sum())
            sumsq_state_infer[t] += float((y_inf ** 2).sum())
            sum_state_fwd[t] += float(y_fwd.sum())
            sumsq_state_fwd[t] += float((y_fwd ** 2).sum())
            cnt[t] += y_inf.numel()

        n_done += 1
        print(f"  processed batch {n_done}/{num_batches} (B={B})", flush=True)

    if n_done == 0:
        raise RuntimeError("no batches were processed (empty loader?).")

    cnt = np.maximum(cnt, 1.0)
    mean_infer = sum_state_infer / cnt
    mean_fwd = sum_state_fwd / cnt
    std_infer = np.sqrt(np.maximum(sumsq_state_infer / cnt - mean_infer ** 2, 0.0))
    std_fwd = np.sqrt(np.maximum(sumsq_state_fwd / cnt - mean_fwd ** 2, 0.0))

    stats = {
        "dist_infer": sum_dist_infer / cnt,
        "dist_fwd": sum_dist_fwd / cnt,
        "mean_infer": mean_infer,
        "mean_fwd": mean_fwd,
        "std_infer": std_infer,
        "std_fwd": std_fwd,
    }
    return stats, n_done


# =====================================================================
# CSV + plots + summary
# =====================================================================
def write_csv(path, T, betas, alphas, abar, stats):
    gap = stats["dist_infer"] - stats["dist_fwd"]
    ratio = stats["dist_infer"] / (stats["dist_fwd"] + 1e-12)
    cols = ["t", "beta_t", "alpha_t", "alpha_bar_t",
            "dist_infer", "dist_fwd", "exposure_gap", "exposure_ratio",
            "state_mean_infer", "state_mean_fwd", "state_std_infer", "state_std_fwd"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for t in range(T):
            w.writerow([
                t, betas[t], alphas[t], abar[t],
                stats["dist_infer"][t], stats["dist_fwd"][t], gap[t], ratio[t],
                stats["mean_infer"][t], stats["mean_fwd"][t],
                stats["std_infer"][t], stats["std_fwd"][t],
            ])
    return gap, ratio


def make_plots(out_dir, T, stats, gap, ratio):
    ts = np.arange(T)

    # 1) distance-to-X0: realized vs schedule-assumed noise magnitude (PRIMARY)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ts, stats["dist_infer"], "-o", ms=3, label="inference chain  E||Y_t-Y0||^2")
    ax.plot(ts, stats["dist_fwd"], "-s", ms=3, label="forward formula  E||Y_t-Y0||^2")
    ax.set_xlabel("diffusion step t (0 = clean / end of sampling, T-1 = X_T start)")
    ax.set_ylabel("distance to true X0")
    ax.set_title("Inference state vs forward-noised state (distance to X0)")
    _mark_high_noise(ax, T); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "dist_to_x0_vs_t.png"), dpi=150); plt.close(fig)

    # 2) exposure gap (the bias) -- absolute and ratio
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ts, gap, "-o", ms=3, color="crimson")
    ax.axhline(0.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("diffusion step t (0 = clean, T-1 = X_T start)")
    ax.set_ylabel("dist_infer - dist_fwd")
    ax.set_title("Exposure-bias gap vs t  (>0 = chain noisier/driftier than training state)")
    _mark_high_noise(ax, T); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exposure_gap_vs_t.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ts, ratio, "-o", ms=3, color="darkorange")
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("diffusion step t (0 = clean, T-1 = X_T start)")
    ax.set_ylabel("dist_infer / dist_fwd")
    ax.set_title("Exposure-bias ratio vs t")
    _mark_high_noise(ax, T); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exposure_ratio_vs_t.png"), dpi=150); plt.close(fig)

    # 3) state std: realized dispersion vs schedule (location-scale match)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ts, stats["std_infer"], "-o", ms=3, label="inference chain std")
    ax.plot(ts, stats["std_fwd"], "-s", ms=3, label="forward formula std")
    ax.set_xlabel("diffusion step t (0 = clean, T-1 = X_T start)")
    ax.set_ylabel("state std")
    ax.set_title("State dispersion: inference vs forward")
    _mark_high_noise(ax, T); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "state_std_vs_t.png"), dpi=150); plt.close(fig)

    # 4) state mean: location match
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ts, stats["mean_infer"], "-o", ms=3, label="inference chain mean")
    ax.plot(ts, stats["mean_fwd"], "-s", ms=3, label="forward formula mean")
    ax.set_xlabel("diffusion step t (0 = clean, T-1 = X_T start)")
    ax.set_ylabel("state mean")
    ax.set_title("State location: inference vs forward")
    _mark_high_noise(ax, T); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "state_mean_vs_t.png"), dpi=150); plt.close(fig)


def print_summary(stats, gap, ratio):
    T = len(gap)

    def region(arr):
        lo = max(int(round(T * 0.2)), 1)
        mlo, mhi = int(round(T * 0.4)), int(round(T * 0.6))
        return (float(np.mean(arr[:lo])),
                float(np.mean(arr[mlo:mhi])) if mhi > mlo else float("nan"),
                float(np.mean(arr[T - lo:])))

    print("\n================ EXPOSURE-BIAS SUMMARY ================")
    print("(t=0 clean / end of sampling, t=T-1 = X_T start / high noise)\n")
    a, b, c = region(stats["dist_infer"])
    print("dist_infer (chain)   -> low t {:.4e} | mid {:.4e} | high t {:.4e}".format(a, b, c))
    a, b, c = region(stats["dist_fwd"])
    print("dist_fwd   (formula) -> low t {:.4e} | mid {:.4e} | high t {:.4e}".format(a, b, c))
    a, b, c = region(gap)
    print("exposure_gap         -> low t {:.4e} | mid {:.4e} | high t {:.4e}".format(a, b, c))
    a, b, c = region(ratio)
    print("exposure_ratio       -> low t {:.3f}   | mid {:.3f}   | high t {:.3f}".format(a, b, c))
    print("\nMax |exposure_gap|   step: t={} ({:.4e})".format(int(np.argmax(np.abs(gap))), float(gap[int(np.argmax(np.abs(gap)))])))
    print("Max exposure_ratio   step: t={} ({:.3f})".format(int(np.argmax(ratio)), float(np.max(ratio))))
    print("======================================================\n")


def main():
    ap = argparse.ArgumentParser(description="Measure exposure bias along the NsDiff reverse chain.")
    ap.add_argument("--checkpoint", required=True,
                    help="run directory (model.pth / cond_pred_model*.pth / args.json) or model.pth path")
    ap.add_argument("--config", default="", help="optional args.json (defaults to <checkpoint>/args.json)")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--num_batches", type=int, default=50)
    ap.add_argument("--output_dir", default="./diagnostics/exposure_bias")
    ap.add_argument("--device", default="", help="override device, e.g. cuda:0 / cpu")
    ap.add_argument("--data_path", default="", help="override dataset root if data moved")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fast", action="store_true",
                    help="use truncated fast val/test loaders (smoke test only)")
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
    betas, alphas, abar, _kappa = schedule_scalars(exp.model)

    csv_path = out_dir / "exposure_bias_stats.csv"
    gap, ratio = write_csv(csv_path, T, betas, alphas, abar, stats)
    print(f"[csv] {csv_path}")

    make_plots(str(out_dir), T, stats, gap, ratio)
    print(f"[plots] written to {out_dir}")

    print_summary(stats, gap, ratio)


if __name__ == "__main__":
    main()
