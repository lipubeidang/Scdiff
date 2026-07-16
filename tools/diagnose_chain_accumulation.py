"""
diagnose_chain_accumulation.py
==============================
Isolate the PURE reverse-chain accumulated error of NsDiff.

Idea (same identical start -> e_T = 0)
--------------------------------------
For each sample we put BOTH trajectories on the exact same in-distribution start at
the noisiest level, then let only the free chain run on its own outputs:

    Y_{T-1}^free = Y_{T-1}^bridge = q_sample(Y0, T-1)            # e_{T-1} = 0
    Y_{T-1}^free -> Y_{T-2}^free -> ... -> Y_0^free             # free-running

and at every level compare to the training "bridge" state

    Y_t^bridge = q_sample(Y0, t)          (the location-scale forward bridge Y0->F_X)
    e_t = E|| Y_t^free - Y_t^bridge ||^2

Because the two start identical (e_{T-1}=0) and the bridge is the trajectory a
perfect denoiser would retrace, any growth of e_t as t decreases is PURE reverse
transition error accumulating step by step -- no startup/terminal-SNR gap, no
irreducible forecast error (both are anchored to the same true Y0).

NOTE on the start point
-----------------------
We start from the BRIDGE terminal q_sample(Y0, T-1) (which contains Y0), NOT the
prior N(F_X, G_X). Those two differ exactly by the terminal-SNR gap; starting from
the prior would make e_{T-1} ~ that gap instead of 0. Use --from_prior to start
from the real prior sample (then e_{T-1} is the startup gap and the curve is
"accumulation on top of the real sampler start").

Choices
-------
* coherent bridge noise: one standard-normal direction eps_b per sample, scaled per
  level by the forward noise magnitude -> e_{T-1} is exactly 0 (no variance floor).
* reverse advance: deterministic posterior MEAN by default (separates accumulation
  from sampling noise). --stochastic uses the project's real p_sample (injected z).

Diagnostic only: eval()/no_grad(), no training, sampler/MSM untouched.

Usage
-----
    python tools/diagnose_chain_accumulation.py \
        --checkpoint <run_dir> --split val --num_batches 50 \
        --output_dir ./diagnostics/chain_accumulation --device cuda:0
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

from src.layer.nsdiff_utils import (                              # noqa: E402
    q_sample, cal_forward_noise, p_sample, p_sample_t_1to0,
)
from diagnose_reverse_error import (                              # noqa: E402
    resolve_checkpoint_dir, load_args_dict, build_experiment,
    prepare_batch, schedule_scalars, _mark_high_noise, reverse_mean_from_eps,
)


def bridge_state(model, Y0, y_T_mean, gx, y_sigma, t_vec, eps_b):
    """Y_t^bridge = q_sample(Y0, t) using a FIXED standard-noise direction eps_b
    (scaled per level by the forward noise magnitude) so the path is coherent."""
    fwd_noise = cal_forward_noise(model.betas_tilde, model.betas_bar, gx, y_sigma, t_vec)
    return q_sample(Y0, y_T_mean, model.alphas_bar_sqrt,
                    model.one_minus_alphas_bar_sqrt, t_vec, noise=eps_b * fwd_noise.sqrt())


def reverse_step_mean(model, prep, y_in, t_vec, step):
    """Deterministic reverse posterior mean of Y_{step-1} given y_in (p_sample mean
    without the injected z), using the model's predicted eps + sigma."""
    bx, bxm = prep["batch_x"], prep["batch_x_mark"]
    y_0_hat, gx = prep["y_0_hat"], prep["gx"]
    eps_pred, sigma = model(bx, bxm, y_in, y_0_hat, gx, t_vec)
    return reverse_mean_from_eps(model, y_in, t_vec, step, gx, y_0_hat, eps_pred, sigma)


def reverse_step_stochastic(model, prep, y_in, step):
    """One real stochastic reverse step (project's p_sample / p_sample_t_1to0)."""
    bx, bxm = prep["batch_x"], prep["batch_x_mark"]
    y_0_hat, gx = prep["y_0_hat"], prep["gx"]
    common = (model.alphas, model.one_minus_alphas_bar_sqrt,
              model.alphas_cumprod, model.alphas_cumprod_sum,
              model.alphas_cumprod_prev, model.alphas_cumprod_sum_prev,
              model.betas_tilde, model.betas_bar,
              model.betas_tilde_m_1, model.betas_bar_m_1)
    if step >= 1:
        return p_sample(model, bx, bxm, y_in, y_0_hat, gx, y_0_hat, step, *common)
    return p_sample_t_1to0(
        model, bx, bxm, y_in, y_0_hat, gx, y_0_hat,
        model.one_minus_alphas_bar_sqrt, model.alphas,
        model.alphas_cumprod, model.alphas_cumprod_sum,
        model.alphas_cumprod_prev, model.alphas_cumprod_sum_prev,
        model.betas_tilde, model.betas_bar,
        model.betas_tilde_m_1, model.betas_bar_m_1,
    )


@torch.no_grad()
def run_diagnostics(exp, loader, num_batches, stochastic=False, from_prior=False):
    model = exp.model
    device = exp.device
    T = model.num_timesteps

    sum_e = np.zeros(T)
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

        # coherent bridge noise direction (fixed across levels) for THIS batch
        eps_b = torch.randn_like(Y0)

        def t_vec(t):
            return torch.full((B,), t, dtype=torch.long, device=device)

        # --- start point at the noisiest level (T-1) ---
        if from_prior:
            # real sampler start (does NOT contain Y0) -> e_{T-1} is the startup gap
            y_free = gx.sqrt() * torch.randn_like(y_T_mean) + y_T_mean
        else:
            # bridge terminal (contains Y0) -> e_{T-1} == 0 by construction
            y_free = bridge_state(model, Y0, y_T_mean, gx, y_sigma, t_vec(T - 1), eps_b)

        # e at the start level
        br = bridge_state(model, Y0, y_T_mean, gx, y_sigma, t_vec(T - 1), eps_b)
        sum_e[T - 1] += float(((y_free - br) ** 2).sum())
        cnt[T - 1] += y_free.numel()

        # --- free-run downward, compare to the bridge at every level ---
        for t in range(T - 1, 0, -1):          # steps t -> t-1, t = T-1 .. 1
            if stochastic:
                y_free = reverse_step_stochastic(model, prep, y_free, t)
            else:
                y_free = reverse_step_mean(model, prep, y_free, t_vec(t), t)
            br = bridge_state(model, Y0, y_T_mean, gx, y_sigma, t_vec(t - 1), eps_b)
            sum_e[t - 1] += float(((y_free - br) ** 2).sum())
            cnt[t - 1] += y_free.numel()

        n_done += 1
        print(f"  processed batch {n_done}/{num_batches} (B={B})", flush=True)

    if n_done == 0:
        raise RuntimeError("no batches were processed (empty loader?).")

    cnt = np.maximum(cnt, 1.0)
    return {"accum_error": sum_e / cnt}, n_done


def write_csv(path, T, betas, abar, stats):
    e = stats["accum_error"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "beta_t", "alpha_bar_t", "accum_error"])
        for t in range(T):
            w.writerow([t, betas[t], abar[t], e[t]])


def make_plots(out_dir, T, stats, from_prior):
    ts = np.arange(T)
    e = stats["accum_error"]
    start_note = "real prior start (e_{T-1}=startup gap)" if from_prior \
        else "identical start (e_{T-1}=0)"

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(ts, e, "-o", ms=3, color="teal")
    ax.set_xlabel("level t  (chain starts at t=T-1 on the RIGHT, denoises leftward)")
    ax.set_ylabel(r"$e_t = E\| Y_t^{free} - Y_t^{bridge}\|^2$")
    ax.set_title(f"Pure reverse-chain accumulated error  ({start_note})")
    # the chain STARTS at high t (right); error accumulates as t decreases (leftward)
    lo = int(round(T * 0.8))
    ax.axvspan(lo - 0.5, T - 0.5, color="green", alpha=0.06)
    ax.text(0.99, 0.05, "chain start\n(t=T-1)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color="darkgreen")
    ax.text(0.01, 0.95, "end of sampling\n(t=0)", transform=ax.transAxes,
            ha="left", va="top", fontsize=8, color="black")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "accum_error_vs_t.png"), dpi=150); plt.close(fig)


def print_summary(stats, from_prior):
    e = stats["accum_error"]
    T = len(e)
    print("\n============== REVERSE-CHAIN ACCUMULATION SUMMARY ==============")
    print("(chain starts at t=T-1; error should grow as t decreases if it accumulates)\n")
    print(f"start mode: {'real prior' if from_prior else 'bridge terminal (identical start)'}")
    print(f"e[T-1] (start) = {e[T-1]:.4e}   {'(=startup gap)' if from_prior else '(should be ~0)'}")
    print(f"e[T//2]        = {e[T // 2]:.4e}")
    print(f"e[0]   (end)   = {e[0]:.4e}")
    if e[T - 1] > 1e-9:
        print(f"e[0] / e[T-1]  = {e[0] / e[T-1]:.3f}")
    print(f"growth e[0]-e[T-1] = {e[0] - e[T-1]:.4e}")
    print(f"max e at t={int(np.argmax(e))} ({float(np.max(e)):.4e})")
    print("===============================================================\n")


def main():
    ap = argparse.ArgumentParser(description="Pure reverse-chain accumulated-error diagnostic for NsDiff.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--num_batches", type=int, default=50)
    ap.add_argument("--output_dir", default="./diagnostics/chain_accumulation")
    ap.add_argument("--device", default="")
    ap.add_argument("--data_path", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--stochastic", action="store_true",
                    help="advance with the real stochastic sampler instead of the posterior mean")
    ap.add_argument("--from_prior", action="store_true",
                    help="start from the real prior N(F_X,G_X) (e_{T-1}=startup gap) instead of the bridge terminal")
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
    print(f"[mode] start={'prior' if args.from_prior else 'bridge-terminal'} "
          f"advance={'stochastic' if args.stochastic else 'mean'}")

    exp = build_experiment(args_dict, ckpt_dir, args.device, data_path_override, fast=args.fast)
    loader = {"train": exp.train_loader, "val": exp.val_loader,
              "test": exp.test_loader}[args.split]
    print(f"[split] {args.split} | num_batches={args.num_batches} | T={exp.model.num_timesteps} | device={exp.device}")

    stats, n_done = run_diagnostics(exp, loader, args.num_batches,
                                    stochastic=args.stochastic, from_prior=args.from_prior)
    print(f"[done] aggregated over {n_done} batches")

    T = exp.model.num_timesteps
    betas, _alphas, abar, _kappa = schedule_scalars(exp.model)

    csv_path = out_dir / "chain_accumulation_stats.csv"
    write_csv(csv_path, T, betas, abar, stats)
    print(f"[csv] {csv_path}")

    make_plots(str(out_dir), T, stats, args.from_prior)
    print(f"[plots] written to {out_dir}")

    print_summary(stats, args.from_prior)


if __name__ == "__main__":
    main()
