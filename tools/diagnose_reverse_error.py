"""
diagnose_reverse_error.py
=========================
Diagnostic-ONLY analysis of the NsDiff reverse diffusion chain.

Goal
----
For every diffusion step t, estimate the *reverse one-step mean error* -- i.e. how
much the denoiser's noise-prediction error translates into an error of the reverse
transition mean mu(Y_t, t) -> Y_{t-1}. We want to know whether the (currently
fixed, linear) noise schedule amplifies this error at some steps, ESPECIALLY at
the high-noise / reverse-startup end (X_T -> X_{T-1}).

Two curves are produced per step t:

  * REAL  (main curve): build the noisy state from the TRUE future Y0 with NsDiff's
    OWN forward diffusion (q_sample + cal_forward_noise, exactly as in training):
            Y_t_real = q_sample(Y0, t, eps * sqrt(forward_noise))
    This is the distribution of states the denoiser was actually trained on.

  * PRIOR (auxiliary curve): build the noisy state from a prior-induced pseudo
    future  Y0_tilde ~ N(f_phi(X), g_psi(X))  (the same conditional prior the
    sampler starts from). This measures the train/inference MISMATCH that MSM
    targets -- it is NOT "the correct" state, only a reference.

This script NEVER trains, NEVER updates parameters, NEVER touches the sampler or
the MSM training path. It only does forward passes under torch.no_grad()/eval().

Reverse mean
------------
NsDiff is NOT a standard DDPM (it uses a location-scale forward noise built from
g_psi/y_sigma and an estimated Sigma_{Y0}). We therefore do NOT use the textbook
kappa_t = beta_t^2 / (alpha_t (1-abar_t)) closed form for the main result. Instead
we replicate the project's actual reverse mean (src/layer/nsdiff_utils.p_sample /
p_sample_t_1to0) and define the one-step error directly as

        R_t = E[ || mu(Y_t, t, eps_theta) - mu(Y_t, t, eps_true) ||^2 ]

where both means share the model's sigma_theta, so the difference is purely the
effect of the noise-prediction error. The DDPM kappa_t is still reported in the
CSV / a plot, labelled "diagnostic only".

Usage
-----
    python tools/diagnose_reverse_error.py \
        --checkpoint <run_dir>            # dir with model.pth / cond_pred_model*.pth / args.json
        --split val \
        --num_batches 50 \
        --output_dir ./diagnostics/reverse_error

`--config` may point at an args.json explicitly; otherwise <checkpoint>/args.json
is used. Run from the repo root (configs/nsdiff.yml is loaded by a relative path).
"""

import argparse
import csv
import json
import os
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

# --- make the repo importable and force a non-interactive matplotlib backend ---
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --- reuse the project's own forward/reverse building blocks (do NOT reimplement) -
from src.experiments.NsDiff import NsDiffForecast            # noqa: E402
from src.layer.nsdiff_utils import (                          # noqa: E402
    q_sample, cal_forward_noise, extract, calc_gammas,
)
from src.utils.sigma import wv_sigma_trailing                 # noqa: E402

EPS = 10e-8  # identical to the constant used across the NsDiff codebase


# =====================================================================
# checkpoint / config plumbing
# =====================================================================
def resolve_checkpoint_dir(checkpoint: str) -> Path:
    """Accept either a run directory or a path to model.pth; return the run dir."""
    p = Path(checkpoint).resolve()
    if p.is_file():
        p = p.parent
    if not p.is_dir():
        raise FileNotFoundError(f"checkpoint path does not exist: {checkpoint}")
    required = ["model.pth", "cond_pred_model.pth", "cond_pred_model_g.pth"]
    missing = [r for r in required if not (p / r).exists()]
    if missing:
        raise FileNotFoundError(
            f"run dir '{p}' is missing checkpoint files: {missing}. "
            f"Expected the three NsDiff weight files saved by NSDiffEarlyStopping."
        )
    return p


def load_args_dict(config: str, ckpt_dir: Path) -> dict:
    """Load the experiment configuration (args.json snapshot)."""
    if config:
        cfg_path = Path(config).resolve()
        if cfg_path.is_dir():
            cfg_path = cfg_path / "args.json"
    else:
        cfg_path = ckpt_dir / "args.json"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"could not find args.json at '{cfg_path}'. Pass --config explicitly "
            f"(NsDiff stores the full run config as args.json in the run dir)."
        )
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_experiment(args_dict: dict, ckpt_dir: Path, device_override: str,
                     data_path_override: str, fast: bool = False):
    """Reconstruct the NsDiffForecast experiment and load the trained weights.

    We deliberately only call _init_data_loader + _init_model (NOT _setup/run), so
    we avoid spawning the metrics multiprocessing pool and any training side effects.

    fast=False (default) uses the FULL val/test split. fast=True uses the truncated
    `MultivariateFast` loaders (one window per series) -- only for quick smoke tests.
    """
    valid = {f.name for f in fields(NsDiffForecast)}
    kwargs = {k: v for k, v in args_dict.items() if k in valid}
    if device_override:
        kwargs["device"] = device_override
    if data_path_override:
        kwargs["data_path"] = data_path_override
    # never resume a stale run_checkpoint, never load pretrain F/G here
    kwargs["no_resume"] = True
    kwargs["load_pretrain"] = False

    exp = NsDiffForecast(**kwargs)

    # data first (model init needs dataset.num_features / freq); loaders unshuffled.
    # fast_test/fast_val default to the full split so diagnostics see real statistics.
    exp._init_data_loader(shuffle=False, fast_test=fast, fast_val=fast)
    exp._init_model()

    device = exp.device
    exp.model.load_state_dict(torch.load(ckpt_dir / "model.pth", map_location=device))
    exp.cond_pred_model.load_state_dict(
        torch.load(ckpt_dir / "cond_pred_model.pth", map_location=device))
    exp.cond_pred_model_g.load_state_dict(
        torch.load(ckpt_dir / "cond_pred_model_g.pth", map_location=device))
    if getattr(exp, "terminal_adapter", None) is not None:
        adapter_path = ckpt_dir / "terminal_adapter.pth"
        if adapter_path.exists():
            exp.terminal_adapter.load_state_dict(
                torch.load(adapter_path, map_location=device))
            exp.terminal_adapter.eval()
        else:
            print("[terminal_adapter] checkpoint missing; using initialized adapter.")
    if getattr(exp, "mean_corrector", None) is not None:
        corrector_path = ckpt_dir / "mean_corrector.pth"
        if corrector_path.exists():
            exp.mean_corrector.load_state_dict(
                torch.load(corrector_path, map_location=device))
            exp.mean_corrector.eval()
        else:
            print("[mean_correction] checkpoint missing; using initialized corrector.")

    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()
    return exp


# =====================================================================
# reverse one-step mean (mirrors p_sample / p_sample_t_1to0 exactly)
# =====================================================================
def reverse_mean_from_eps(model, y_t, t_vec, step, gx, y_T_mean, eps, sigma_theta):
    """Posterior mean of the reverse transition Y_t -> Y_{t-1}, given a noise
    estimate `eps` and the model variance `sigma_theta`.

    This replicates src/layer/nsdiff_utils.p_sample (for step>=1) and
    p_sample_t_1to0 (for step==0) WITHOUT the stochastic z term and WITHOUT calling
    the model again -- so feeding eps_pred vs eps_true isolates the contribution of
    the denoiser's noise-prediction error to the one-step mean.

    All of sigma_y0_hat / forward `noise` / gammas depend only on (gx, sigma_theta),
    not on eps, so they cancel in the (mu_pred - mu_true) difference.
    """
    alpha_t = extract(model.alphas, t_vec, y_t)
    sqrt_one_minus_abar_t = extract(model.one_minus_alphas_bar_sqrt, t_vec, y_t)
    sqrt_alpha_bar_t = (1 - sqrt_one_minus_abar_t.square()).sqrt()

    b_tilde_m1 = extract(model.betas_tilde_m_1, t_vec, y_t)
    b_bar_m1 = extract(model.betas_bar_m_1, t_vec, y_t)
    b_tilde = extract(model.betas_tilde, t_vec, y_t)
    b_bar = extract(model.betas_bar, t_vec, y_t)

    # estimate Sigma_{Y0} exactly as the sampler does
    lambda_0 = alpha_t * (1 - alpha_t) * b_tilde_m1
    lambda_1 = ((1 - alpha_t) ** 2 * b_tilde_m1
                + alpha_t * (1 - alpha_t) * (b_bar_m1 - b_tilde_m1)) * gx \
        - sigma_theta * (alpha_t * b_tilde_m1 + alpha_t * (1 - alpha_t))
    lambda_2 = gx ** 2 * (1 - alpha_t) ** 2 * (b_bar_m1 - b_tilde_m1) \
        - sigma_theta * gx * (alpha_t * b_bar_m1 - alpha_t * b_tilde_m1 + (1 - alpha_t) ** 2)
    # clamp the discriminant: diagnostic-only guard against rare fp negativity
    disc = (lambda_1 ** 2 - 4 * lambda_0 * lambda_2).clamp(min=0.0)
    sigma_y0_hat = (-lambda_1 + disc.sqrt()) / (2 * lambda_0)

    noise = ((b_bar - b_tilde) * gx + b_tilde * sigma_y0_hat).clamp(min=0.0)

    y0_reparam = 1.0 / sqrt_alpha_bar_t * (
        y_t - (1 - sqrt_alpha_bar_t) * y_T_mean - eps * noise.sqrt())

    if step == 0:
        # final 1 -> 0 step: mean is just the y0 reparameterization (p_sample_t_1to0)
        return y0_reparam

    gamma_0, gamma_1, gamma_2 = calc_gammas(
        model.alphas, model.alphas_cumprod, model.alphas_cumprod_sum,
        model.alphas_cumprod_prev, model.alphas_cumprod_sum_prev,
        model.betas_tilde_m_1, model.betas_bar_m_1, gx, sigma_y0_hat, t_vec,
    )
    return gamma_0 * y0_reparam + gamma_1 * y_t + gamma_2 * y_T_mean


# =====================================================================
# per-batch prep (mirrors NsDiff._process_train_batch inputs)
# =====================================================================
def prepare_batch(exp, batch_x, batch_y, batch_x_mark, batch_y_mark):
    device = exp.device
    batch_x = batch_x.to(device).float()
    batch_y = batch_y.to(device).float()
    batch_x_mark = batch_x_mark.to(device).float()
    batch_y_mark = batch_y_mark.to(device).float()

    pred_len = exp.pred_len
    label_len = exp.label_len
    Y0 = batch_y[:, -pred_len:, :]

    # trailing rolling variance of the (history+future) signal -> y_sigma (B,O,N)
    y_sigma = wv_sigma_trailing(
        torch.cat([batch_x, batch_y], dim=1), exp.rolling_length)
    y_sigma = y_sigma[:, -pred_len:, :] + EPS

    # decoder input / marks exactly as the training/val code builds them
    batch_y_mark_input = torch.cat(
        [batch_x_mark[:, -label_len:, :], batch_y_mark], dim=1)
    dec_inp_pred = torch.zeros(
        [batch_x.size(0), pred_len, exp.dataset.num_features], device=device)
    dec_inp_label = batch_x[:, -label_len:, :]
    dec_inp = torch.cat([dec_inp_label, dec_inp_pred], dim=1)

    # conditional prior heads: f_phi (mean) and g_psi (variance)
    y_0_hat, _ = exp.cond_pred_model(batch_x, batch_x_mark, dec_inp, batch_y_mark_input)
    gx = exp.cond_pred_model_g(batch_x) + EPS
    if getattr(exp, "mean_corrector", None) is not None:
        y_0_hat, _mean_delta = exp._apply_mean_correction(y_0_hat, gx, batch_x)

    return {
        "batch_x": batch_x, "batch_x_mark": batch_x_mark,
        "Y0": Y0, "y_sigma": y_sigma,
        "y_0_hat": y_0_hat, "gx": gx,
    }


# =====================================================================
# main diagnostic loop
# =====================================================================
@torch.no_grad()
def run_diagnostics(exp, loader, num_batches, prior_min_var=1e-8):
    model = exp.model
    device = exp.device
    T = model.num_timesteps

    sum_eps_real = np.zeros(T)
    sum_rev_real = np.zeros(T)
    sum_eps_prior = np.zeros(T)
    sum_rev_prior = np.zeros(T)
    cnt = np.zeros(T)

    n_done = 0
    for batch in loader:
        if n_done >= num_batches:
            break
        # torch_timeseries loaders yield: x, y, origin_x, origin_y, x_mark, y_mark
        batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
        prep = prepare_batch(exp, batch_x, batch_y, batch_x_mark, batch_y_mark)

        bx, bxm = prep["batch_x"], prep["batch_x_mark"]
        Y0, y_sigma = prep["Y0"], prep["y_sigma"]
        y_0_hat, gx = prep["y_0_hat"], prep["gx"]
        y_T_mean = y_0_hat

        # prior-induced pseudo future pieces (detached; reference curve only)
        f_phi = y_0_hat.detach()
        g_psi = gx.detach().clamp(min=prior_min_var)

        B = Y0.shape[0]
        for step in range(T):
            t_vec = torch.full((B,), step, dtype=torch.long, device=device)

            # ---------------- REAL: Y_t from the TRUE future Y0 ----------------
            e = torch.randn_like(Y0)
            fwd_noise = cal_forward_noise(model.betas_tilde, model.betas_bar,
                                          gx, y_sigma, t_vec)
            y_t_real = q_sample(Y0, y_T_mean, model.alphas_bar_sqrt,
                                model.one_minus_alphas_bar_sqrt, t_vec,
                                noise=e * fwd_noise.sqrt())
            eps_pred_real, sigma_real = model(bx, bxm, y_t_real, y_0_hat, gx, t_vec)
            eps_err_real = (eps_pred_real - e) ** 2
            mu_pred = reverse_mean_from_eps(model, y_t_real, t_vec, step, gx,
                                            y_T_mean, eps_pred_real, sigma_real)
            mu_true = reverse_mean_from_eps(model, y_t_real, t_vec, step, gx,
                                            y_T_mean, e, sigma_real)
            rev_err_real = (mu_pred - mu_true) ** 2

            # ---------- PRIOR: Y_t from Y0_tilde ~ N(f_phi, g_psi) ----------
            z = torch.randn_like(f_phi)
            y0_tilde = f_phi + g_psi.sqrt() * z
            eps_prior = torch.randn_like(y0_tilde)
            fwd_noise_p = cal_forward_noise(model.betas_tilde, model.betas_bar,
                                            gx, y_sigma, t_vec)
            y_t_prior = q_sample(y0_tilde, f_phi, model.alphas_bar_sqrt,
                                 model.one_minus_alphas_bar_sqrt, t_vec,
                                 noise=eps_prior * fwd_noise_p.sqrt())
            eps_pred_prior, sigma_prior = model(bx, bxm, y_t_prior, y_0_hat, gx, t_vec)
            eps_err_prior = (eps_pred_prior - eps_prior) ** 2
            mu_pred_p = reverse_mean_from_eps(model, y_t_prior, t_vec, step, gx,
                                              y_T_mean, eps_pred_prior, sigma_prior)
            mu_true_p = reverse_mean_from_eps(model, y_t_prior, t_vec, step, gx,
                                              y_T_mean, eps_prior, sigma_prior)
            rev_err_prior = (mu_pred_p - mu_true_p) ** 2

            # ---------------- accumulate (sum + element count) ----------------
            sum_eps_real[step] += float(eps_err_real.sum())
            sum_rev_real[step] += float(rev_err_real.sum())
            sum_eps_prior[step] += float(eps_err_prior.sum())
            sum_rev_prior[step] += float(rev_err_prior.sum())
            cnt[step] += eps_err_real.numel()

        n_done += 1
        print(f"  processed batch {n_done}/{num_batches} (B={B})", flush=True)

    if n_done == 0:
        raise RuntimeError("no batches were processed (empty loader?).")

    cnt = np.maximum(cnt, 1.0)
    stats = {
        "eps_mse_real": sum_eps_real / cnt,
        "reverse_error_real": sum_rev_real / cnt,
        "eps_mse_prior": sum_eps_prior / cnt,
        "reverse_error_prior": sum_rev_prior / cnt,
    }
    return stats, n_done


# =====================================================================
# schedule scalars + CSV + plots + summary
# =====================================================================
def schedule_scalars(model):
    T = model.num_timesteps
    betas = model.betas.detach().cpu().numpy()
    alphas = model.alphas.detach().cpu().numpy()
    abar = model.alphas_cumprod.detach().cpu().numpy()
    kappa = betas ** 2 / (alphas * (1.0 - abar) + 1e-8)
    return betas[:T], alphas[:T], abar[:T], kappa[:T]


def write_csv(path, T, betas, alphas, abar, kappa, stats):
    ratio = stats["reverse_error_prior"] / (stats["reverse_error_real"] + 1e-8)
    cols = ["t", "beta_t", "alpha_t", "alpha_bar_t", "kappa_t",
            "eps_mse_real", "reverse_error_real",
            "eps_mse_prior", "reverse_error_prior", "ratio_prior_over_real"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for t in range(T):
            w.writerow([
                t, betas[t], alphas[t], abar[t], kappa[t],
                stats["eps_mse_real"][t], stats["reverse_error_real"][t],
                stats["eps_mse_prior"][t], stats["reverse_error_prior"][t],
                ratio[t],
            ])
    return ratio


def _mark_high_noise(ax, T):
    """Shade the high-noise / reverse-startup region (last 20% of steps, large t)."""
    lo = int(round(T * 0.8))
    ax.axvspan(lo - 0.5, T - 0.5, color="red", alpha=0.08)
    ax.text(0.99, 0.97, "high-noise /\nreverse startup",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color="darkred")


def make_plots(out_dir, T, betas, kappa, stats, ratio):
    ts = np.arange(T)

    # 1) eps prediction MSE
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ts, stats["eps_mse_real"], "-o", ms=3, label="eps_mse_real")
    ax.plot(ts, stats["eps_mse_prior"], "-s", ms=3, label="eps_mse_prior")
    ax.set_xlabel("diffusion step t (0 = clean, T-1 = high noise)")
    ax.set_ylabel("noise prediction MSE")
    ax.set_title("Noise-prediction MSE vs t")
    _mark_high_noise(ax, T); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "eps_mse_vs_t.png"), dpi=150); plt.close(fig)

    # 2) reverse one-step mean error (linear y)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ts, stats["reverse_error_real"], "-o", ms=3, label="reverse_error_real")
    ax.plot(ts, stats["reverse_error_prior"], "-s", ms=3, label="reverse_error_prior")
    ax.set_xlabel("diffusion step t (0 = clean, T-1 = high noise)")
    ax.set_ylabel("estimated reverse one-step mean error")
    ax.set_title("Reverse one-step mean error vs t")
    _mark_high_noise(ax, T); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "reverse_error_vs_t.png"), dpi=150); plt.close(fig)

    # 3) reverse one-step mean error (log y)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(ts, stats["reverse_error_real"] + 1e-12, "-o", ms=3, label="reverse_error_real")
    ax.semilogy(ts, stats["reverse_error_prior"] + 1e-12, "-s", ms=3, label="reverse_error_prior")
    ax.set_xlabel("diffusion step t (0 = clean, T-1 = high noise)")
    ax.set_ylabel("reverse one-step mean error (log)")
    ax.set_title("Reverse one-step mean error vs t (log scale)")
    _mark_high_noise(ax, T); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "reverse_error_vs_t_logy.png"), dpi=150); plt.close(fig)

    # 4) kappa_t (DDPM closed form -- diagnostic only for NsDiff)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ts, kappa, "-o", ms=3, color="purple")
    ax.set_xlabel("diffusion step t (0 = clean, T-1 = high noise)")
    ax.set_ylabel(r"$\kappa_t=\beta_t^2/(\alpha_t(1-\bar\alpha_t))$")
    ax.set_title("kappa_t vs t  (standard-DDPM diagnostic only; NsDiff is location-scale)")
    _mark_high_noise(ax, T); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "kappa_vs_t.png"), dpi=150); plt.close(fig)

    # 5) prior / real ratio
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ts, ratio, "-o", ms=3, color="green")
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("diffusion step t (0 = clean, T-1 = high noise)")
    ax.set_ylabel("reverse_error_prior / reverse_error_real")
    ax.set_title("Prior/real reverse-error ratio vs t  (>1 = extra train/inference mismatch)")
    _mark_high_noise(ax, T); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "prior_real_ratio_vs_t.png"), dpi=150); plt.close(fig)


def _region_means(arr):
    T = len(arr)
    lo = max(int(round(T * 0.2)), 1)
    hi = max(int(round(T * 0.2)), 1)
    mid_lo = int(round(T * 0.4))
    mid_hi = int(round(T * 0.6))
    return (float(np.mean(arr[:lo])),
            float(np.mean(arr[mid_lo:mid_hi])) if mid_hi > mid_lo else float("nan"),
            float(np.mean(arr[T - hi:])))


def _topk(arr, k=10):
    order = np.argsort(arr)[::-1][:k]
    return [(int(i), float(arr[i])) for i in order]


def print_summary(stats, ratio):
    rev_real = stats["reverse_error_real"]
    rev_prior = stats["reverse_error_prior"]

    def fmt(pairs):
        return ", ".join(f"t={t}:{v:.4e}" for t, v in pairs)

    print("\n================ DIAGNOSTIC SUMMARY ================")
    print("(step convention: t=0 clean end, t=T-1 high-noise / reverse startup)\n")
    print("Top-10 steps by reverse_error_real:")
    print("  " + fmt(_topk(rev_real)))
    print("Top-10 steps by reverse_error_prior:")
    print("  " + fmt(_topk(rev_prior)))
    print("Top-10 steps by ratio_prior_over_real:")
    print("  " + fmt(_topk(ratio)))

    lo, mid, hi = _region_means(rev_real)
    print("\nMean reverse_error_real  -> low-noise first 20%: {:.4e} | middle 20%: {:.4e} | high-noise last 20%: {:.4e}".format(lo, mid, hi))
    lo, mid, hi = _region_means(rev_prior)
    print("Mean reverse_error_prior -> low-noise first 20%: {:.4e} | middle 20%: {:.4e} | high-noise last 20%: {:.4e}".format(lo, mid, hi))

    print("\nMax reverse_error_real step:        t={} ({:.4e})".format(int(np.argmax(rev_real)), float(np.max(rev_real))))
    print("Max reverse_error_prior step:       t={} ({:.4e})".format(int(np.argmax(rev_prior)), float(np.max(rev_prior))))
    print("Max ratio_prior_over_real step:     t={} ({:.4e})".format(int(np.argmax(ratio)), float(np.max(ratio))))
    print("===================================================\n")


def main():
    ap = argparse.ArgumentParser(description="Diagnose NsDiff reverse one-step error per diffusion step.")
    ap.add_argument("--checkpoint", required=True,
                    help="run directory (with model.pth / cond_pred_model*.pth / args.json) or a model.pth path")
    ap.add_argument("--config", default="",
                    help="optional path to args.json (defaults to <checkpoint>/args.json)")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--num_batches", type=int, default=50)
    ap.add_argument("--output_dir", default="./diagnostics/reverse_error")
    ap.add_argument("--device", default="", help="override device, e.g. cuda:0 / cpu")
    ap.add_argument("--data_path", default="", help="override dataset root if data moved")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fast", action="store_true",
                    help="use the truncated fast val/test loaders (smoke test only); "
                         "default uses the FULL split")
    args = ap.parse_args()

    # resolve all user paths to absolute BEFORE chdir (model init uses relative configs/)
    ckpt_dir = resolve_checkpoint_dir(args.checkpoint)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    config_arg = str(Path(args.config).resolve()) if args.config else ""
    data_path_override = str(Path(args.data_path).resolve()) if args.data_path else ""

    os.chdir(REPO_ROOT)  # so "./configs/nsdiff.yml" resolves during model init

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
    betas, alphas, abar, kappa = schedule_scalars(exp.model)

    csv_path = out_dir / "reverse_error_stats.csv"
    ratio = write_csv(csv_path, T, betas, alphas, abar, kappa, stats)
    print(f"[csv] {csv_path}")

    make_plots(str(out_dir), T, betas, kappa, stats, ratio)
    print(f"[plots] written to {out_dir}")

    print_summary(stats, ratio)


if __name__ == "__main__":
    main()
