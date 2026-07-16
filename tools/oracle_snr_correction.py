"""Oracle test for train--inference effective-SNR mismatch in NsDiff.

This is a diagnostic upper bound, not a deployable sampler: it uses the true
future Y0 to split every inference state into the forward-process signal and
the remaining rollout residual.  The residual is rescaled so that its global
power equals the forward-training noise power at the same nominal timestep.

The final X0 is never corrected directly.  Oracle correction is applied only
to intermediate states that will be consumed by a subsequent denoiser call.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.layer.nsdiff_utils import (  # noqa: E402
    EPS,
    adapt_terminal_start,
    p_sample_pe,
    p_sample_t_1to0_pe,
)
from tools.paired_marginal_consistency_eval import make_exp  # noqa: E402
from tools.record_xt_trajectories import (  # noqa: E402
    compute_prior,
    first_test_batch,
    seed_all,
)


DEFAULT_CKPT = (
    ROOT
    / "results"
    / "runs"
    / "NsDiff_ETTh1_linear_PRIOR_DISTRIBUTIONAL_BRIDGE"
    / "ETTh1"
    / "w168h1s192"
    / "3cac3ddc1b7509486312a92386e58382"
)


def _signal_and_target_noise(exp, truth, fx, gx, level):
    """Forward-training signal and expected noise variance at schedule index level."""
    sqrt_ab = exp.model.alphas_bar_sqrt[int(level)].to(truth.device)
    signal = sqrt_ab * truth + (1.0 - sqrt_ab) * fx
    target_noise_var = exp.model.betas_bar[int(level)].to(gx.device) * gx
    return signal, target_noise_var.clamp_min(EPS)


def _power_record(exp, state, truth, fx, gx, level):
    signal, target_noise_var = _signal_and_target_noise(
        exp, truth, fx, gx, level
    )
    residual = state - signal
    return {
        "count": int(state.numel()),
        "signal_ss": float(signal.double().square().sum().cpu()),
        "residual_ss": float(residual.double().square().sum().cpu()),
        "target_noise_sum": float(
            target_noise_var.double().expand_as(state).sum().cpu()
        ),
    }


def _merge_power_records(accumulator, record):
    for key, value in record.items():
        accumulator[key] = accumulator.get(key, 0) + value


def _oracle_rescale(exp, state, truth, fx, gx, level, gamma_min, gamma_max):
    """Match global rollout-residual power to forward-training noise power."""
    signal, target_noise_var = _signal_and_target_noise(
        exp, truth, fx, gx, level
    )
    residual = state - signal
    residual_power = residual.double().square().mean().clamp_min(EPS)
    target_power = (
        target_noise_var.double().expand_as(state).mean().clamp_min(EPS)
    )
    gamma = torch.sqrt(target_power / residual_power)
    unclipped = float(gamma.cpu())
    gamma = gamma.clamp(float(gamma_min), float(gamma_max)).to(state.dtype)
    corrected = signal + gamma * residual
    return corrected, unclipped, float(gamma.cpu())


def _oracle_moment_correction(
    exp,
    state,
    truth,
    fx,
    gx,
    level,
    batch_size,
    draws,
    mode,
    gamma_min,
    gamma_max,
):
    """Factor oracle intervention into location and centered-noise effects.

    ``oracle_location`` removes only the ensemble-mean residual and therefore
    preserves every pairwise sample difference. ``oracle_dispersion`` rescales
    only ensemble-centered residuals and therefore preserves the raw ensemble
    mean exactly. ``oracle_moment`` does both.
    """
    signal, target_noise_var = _signal_and_target_noise(
        exp, truth, fx, gx, level
    )
    shape = state.shape[1:]
    state_g = state.reshape(batch_size, draws, *shape)
    signal_g = signal.reshape(batch_size, draws, *shape)
    residual_g = state_g - signal_g
    residual_center = residual_g.mean(dim=1, keepdim=True)
    centered = residual_g - residual_center

    # Population variance after subtracting an M-sample mean has expectation
    # (M-1)/M times the underlying forward-noise variance.
    finite_ensemble = float(max(draws - 1, 0)) / float(max(draws, 1))
    target_power = (
        finite_ensemble
        * target_noise_var.double().reshape(batch_size, draws, *shape).mean()
    ).clamp_min(EPS)
    current_power = centered.double().square().mean().clamp_min(EPS)
    gamma = torch.sqrt(target_power / current_power)
    unclipped = float(gamma.cpu())
    gamma = gamma.clamp(float(gamma_min), float(gamma_max)).to(state.dtype)

    if mode == "oracle_location":
        corrected_g = signal_g + centered
        used_gamma = 1.0
    elif mode == "oracle_dispersion":
        corrected_g = signal_g + residual_center + gamma * centered
        used_gamma = float(gamma.cpu())
    elif mode == "oracle_moment":
        corrected_g = signal_g + gamma * centered
        used_gamma = float(gamma.cpu())
    else:
        raise ValueError(f"unknown moment-oracle mode: {mode}")
    return corrected_g.reshape_as(state), unclipped, used_gamma


def _sampler_call_args(exp, x, x_mark, y, fx, gx, t):
    model = exp.model
    return (
        model,
        x,
        x_mark,
        y,
        fx,
        gx,
        fx,
        t,
        model.alphas,
        model.one_minus_alphas_bar_sqrt,
        model.alphas_cumprod,
        model.alphas_cumprod_sum,
        model.alphas_cumprod_prev,
        model.alphas_cumprod_sum_prev,
        model.betas_tilde,
        model.betas_bar,
        model.betas_tilde_m_1,
        model.betas_bar_m_1,
    )


@torch.no_grad()
def sample_group(
    exp,
    batch,
    fx,
    gx,
    truth,
    draws,
    seed,
    mode,
    gamma_min,
    gamma_max,
):
    """Sample one paired ensemble group and collect pre-correction SNR records."""
    x = batch["batch_x"].repeat_interleave(draws, dim=0)
    x_mark = batch["x_mark"].repeat_interleave(draws, dim=0)
    fx_rep = fx.repeat_interleave(draws, dim=0)
    gx_rep = gx.repeat_interleave(draws, dim=0)
    truth_rep = truth.repeat_interleave(draws, dim=0)
    n_steps = int(exp.model.num_timesteps)

    seed_all(seed)
    cur = adapt_terminal_start(
        fx_rep,
        gx_rep,
        prior_terminal_bridge=exp.prior_terminal_bridge,
    ).to(exp.device)

    records = {level: {} for level in range(n_steps)}
    gammas = {}
    _merge_power_records(
        records[n_steps - 1],
        _power_record(exp, cur, truth_rep, fx_rep, gx_rep, n_steps - 1),
    )

    if mode == "oracle_all":
        cur, raw_gamma, used_gamma = _oracle_rescale(
            exp,
            cur,
            truth_rep,
            fx_rep,
            gx_rep,
            n_steps - 1,
            gamma_min,
            gamma_max,
        )
        gammas[n_steps - 1] = (raw_gamma, used_gamma)

    for t in reversed(range(1, n_steps)):
        cur = p_sample_pe(
            *_sampler_call_args(exp, x, x_mark, cur, fx_rep, gx_rep, t),
            n_steps=n_steps,
        )
        level = t - 1
        _merge_power_records(
            records[level],
            _power_record(exp, cur, truth_rep, fx_rep, gx_rep, level),
        )
        if mode in ("oracle_path", "oracle_all"):
            cur, raw_gamma, used_gamma = _oracle_rescale(
                exp,
                cur,
                truth_rep,
                fx_rep,
                gx_rep,
                level,
                gamma_min,
                gamma_max,
            )
            gammas[level] = (raw_gamma, used_gamma)
        elif mode in ("oracle_location", "oracle_dispersion", "oracle_moment"):
            cur, raw_gamma, used_gamma = _oracle_moment_correction(
                exp,
                cur,
                truth_rep,
                fx_rep,
                gx_rep,
                level,
                truth.shape[0],
                draws,
                mode,
                gamma_min,
                gamma_max,
            )
            gammas[level] = (raw_gamma, used_gamma)

    model = exp.model
    final = p_sample_t_1to0_pe(
        model,
        x,
        x_mark,
        cur,
        fx_rep,
        gx_rep,
        fx_rep,
        model.one_minus_alphas_bar_sqrt,
        model.alphas,
        model.alphas_cumprod,
        model.alphas_cumprod_sum,
        model.alphas_cumprod_prev,
        model.alphas_cumprod_sum_prev,
        model.betas_tilde,
        model.betas_bar,
        model.betas_tilde_m_1,
        model.betas_bar_m_1,
        n_steps=n_steps,
    )
    bsz = truth.shape[0]
    return final.reshape(bsz, draws, *truth.shape[1:]).cpu(), records, gammas


def decomposition(samples, truth):
    samples = samples.double()
    truth = truth.cpu().double().unsqueeze(1)
    draws = samples.shape[1]
    accuracy = (samples - truth).abs().mean()
    ordered, _ = samples.sort(dim=1)
    coefficients = (
        2.0 * torch.arange(1, draws + 1, dtype=torch.double)
        - draws
        - 1.0
    ).view(1, draws, 1, 1)
    spread = 2.0 * (ordered * coefficients).sum(dim=1).mean() / (draws * draws)
    lower = torch.quantile(samples, 0.05, dim=1)
    upper = torch.quantile(samples, 0.95, dim=1)
    coverage = ((truth[:, 0] >= lower) & (truth[:, 0] <= upper)).double().mean()
    return {
        "A_accuracy": float(accuracy),
        "D_pairwise_spread": float(spread),
        "half_D": float(0.5 * spread),
        "CRPS": float(accuracy - 0.5 * spread),
        "ensemble_mean_MAE": float(
            (samples.mean(dim=1) - truth[:, 0]).abs().mean()
        ),
        "mean_sample_std": float(samples.std(dim=1, unbiased=False).mean()),
        "coverage90": float(coverage),
    }


def finalized_snr_rows(records_by_method, n_steps):
    rows = []
    for level in reversed(range(n_steps)):
        row = {"t": level}
        for method, records in records_by_method.items():
            record = records[level]
            count = max(int(record.get("count", 0)), 1)
            signal_power = float(record.get("signal_ss", 0.0)) / count
            residual_power = float(record.get("residual_ss", 0.0)) / count
            target_power = float(record.get("target_noise_sum", 0.0)) / count
            snr_test = signal_power / max(residual_power, 1e-30)
            snr_train = signal_power / max(target_power, 1e-30)
            row[f"{method}_signal_power"] = signal_power
            row[f"{method}_rollout_residual_power"] = residual_power
            row[f"{method}_training_noise_power"] = target_power
            row[f"{method}_snr_test"] = snr_test
            row[f"{method}_snr_train"] = snr_train
            row[f"{method}_delta_log_snr"] = math.log(max(snr_test, 1e-30)) - math.log(
                max(snr_train, 1e-30)
            )
            row[f"{method}_gamma_needed"] = math.sqrt(
                max(target_power, 1e-30) / max(residual_power, 1e-30)
            )
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", default=str(DEFAULT_CKPT))
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="ORACLE_SNR_CORRECTION")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260713)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--sample_group", type=int, default=10)
    parser.add_argument("--minisample", type=int, default=10)
    parser.add_argument(
        "--out_dir", default=str(ROOT / "diagnostics" / "oracle_snr_correction_seed1")
    )
    parser.add_argument("--gamma_min", type=float, default=0.0)
    parser.add_argument("--gamma_max", type=float, default=1.0e6)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_args = SimpleNamespace(**vars(args))
    exp = make_exp(exp_args)
    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()
    exp.prior_terminal_bridge.eval()

    batch = first_test_batch(exp)
    truth = batch["batch_y"][:, -exp.pred_len :, :]
    fx, gx = compute_prior(exp, batch)
    methods = (
        "baseline",
        "oracle_path",
        "oracle_location",
        "oracle_dispersion",
        "oracle_moment",
    )
    samples_by_method = {method: [] for method in methods}
    records_by_method = {
        method: {level: {} for level in range(exp.model.num_timesteps)}
        for method in methods
    }
    gammas_by_method = {method: {level: [] for level in range(exp.model.num_timesteps)} for method in methods}

    produced = 0
    group_index = 0
    while produced < args.draws:
        group = min(args.sample_group, args.draws - produced)
        for method in methods:
            samples, records, gammas = sample_group(
                exp,
                batch,
                fx,
                gx,
                truth,
                group,
                args.eval_seed + group_index,
                method,
                args.gamma_min,
                args.gamma_max,
            )
            samples_by_method[method].append(samples)
            for level, record in records.items():
                _merge_power_records(records_by_method[method][level], record)
            for level, pair in gammas.items():
                gammas_by_method[method][level].append(pair)
        produced += group
        group_index += 1
        print(f"sampled {produced}/{args.draws}", flush=True)

    metrics = {}
    for method in methods:
        joined = torch.cat(samples_by_method[method], dim=1)
        metrics[method] = decomposition(joined, truth)

    rows = finalized_snr_rows(records_by_method, exp.model.num_timesteps)
    csv_path = out_dir / "oracle_snr_by_t.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    baseline = metrics["baseline"]
    result = {
        "protocol": {
            "dataset": args.dataset_type,
            "checkpoint": str(Path(args.ckpt_dir).resolve()),
            "scope": "same first fast-test batch",
            "batch_size": int(truth.shape[0]),
            "draws": args.draws,
            "sample_group": args.sample_group,
            "paired_eval_seed": args.eval_seed,
            "identity": "CRPS = A - 0.5 * D",
            "oracle_definition": (
                "signal=sqrt(alpha_bar_t)*true_x0+(1-sqrt(alpha_bar_t))*prior_mean; "
                "residual=inference_state-signal; residual power is matched to beta_bar_t*gx"
            ),
            "final_x0_directly_corrected": False,
            "oracle_path_corrects_terminal_start": False,
            "causal_controls": {
                "oracle_path": "requested formula; confounds location and residual-power correction",
                "oracle_location": "aligns ensemble center to true forward signal; preserves pairwise D",
                "oracle_dispersion": "matches centered residual power; preserves raw ensemble center",
                "oracle_moment": "aligns both ensemble center and centered residual power",
            },
            "gamma_clip": [args.gamma_min, args.gamma_max],
        },
        "metrics": metrics,
        "delta_vs_baseline": {
            method: {
                key: metrics[method][key] - baseline[key] for key in baseline
            }
            for method in methods
            if method != "baseline"
        },
        "snr_by_t": rows,
        "mean_applied_gamma_by_t": {
            method: {
                str(level): {
                    "unclipped": float(sum(pair[0] for pair in pairs) / len(pairs)),
                    "used": float(sum(pair[1] for pair in pairs) / len(pairs)),
                }
                for level, pairs in levels.items()
                if pairs
            }
            for method, levels in gammas_by_method.items()
        },
    }
    json_path = out_dir / "oracle_snr_correction.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"metrics": metrics, "delta_vs_baseline": result["delta_vs_baseline"]}, indent=2), flush=True)
    print(f"wrote {json_path}", flush=True)
    print(f"wrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
