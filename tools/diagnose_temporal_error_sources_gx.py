"""Source attribution of temporal errors for the current gx-only NsDiff sampler."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.layer.marginal_consistent_sampling import p_sample_loop_pe_marginal_consistent
from src.layer.history_decoupled_bridge import (
    clean_from_noise_history_decoupled,
    posterior_history_decoupled,
    q_sample_history_decoupled,
)
from src.layer.nsdiff_utils import (
    EPS,
    calc_gammas,
    extract,
    p_sample_loop_pe,
    q_sample,
)
from tools.paired_rclr_eval import make_exp
from tools.train_rollout_crps_adapter import prepare_batch


FREQ_KEYS = ("total", "dc", "low", "mid", "high", "diff")


def band_energy(error):
    """Parseval MSE split: DC, periods 48+, periods 8..48, periods below 8."""
    horizon = error.shape[1]
    spectrum = torch.fft.rfft(error, dim=1)
    power = spectrum.abs().square() / float(horizon * horizon)
    weights = torch.full(
        (power.shape[1],), 2.0, device=power.device, dtype=power.dtype
    )
    weights[0] = 1.0
    if horizon % 2 == 0:
        weights[-1] = 1.0
    power = power * weights.view(1, -1, 1)
    per_freq = power.mean(dim=(0, 2))
    low_end = min(4, per_freq.shape[0] - 1)
    mid_end = min(24, per_freq.shape[0] - 1)
    result = {
        "total": float(error.square().mean()),
        "dc": float(per_freq[0]),
        "low": float(per_freq[1:low_end + 1].sum()),
        "mid": float(per_freq[low_end + 1:mid_end + 1].sum()),
        "high": float(per_freq[mid_end + 1:].sum()),
        "diff": float((error[:, 1:] - error[:, :-1]).square().mean()),
    }
    return result


def add_metrics(accumulator, key, values):
    for name, value in values.items():
        accumulator[key][name] += float(value)


def average_metrics(accumulator, count):
    return {
        key: {name: value / max(count, 1) for name, value in values.items()}
        for key, values in accumulator.items()
    }


def forward_state(exp, truth, prior, gx, t, innovation):
    t_vec = torch.full(
        (truth.shape[0],), int(t), device=truth.device, dtype=torch.long
    )
    if str(getattr(exp.model, "forward_process", "nsdiff")) == "history_decoupled":
        state, _variance = q_sample_history_decoupled(
            truth, prior, gx, t_vec, exp.model, noise=innovation
        )
        return state
    noise_scale = torch.sqrt(extract(exp.model.betas_bar, t_vec, truth) * gx)
    return q_sample(
        truth, prior, exp.model.alphas_bar_sqrt,
        exp.model.one_minus_alphas_bar_sqrt, t_vec,
        noise=innovation * noise_scale,
    )


@torch.no_grad()
def x0_estimate(exp, batch_x, batch_x_mark, state, prior, gx, t):
    t_vec = torch.full(
        (state.shape[0],), int(t), device=state.device, dtype=torch.long
    )
    eps_pred, sigma = exp.model(
        batch_x, batch_x_mark, state, prior, gx, t_vec
    )
    if str(getattr(exp.model, "forward_process", "nsdiff")) == "history_decoupled":
        x0 = clean_from_noise_history_decoupled(
            state, prior, gx, t_vec, eps_pred, exp.model
        )
        return x0, eps_pred, sigma
    sqrt_one_minus = extract(
        exp.model.one_minus_alphas_bar_sqrt, t_vec, state
    )
    sqrt_alpha = torch.sqrt((1.0 - sqrt_one_minus.square()).clamp_min(EPS))
    noise_scale = torch.sqrt(
        (extract(exp.model.betas_bar, t_vec, state) * gx).clamp_min(EPS)
    )
    x0 = (
        state - (1.0 - sqrt_alpha) * prior - eps_pred * noise_scale
    ) / sqrt_alpha.clamp_min(EPS)
    return x0, eps_pred, sigma


@torch.no_grad()
def reverse_mean(exp, batch_x, batch_x_mark, state, prior, gx, t):
    x0, _eps, _sigma = x0_estimate(
        exp, batch_x, batch_x_mark, state, prior, gx, t
    )
    if int(t) == 0:
        return x0
    t_vec = torch.full(
        (state.shape[0],), int(t), device=state.device, dtype=torch.long
    )
    if str(getattr(exp.model, "forward_process", "nsdiff")) == "history_decoupled":
        mean, _variance = posterior_history_decoupled(
            x0, state, prior, gx, t_vec, exp.model
        )
        return mean
    gamma_0, gamma_1, gamma_2 = calc_gammas(
        exp.model.alphas,
        exp.model.alphas_cumprod,
        exp.model.alphas_cumprod_sum,
        exp.model.alphas_cumprod_prev,
        exp.model.alphas_cumprod_sum_prev,
        exp.model.betas_tilde_m_1,
        exp.model.betas_bar_m_1,
        gx,
        gx,
        t_vec,
    )
    return gamma_0 * x0 + gamma_1 * state + gamma_2 * prior


def sampler_args(exp, batch_x, batch_x_mark, prior, gx):
    return (
        exp.model, batch_x, batch_x_mark, prior, gx, prior,
        exp.model.num_timesteps,
        exp.model.alphas, exp.model.one_minus_alphas_bar_sqrt,
        exp.model.alphas_cumprod, exp.model.alphas_cumprod_sum,
        exp.model.alphas_cumprod_prev, exp.model.alphas_cumprod_sum_prev,
        exp.model.betas_tilde, exp.model.betas_bar,
        exp.model.betas_tilde_m_1, exp.model.betas_bar_m_1,
    )


@torch.no_grad()
def deterministic_final(exp, batch_x, batch_x_mark, start, prior, gx):
    state = start
    for t in reversed(range(exp.model.num_timesteps)):
        state = reverse_mean(
            exp, batch_x, batch_x_mark, state, prior, gx, t
        )
    return state


@torch.no_grad()
def run_diagnostic(exp, loader, num_batches, seed, mc_strength):
    acc = defaultdict(lambda: defaultdict(float))
    step_acc = {
        name: [defaultdict(float) for _ in range(exp.model.num_timesteps)]
        for name in ("teacher", "free", "mc", "bridge")
    }
    z_acc = {
        name: [defaultdict(float) for _ in range(exp.model.num_timesteps)]
        for name in ("free", "mc", "bridge")
    }
    count = 0
    for batch_index, batch in enumerate(loader):
        if batch_index >= int(num_batches):
            break
        batch_x, batch_x_mark, truth, _history, prior, gx = prepare_batch(exp, batch)
        args = sampler_args(exp, batch_x, batch_x_mark, prior, gx)

        torch.manual_seed(int(seed) + batch_index)
        torch.cuda.manual_seed_all(int(seed) + batch_index)
        baseline_seq = p_sample_loop_pe(
            *args,
            terminal_adapter=exp.terminal_adapter,
            terminal_start_scale=exp._terminal_start_scale_value,
            prior_terminal_bridge=exp.prior_terminal_bridge,
        )
        torch.manual_seed(int(seed) + batch_index)
        torch.cuda.manual_seed_all(int(seed) + batch_index)
        mc_seq = p_sample_loop_pe_marginal_consistent(
            *args,
            strength=float(mc_strength), norm_mode="channel", start_ratio=1.0,
            group_size=1,
            terminal_adapter=exp.terminal_adapter,
            terminal_start_scale=exp._terminal_start_scale_value,
            prior_terminal_bridge=exp.prior_terminal_bridge,
        )

        innovation = torch.randn_like(truth)
        terminal_t = exp.model.num_timesteps - 1
        bridge_state = forward_state(
            exp, truth, prior, gx, terminal_t, innovation
        )
        bridge_inputs = {}
        for t in reversed(range(exp.model.num_timesteps)):
            bridge_inputs[t] = bridge_state
            bridge_state = reverse_mean(
                exp, batch_x, batch_x_mark, bridge_state, prior, gx, t
            )

        raw_prior_start = prior + torch.sqrt(gx.clamp_min(EPS)) * innovation
        if exp.prior_terminal_bridge is not None:
            learned_start = exp.prior_terminal_bridge(
                raw_prior_start, prior, gx
            )
        else:
            learned_start = raw_prior_start
        mean_final = deterministic_final(
            exp, batch_x, batch_x_mark, prior, prior, gx
        )
        raw_prior_final = deterministic_final(
            exp, batch_x, batch_x_mark, raw_prior_start, prior, gx
        )
        learned_start_final = deterministic_final(
            exp, batch_x, batch_x_mark, learned_start, prior, gx
        )

        mean_start_x0, _eps, _sigma = x0_estimate(
            exp, batch_x, batch_x_mark, prior, prior, gx, terminal_t
        )
        raw_start_x0, _eps, _sigma = x0_estimate(
            exp, batch_x, batch_x_mark, raw_prior_start, prior, gx, terminal_t
        )
        learned_start_x0, _eps, _sigma = x0_estimate(
            exp, batch_x, batch_x_mark, learned_start, prior, gx, terminal_t
        )

        add_metrics(acc, "prior_mean", band_energy(prior - truth))
        standardized_prior_residual = (
            truth - prior
        ) / torch.sqrt(gx.clamp_min(EPS))
        add_metrics(
            acc, "prior_standardized_residual",
            band_energy(standardized_prior_residual),
        )
        lag_product = (
            standardized_prior_residual[:, 1:]
            * standardized_prior_residual[:, :-1]
        ).mean()
        lag_energy = standardized_prior_residual[:, :-1].square().mean()
        add_metrics(acc, "prior_scale_calibration", {
            "gx_mean": float(gx.mean()),
            "residual_mse": float((truth - prior).square().mean()),
            "residual_over_gx": float(standardized_prior_residual.square().mean()),
            "standardized_mean_abs": float(
                standardized_prior_residual.mean(dim=1).abs().mean()
            ),
            "standardized_std_error": float(
                (
                    standardized_prior_residual.std(dim=1, unbiased=False) - 1.0
                ).abs().mean()
            ),
            "standardized_lag1": float(lag_product / lag_energy.clamp_min(EPS)),
        })
        add_metrics(acc, "baseline_final", band_energy(baseline_seq[-1] - truth))
        add_metrics(acc, "mc_final", band_energy(mc_seq[-1] - truth))
        add_metrics(acc, "bridge_final", band_energy(bridge_state - truth))
        add_metrics(acc, "prior_mean_start_x0", band_energy(mean_start_x0 - truth))
        add_metrics(acc, "raw_prior_start_x0", band_energy(raw_start_x0 - truth))
        add_metrics(acc, "learned_start_x0", band_energy(learned_start_x0 - truth))
        add_metrics(acc, "prior_mean_deterministic_final", band_energy(mean_final - truth))
        add_metrics(acc, "raw_prior_deterministic_final", band_energy(raw_prior_final - truth))
        add_metrics(acc, "learned_start_deterministic_final", band_energy(learned_start_final - truth))

        T = exp.model.num_timesteps
        for t in range(T):
            teacher_state = forward_state(exp, truth, prior, gx, t, innovation)
            teacher_x0, _eps, _sigma = x0_estimate(
                exp, batch_x, batch_x_mark, teacher_state, prior, gx, t
            )
            free_state = baseline_seq[T - 1 - t]
            mc_state = mc_seq[T - 1 - t]
            free_x0, _eps, _sigma = x0_estimate(
                exp, batch_x, batch_x_mark, free_state, prior, gx, t
            )
            mc_x0, _eps, _sigma = x0_estimate(
                exp, batch_x, batch_x_mark, mc_state, prior, gx, t
            )
            bridge_x0, _eps, _sigma = x0_estimate(
                exp, batch_x, batch_x_mark, bridge_inputs[t], prior, gx, t
            )
            for name, estimate in (
                ("teacher", teacher_x0), ("free", free_x0),
                ("mc", mc_x0), ("bridge", bridge_x0),
            ):
                values = band_energy(estimate - truth)
                for metric, value in values.items():
                    step_acc[name][t][metric] += value

            t_vec = torch.full(
                (truth.shape[0],), t, device=truth.device, dtype=torch.long
            )
            sqrt_one_minus = extract(
                exp.model.one_minus_alphas_bar_sqrt, t_vec, truth
            )
            sqrt_alpha = torch.sqrt(
                (1.0 - sqrt_one_minus.square()).clamp_min(EPS)
            )
            scale = torch.sqrt(
                (extract(exp.model.betas_bar, t_vec, truth) * gx).clamp_min(EPS)
            )
            for name, state in (
                ("free", free_state), ("mc", mc_state),
                ("bridge", bridge_inputs[t]),
            ):
                z = (
                    state - sqrt_alpha * truth - (1.0 - sqrt_alpha) * prior
                ) / scale
                z_acc[name][t]["mean_abs"] += float(z.mean(dim=1).abs().mean())
                z_acc[name][t]["std_error"] += float(
                    (z.std(dim=1, unbiased=False) - 1.0).abs().mean()
                )
                z_acc[name][t]["energy"] += float(z.square().mean())
        count += 1
        print(f"[temporal-source] batch {count}/{num_batches}", flush=True)

    summary = average_metrics(acc, count)
    steps = []
    for t in range(exp.model.num_timesteps):
        row = {"t": t}
        for name in step_acc:
            for metric, value in step_acc[name][t].items():
                row[f"{name}_{metric}"] = value / max(count, 1)
        for name in z_acc:
            for metric, value in z_acc[name][t].items():
                row[f"{name}_z_{metric}"] = value / max(count, 1)
        free_total = row.get("free_total", 0.0)
        teacher_total = row.get("teacher_total", 0.0)
        row["exposure_excess"] = free_total - teacher_total
        row["teacher_fraction_of_free"] = teacher_total / max(free_total, EPS)
        steps.append(row)
    return {"batches": count, "summary": summary, "steps": steps}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--out_dir", default="diagnostics/temporal_error_sources_gx")
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260713)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_batches", type=int, default=10)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--mc_strength", type=float, default=0.5)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.minisample = 1
    args.fast_val = False
    args.fast_test = False
    exp = make_exp(args)
    for module in (exp.model, exp.cond_pred_model, exp.cond_pred_model_g):
        module.eval()
    if exp.prior_terminal_bridge is not None:
        exp.prior_terminal_bridge.eval()

    loader = exp.val_loader if args.split == "val" else exp.test_loader
    result = run_diagnostic(
        exp, loader, args.num_batches, args.eval_seed, args.mc_strength
    )
    result["protocol"] = {
        "checkpoint": args.ckpt_dir,
        "split": f"full_{args.split}",
        "batch_size": args.batch_size,
        "num_batches": result["batches"],
        "mc_strength": args.mc_strength,
        "frequency_bands": {
            "dc": "mean bias",
            "low": "FFT bins 1..4 (period >= 48)",
            "mid": "FFT bins 5..24 (period 8..48)",
            "high": "FFT bins 25+ (period < 8)",
        },
    }
    json_path = out_dir / "temporal_error_sources_gx.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    csv_path = out_dir / "temporal_error_sources_by_t.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["steps"][0].keys()))
        writer.writeheader()
        writer.writerows(result["steps"])
    print(json.dumps(result["summary"], indent=2), flush=True)
    print(f"[temporal-source] wrote {json_path} and {csv_path}", flush=True)


if __name__ == "__main__":
    main()
