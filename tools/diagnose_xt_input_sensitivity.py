"""Measure how fixed-t denoiser outputs react to realistic x_t input shifts.

This diagnostic separates two questions:
1. How different are the denoiser outputs on a forward-training state and an
   actual reverse-rollout state at the same diffusion step?
2. Around the actual rollout state, how much does a controlled x_t change move
   epsilon_theta and the reconstructed x_0?

Ground-truth future values are used only to construct diagnostic references and
to score the reconstructed x_0.  No result from this script is a deployable
test-time correction.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.layer.nsdiff_utils import EPS, extract, p_sample_loop_pe
from tools.diagnose_temporal_error_sources_gx import (
    forward_state,
    sampler_args,
    x0_estimate,
)
from tools.paired_rclr_eval import make_exp
from tools.train_rollout_crps_adapter import prepare_batch


def rms(value):
    return value.square().mean().sqrt()


def cosine(left, right):
    return F.cosine_similarity(left.flatten(1), right.flatten(1), dim=1).mean()


def evaluate(exp, batch_x, batch_x_mark, state, prior, gx, t):
    return x0_estimate(exp, batch_x, batch_x_mark, state, prior, gx, t)


def comparison_metrics(
    exp,
    base_state,
    new_state,
    base_result,
    new_result,
    truth,
    gx,
    t,
):
    base_x0, base_eps, base_sigma = base_result
    new_x0, new_eps, new_sigma = new_result
    state_delta = new_state - base_state
    eps_delta = new_eps - base_eps
    sigma_delta = new_sigma - base_sigma

    t_vec = torch.full(
        (base_state.shape[0],), int(t), device=base_state.device, dtype=torch.long
    )
    sqrt_one_minus = extract(
        exp.model.one_minus_alphas_bar_sqrt, t_vec, base_state
    )
    sqrt_alpha = torch.sqrt((1.0 - sqrt_one_minus.square()).clamp_min(EPS))
    nominal_noise = torch.sqrt(
        (extract(exp.model.betas_bar, t_vec, base_state) * gx).clamp_min(EPS)
    )

    # x0(new)-x0(base) consists of a direct state term plus the amount that
    # epsilon_theta changes in response.  A robust denoiser should make the
    # second term oppose the first for harmful input shifts.
    direct_term = state_delta / sqrt_alpha.clamp_min(EPS)
    denoiser_term = -eps_delta * nominal_noise / sqrt_alpha.clamp_min(EPS)
    direct_rms = rms(direct_term)
    denoiser_rms = rms(denoiser_term)
    x0_delta_rms = rms(new_x0 - base_x0)

    return {
        "state_delta_rms": float(rms(state_delta)),
        "state_delta_to_nominal_noise": float(
            rms(state_delta) / rms(nominal_noise).clamp_min(EPS)
        ),
        "eps_base_rms": float(rms(base_eps)),
        "eps_delta_rms": float(rms(eps_delta)),
        "eps_relative_rms": float(rms(eps_delta) / rms(base_eps).clamp_min(EPS)),
        "eps_cosine": float(cosine(new_eps, base_eps)),
        "eps_response_gain": float(rms(eps_delta) / rms(state_delta).clamp_min(EPS)),
        "sigma_delta_rms": float(rms(sigma_delta)),
        "sigma_relative_rms": float(
            rms(sigma_delta) / rms(base_sigma).clamp_min(EPS)
        ),
        "x0_delta_rms": float(x0_delta_rms),
        "x0_base_truth_rmse": float(rms(base_x0 - truth)),
        "x0_new_truth_rmse": float(rms(new_x0 - truth)),
        "x0_truth_rmse_relative_change": float(
            rms(new_x0 - truth) / rms(base_x0 - truth).clamp_min(EPS) - 1.0
        ),
        "x0_direct_state_effect_rms": float(direct_rms),
        "x0_denoiser_response_rms": float(denoiser_rms),
        "denoiser_response_to_direct": float(
            denoiser_rms / direct_rms.clamp_min(EPS)
        ),
        "remaining_x0_change_to_direct": float(
            x0_delta_rms / direct_rms.clamp_min(EPS)
        ),
        "denoiser_vs_direct_cosine": float(cosine(denoiser_term, direct_term)),
    }


def add_row(totals, counts, key, metadata, metrics, weight):
    row = totals[key]
    for name, value in metrics.items():
        row[name] += float(value) * weight
    counts[key] += weight
    row["t"] += float(metadata["t"]) * weight
    row["strength"] += float(metadata.get("strength", 1.0)) * weight


@torch.no_grad()
def diagnose(exp, loader, num_batches, seed, steps, strengths):
    totals = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(int)

    for batch_index, batch in enumerate(loader):
        if batch_index >= int(num_batches):
            break
        batch_x, batch_x_mark, truth, _history, prior, gx = prepare_batch(exp, batch)
        batch_size = truth.shape[0]

        torch.manual_seed(int(seed) + batch_index)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed) + batch_index)
        sequence = p_sample_loop_pe(
            *sampler_args(exp, batch_x, batch_x_mark, prior, gx),
            terminal_adapter=exp.terminal_adapter,
            terminal_start_scale=exp._terminal_start_scale_value,
            prior_terminal_bridge=exp.prior_terminal_bridge,
        )

        for t in steps:
            test_state = sequence[exp.model.num_timesteps - 1 - int(t)]
            t_vec = torch.full(
                (batch_size,), int(t), device=truth.device, dtype=torch.long
            )
            sqrt_one_minus = extract(
                exp.model.one_minus_alphas_bar_sqrt, t_vec, truth
            )
            sqrt_alpha = torch.sqrt((1.0 - sqrt_one_minus.square()).clamp_min(EPS))
            signal = sqrt_alpha * truth + (1.0 - sqrt_alpha) * prior
            nominal_noise = torch.sqrt(
                (extract(exp.model.betas_bar, t_vec, truth) * gx).clamp_min(EPS)
            )

            generator = torch.Generator(device=truth.device)
            generator.manual_seed(int(seed) + 100003 * batch_index + 101 * int(t))
            innovation = torch.randn(
                truth.shape, generator=generator, device=truth.device, dtype=truth.dtype
            )
            train_state = forward_state(exp, truth, prior, gx, t, innovation)

            test_result = evaluate(
                exp, batch_x, batch_x_mark, test_state, prior, gx, t
            )
            train_result = evaluate(
                exp, batch_x, batch_x_mark, train_state, prior, gx, t
            )
            metrics = comparison_metrics(
                exp, train_state, test_state, train_result, test_result,
                truth, gx, t,
            )
            add_row(
                totals, counts, f"train_to_test_t{t}",
                {"t": t, "strength": 1.0}, metrics, batch_size,
            )

            # Same residual direction as the rollout state, but rescaled to the
            # forward process's nominal noise RMS.  This removes the arbitrary
            # difference between two independent random noise realizations.
            residual = test_state - signal
            residual_power = residual.square().mean(dim=(1, 2), keepdim=True)
            target_power = nominal_noise.square().mean(dim=(1, 2), keepdim=True)
            scale = torch.sqrt(target_power / residual_power.clamp_min(EPS))
            power_matched_state = signal + scale * residual
            power_matched_result = evaluate(
                exp, batch_x, batch_x_mark, power_matched_state, prior, gx, t
            )
            metrics = comparison_metrics(
                exp, power_matched_state, test_state,
                power_matched_result, test_result, truth, gx, t,
            )
            add_row(
                totals, counts, f"power_matched_to_test_t{t}",
                {"t": t, "strength": 1.0}, metrics, batch_size,
            )

            for strength in strengths:
                random_direction = torch.randn(
                    truth.shape, generator=generator,
                    device=truth.device, dtype=truth.dtype,
                )
                random_state = test_state + float(strength) * nominal_noise * random_direction
                random_result = evaluate(
                    exp, batch_x, batch_x_mark, random_state, prior, gx, t
                )
                metrics = comparison_metrics(
                    exp, test_state, random_state, test_result, random_result,
                    truth, gx, t,
                )
                add_row(
                    totals, counts, f"local_random_t{t}_s{strength:g}",
                    {"t": t, "strength": strength}, metrics, batch_size,
                )

                toward_signal_state = test_state + float(strength) * (signal - test_state)
                toward_signal_result = evaluate(
                    exp, batch_x, batch_x_mark, toward_signal_state, prior, gx, t
                )
                metrics = comparison_metrics(
                    exp, test_state, toward_signal_state,
                    test_result, toward_signal_result, truth, gx, t,
                )
                add_row(
                    totals, counts, f"toward_signal_t{t}_s{strength:g}",
                    {"t": t, "strength": strength}, metrics, batch_size,
                )

        print(f"[xt-input-sensitivity] batch {batch_index + 1}/{num_batches}", flush=True)

    rows = []
    for key in sorted(totals):
        count = counts[key]
        values = {name: value / max(count, 1) for name, value in totals[key].items()}
        if key.startswith("train_to_test"):
            mode = "train_to_test"
        elif key.startswith("power_matched_to_test"):
            mode = "power_matched_to_test"
        elif key.startswith("local_random"):
            mode = "local_random"
        else:
            mode = "toward_true_signal"
        values.update({"mode": mode, "count": count})
        rows.append(values)

    summary = {}
    for mode in (
        "train_to_test", "power_matched_to_test", "local_random", "toward_true_signal"
    ):
        selected = [row for row in rows if row["mode"] == mode]
        for metric in (
            "state_delta_to_nominal_noise",
            "eps_relative_rms",
            "eps_cosine",
            "eps_response_gain",
            "denoiser_response_to_direct",
            "remaining_x0_change_to_direct",
            "denoiser_vs_direct_cosine",
            "x0_truth_rmse_relative_change",
        ):
            summary[f"{mode}_{metric}"] = sum(row[metric] for row in selected) / len(selected)

    return {
        "protocol": {
            "steps": steps,
            "strengths": strengths,
            "num_batches": int(num_batches),
            "fixed_t": True,
            "train_to_test": "ordinary q(x_t|x0,c) draw versus actual reverse-rollout x_t",
            "power_matched_to_test": "actual rollout residual direction rescaled to forward nominal noise power versus raw rollout",
            "local_random": "rollout x_t plus strength*sqrt(beta_bar_t*g_x)*N(0,I)",
            "toward_true_signal": "rollout x_t moved by strength toward the true forward signal; diagnostic only",
            "interpretation": "negative denoiser_vs_direct_cosine means the denoiser response opposes the direct state error",
        },
        "summary": summary,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--out_dir", default="diagnostics/xt_input_sensitivity")
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--minisample", type=int, default=10)
    parser.add_argument("--num_batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--steps", default="2,5,10,15,18")
    parser.add_argument("--strengths", default="0.01,0.05,0.1,0.25")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--full_test", action="store_true")
    args = parser.parse_args()
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.mc_strength = 0.0
    args.fast_val = True
    args.fast_test = not args.full_test
    steps = [int(value) for value in args.steps.split(",")]
    strengths = [float(value) for value in args.strengths.split(",")]

    exp = make_exp(args)
    for module in (exp.model, exp.cond_pred_model, exp.cond_pred_model_g):
        module.eval()
    result = diagnose(
        exp, getattr(exp, f"{args.split}_loader"), args.num_batches,
        args.seed, steps, strengths,
    )
    result["protocol"].update({
        "split": args.split,
        "checkpoint": args.ckpt_dir,
        "seed": args.seed,
    })
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"xt_input_sensitivity_{args.split}.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result["summary"], indent=2), flush=True)
    print(f"[xt-input-sensitivity] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
