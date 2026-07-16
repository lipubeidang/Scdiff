"""Measure denoiser sensitivity to timestep and state changes separately."""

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

from src.layer.bandwise_continuous_clock import (
    ContinuousLogSNRSchedule,
    project_to_time,
    recover_clean,
    unwhiten_residual,
    whiten_residual,
)
from src.layer.nsdiff_utils import p_sample_loop_pe
from tools.diagnose_temporal_error_sources_gx import sampler_args
from tools.paired_rclr_eval import make_exp
from tools.train_rollout_crps_adapter import prepare_batch


EPS = 1e-8


def comparison(prediction, baseline):
    delta = prediction - baseline
    pred_flat = prediction.flatten(1)
    base_flat = baseline.flatten(1)
    return {
        "relative_rms": float(
            delta.square().mean().sqrt() / base_flat.square().mean().sqrt().clamp_min(EPS)
        ),
        "cosine": float(F.cosine_similarity(pred_flat, base_flat, dim=1).mean()),
        "delta_rms": float(delta.square().mean().sqrt()),
        "std_ratio": float(
            prediction.std(unbiased=False) / baseline.std(unbiased=False).clamp_min(EPS)
        ),
    }


def add(target, prefix, values, weight):
    for key, value in values.items():
        target[f"{prefix}_{key}"] += float(value) * weight


@torch.no_grad()
def diagnose(exp, loader, num_batches, seed, steps, deltas):
    schedule = ContinuousLogSNRSchedule(exp.model.alphas_cumprod)
    totals = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(int)

    for batch_index, batch in enumerate(loader):
        if batch_index >= int(num_batches):
            break
        batch_x, batch_x_mark, truth, _history, prior, gx = prepare_batch(exp, batch)
        torch.manual_seed(int(seed) + batch_index)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed) + batch_index)
        sequence = p_sample_loop_pe(
            *sampler_args(exp, batch_x, batch_x_mark, prior, gx),
            terminal_adapter=exp.terminal_adapter,
            terminal_start_scale=exp._terminal_start_scale_value,
            prior_terminal_bridge=exp.prior_terminal_bridge,
        )
        batch_size = truth.shape[0]
        for t in steps:
            state = sequence[schedule.num_steps - 1 - t]
            nominal_long = torch.full(
                (batch_size,), int(t), device=state.device, dtype=torch.long
            )
            nominal = nominal_long.to(state.dtype)
            eps_base, sigma_base = exp.model(
                batch_x, batch_x_mark, state, prior, gx, nominal_long
            )
            state_z = whiten_residual(state, prior, gx)
            z0_base = recover_clean(state_z, eps_base, nominal, schedule)
            y0_base = unwhiten_residual(z0_base, prior, gx)

            for requested_delta in deltas:
                shifted_t = (nominal + float(requested_delta)).clamp(
                    0.0, float(schedule.num_steps - 1)
                )
                actual_delta = float((shifted_t - nominal).mean())
                shifted_z = project_to_time(z0_base, eps_base, shifted_t, schedule)
                shifted_state = unwhiten_residual(shifted_z, prior, gx)

                variants = {}
                # Same state, different continuous time condition.
                eps_t, sigma_t = exp.model(
                    batch_x, batch_x_mark, state, prior, gx, shifted_t
                )
                z0_t = recover_clean(state_z, eps_t, nominal, schedule)
                variants["t_only"] = (eps_t, sigma_t, z0_t)

                # State is moved consistently along the baseline local path,
                # while the network still receives the old nominal time.
                eps_x, sigma_x = exp.model(
                    batch_x, batch_x_mark, shifted_state, prior, gx, nominal_long
                )
                z0_x = recover_clean(shifted_z, eps_x, nominal, schedule)
                variants["x_only"] = (eps_x, sigma_x, z0_x)

                # Both explanatory time and state move; reconstruction uses the
                # same continuous coefficients as the new state.
                eps_both, sigma_both = exp.model(
                    batch_x, batch_x_mark, shifted_state, prior, gx, shifted_t
                )
                z0_both = recover_clean(shifted_z, eps_both, shifted_t, schedule)
                variants["matched"] = (eps_both, sigma_both, z0_both)

                for mode, (eps_new, sigma_new, z0_new) in variants.items():
                    key = f"t{t}_d{requested_delta:+g}_{mode}"
                    row = totals[key]
                    row["t"] += float(t) * batch_size
                    row["requested_delta"] += float(requested_delta) * batch_size
                    row["actual_delta"] += actual_delta * batch_size
                    add(row, "eps", comparison(eps_new, eps_base), batch_size)
                    add(row, "sigma", comparison(sigma_new, sigma_base), batch_size)
                    y0_new = unwhiten_residual(z0_new, prior, gx)
                    row["x0_delta_rmse"] += float(
                        (y0_new - y0_base).square().mean().sqrt()
                    ) * batch_size
                    row["x0_truth_mse"] += float(
                        (y0_new - truth).square().mean()
                    ) * batch_size
                    row["x0_base_truth_mse"] += float(
                        (y0_base - truth).square().mean()
                    ) * batch_size
                    counts[key] += batch_size
        print(f"[denoiser-sensitivity] batch {batch_index + 1}/{num_batches}", flush=True)

    rows = []
    for key in sorted(totals):
        count = counts[key]
        values = {name: value / max(count, 1) for name, value in totals[key].items()}
        _, _, mode = key.rpartition("_")
        # rpartition only returns the final token; recover full mode names.
        mode = next(name for name in ("t_only", "x_only", "matched") if key.endswith(name))
        values.update({"mode": mode, "count": count})
        values["x0_truth_relative"] = (
            values["x0_truth_mse"] / max(values["x0_base_truth_mse"], EPS) - 1.0
        )
        rows.append(values)

    summary = {}
    for mode in ("t_only", "x_only", "matched"):
        selected = [row for row in rows if row["mode"] == mode]
        for metric in (
            "eps_relative_rms", "eps_cosine", "eps_delta_rms", "eps_std_ratio",
            "sigma_relative_rms", "sigma_delta_rms",
            "x0_delta_rmse", "x0_truth_relative",
        ):
            summary[f"{mode}_{metric}"] = sum(row[metric] for row in selected) / len(selected)
    return {
        "protocol": {
            "steps": steps,
            "deltas": deltas,
            "num_batches": int(num_batches),
            "state_shift": "same predicted x0/epsilon reprojected with continuous log-SNR",
        },
        "summary": summary,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--out_dir", default="diagnostics/denoiser_t_x_sensitivity")
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--minisample", type=int, default=10)
    parser.add_argument("--num_batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--steps", default="2,5,10,15,18")
    parser.add_argument("--deltas", default="-2,-1,-0.5,0.5,1,2")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    args = parser.parse_args()
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.mc_strength = 0.0
    args.fast_val = True
    args.fast_test = True
    steps = [int(value) for value in args.steps.split(",")]
    deltas = [float(value) for value in args.deltas.split(",")]
    exp = make_exp(args)
    for module in (exp.model, exp.cond_pred_model, exp.cond_pred_model_g):
        module.eval()
    result = diagnose(
        exp, getattr(exp, f"{args.split}_loader"), args.num_batches,
        args.seed, steps, deltas,
    )
    result["protocol"].update({"split": args.split, "checkpoint": args.ckpt_dir})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"denoiser_t_x_sensitivity_{args.split}.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result["summary"], indent=2), flush=True)
    print(f"[denoiser-sensitivity] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
