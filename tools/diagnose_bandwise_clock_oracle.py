"""Truth-assisted scalar/dual continuous-clock oracle diagnostic.

This is an upper-bound mechanism test, not a deployable evaluation: future Y0
is used only to project free-running states onto scalar or bandwise VP paths.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.layer.bandwise_continuous_clock import (
    ContinuousLogSNRSchedule,
    DCTBandProjector,
    projection_time,
    recover_clean,
    unwhiten_residual,
    whiten_residual,
)
from src.layer.nsdiff_utils import p_sample_loop_pe
from tools.diagnose_temporal_error_sources_gx import sampler_args
from tools.paired_rclr_eval import make_exp
from tools.train_rollout_crps_adapter import prepare_batch


def band_mse(error, projector):
    low, high = projector.split(error)
    return {
        "full": float(error.square().mean()),
        "low": float(low.square().mean()),
        "high": float(high.square().mean()),
    }


def add_metrics(target, prefix, metrics, weight):
    for key, value in metrics.items():
        target[f"{prefix}_{key}"] += float(value) * weight


@torch.no_grad()
def diagnose(exp, loader, num_batches, seed, grid_size, low_fraction, max_shift):
    schedule = ContinuousLogSNRSchedule(exp.model.alphas_cumprod)
    T = schedule.num_steps
    totals = [defaultdict(float) for _ in range(T)]
    counts = [0 for _ in range(T)]

    for batch_index, batch in enumerate(loader):
        if batch_index >= int(num_batches):
            break
        batch_x, batch_x_mark, truth, _history, prior, gx = prepare_batch(exp, batch)
        projector = DCTBandProjector(truth.shape[-2], low_fraction=low_fraction)
        torch.manual_seed(int(seed) + batch_index)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed) + batch_index)
        sequence = p_sample_loop_pe(
            *sampler_args(exp, batch_x, batch_x_mark, prior, gx),
            terminal_adapter=exp.terminal_adapter,
            terminal_start_scale=exp._terminal_start_scale_value,
            prior_terminal_bridge=exp.prior_terminal_bridge,
        )
        clean_z = whiten_residual(truth, prior, gx)
        clean_low, clean_high = projector.split(clean_z)
        batch_size = truth.shape[0]

        for t in range(T):
            candidates = torch.linspace(
                max(0.0, float(t) - float(max_shift)),
                min(float(T - 1), float(t) + float(max_shift)),
                int(grid_size), device=exp.device,
            )
            state = sequence[T - 1 - t]
            state_z = whiten_residual(state, prior, gx)
            state_low, state_high = projector.split(state_z)
            scalar_tau, scalar_nll = projection_time(
                state_z, clean_z, schedule, candidates
            )
            low_tau, low_nll = projection_time(
                state_low, clean_low, schedule, candidates
            )
            high_tau, high_nll = projection_time(
                state_high, clean_high, schedule, candidates
            )
            nominal_long = torch.full(
                (batch_size,), t, device=state.device, dtype=torch.long
            )
            nominal_float = nominal_long.to(state.dtype)

            eps_nominal, _ = exp.model(
                batch_x, batch_x_mark, state, prior, gx, nominal_long
            )
            eps_scalar, _ = exp.model(
                batch_x, batch_x_mark, state, prior, gx, scalar_tau
            )
            eps_low_clock, _ = exp.model(
                batch_x, batch_x_mark, state, prior, gx, low_tau
            )
            eps_high_clock, _ = exp.model(
                batch_x, batch_x_mark, state, prior, gx, high_tau
            )
            eps_low, _ = projector.split(eps_low_clock)
            _, eps_high = projector.split(eps_high_clock)

            z0_nominal = recover_clean(state_z, eps_nominal, nominal_float, schedule)
            # Isolates the old condition-only intervention: oracle time enters
            # the network, while reconstruction coefficients remain nominal.
            z0_scalar_condition = recover_clean(
                state_z, eps_scalar, nominal_float, schedule
            )
            z0_dual_condition = (
                recover_clean(state_low, eps_low, nominal_float, schedule)
                + recover_clean(state_high, eps_high, nominal_float, schedule)
            )
            # Dynamics-consistent variants: interpretation time and coefficients
            # come from the same continuous log-SNR path.
            z0_scalar_full = recover_clean(state_z, eps_scalar, scalar_tau, schedule)
            z0_dual_full = (
                recover_clean(state_low, eps_low, low_tau, schedule)
                + recover_clean(state_high, eps_high, high_tau, schedule)
            )

            row = totals[t]
            add_metrics(row, "nominal", band_mse(
                unwhiten_residual(z0_nominal, prior, gx) - truth, projector
            ), batch_size)
            add_metrics(row, "scalar_condition", band_mse(
                unwhiten_residual(z0_scalar_condition, prior, gx) - truth, projector
            ), batch_size)
            add_metrics(row, "dual_condition", band_mse(
                unwhiten_residual(z0_dual_condition, prior, gx) - truth, projector
            ), batch_size)
            add_metrics(row, "scalar_full", band_mse(
                unwhiten_residual(z0_scalar_full, prior, gx) - truth, projector
            ), batch_size)
            add_metrics(row, "dual_full", band_mse(
                unwhiten_residual(z0_dual_full, prior, gx) - truth, projector
            ), batch_size)
            row["scalar_tau"] += float(scalar_tau.sum())
            row["low_tau"] += float(low_tau.sum())
            row["high_tau"] += float(high_tau.sum())
            row["dual_gap_abs"] += float((low_tau - high_tau).abs().sum())
            row["scalar_nll"] += float(scalar_nll.sum())
            row["low_nll"] += float(low_nll.sum())
            row["high_nll"] += float(high_nll.sum())
            counts[t] += batch_size
        print(f"[band-clock-oracle] batch {batch_index + 1}/{num_batches}", flush=True)

    rows = []
    for t, (total, count) in enumerate(zip(totals, counts)):
        row = {"t": t, "count": count}
        row.update({key: value / max(count, 1) for key, value in total.items()})
        row["scalar_shift"] = row.get("scalar_tau", 0.0) - t
        row["low_shift"] = row.get("low_tau", 0.0) - t
        row["high_shift"] = row.get("high_tau", 0.0) - t
        rows.append(row)

    aggregate = {}
    metric_keys = [key for key in rows[0] if key.endswith(("_full", "_low", "_high"))]
    total_count = sum(counts)
    for key in metric_keys:
        aggregate[key] = sum(row[key] * row["count"] for row in rows) / max(total_count, 1)
    for method in ("scalar_condition", "dual_condition", "scalar_full", "dual_full"):
        base = aggregate["nominal_full"]
        aggregate[f"{method}_relative_full"] = aggregate[f"{method}_full"] / base - 1.0

    return {
        "protocol": {
            "truth_assisted_oracle": True,
            "deployable_metric": False,
            "num_batches": int(num_batches),
            "grid_size": int(grid_size),
            "projection_max_shift": float(max_shift),
            "low_fraction": float(low_fraction),
            "dct_cutoff": int(round(exp.pred_len * low_fraction)),
            "log_snr_convention": "log(alpha^2/sigma^2)",
        },
        "aggregate": aggregate,
        "steps": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--out_dir", default="diagnostics/bandwise_clock_oracle")
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--minisample", type=int, default=10)
    parser.add_argument("--num_batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--grid_size", type=int, default=381)
    parser.add_argument("--low_fraction", type=float, default=0.25)
    parser.add_argument("--max_shift", type=float, default=2.0)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    args = parser.parse_args()
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.mc_strength = 0.0
    args.fast_val = True
    args.fast_test = True
    exp = make_exp(args)
    for module in (exp.model, exp.cond_pred_model, exp.cond_pred_model_g):
        module.eval()
    loader = getattr(exp, f"{args.split}_loader")
    result = diagnose(
        exp, loader, args.num_batches, args.seed, args.grid_size,
        args.low_fraction, args.max_shift,
    )
    result["protocol"].update({"split": args.split, "checkpoint": args.ckpt_dir})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"bandwise_clock_oracle_{args.split}.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result["aggregate"], indent=2), flush=True)
    print(f"[band-clock-oracle] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
