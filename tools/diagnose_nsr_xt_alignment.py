"""Compare Baseline and NSR reverse states against true-x0 forward marginals.

This is a mechanism diagnostic, not a forecasting metric.  Baseline and NSR
share the checkpoint, data, initial prior draw, and every Gaussian innovation.
For each reverse state X_20 ... X_1, the script compares its residual around
the true-x0 forward mean with the nominal training noise power.  X_0 is scored
separately because the clean endpoint has zero nominal forward variance.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.layer.exposure_response_alignment import (  # noqa: E402
    ExposureResponseAdapter,
    p_sample_loop_pe_exposure_response,
)
from src.layer.nsdiff_utils import EPS  # noqa: E402
from tools.paired_sssc_eval import (  # noqa: E402
    load_checkpoint_into_experiment,
    locate_checkpoint_files,
)
from tools.record_xt_trajectories import (  # noqa: E402
    build_training_xt_trajectory,
    compute_prior,
    inverse,
    make_exp,
    run_baseline,
    sampler_args,
    seed_all,
)


def move_batch(exp, batch):
    batch_x, batch_y, origin_x, origin_y, x_mark, y_mark = batch
    return {
        "batch_x": batch_x.to(exp.device).float(),
        "batch_y": batch_y.to(exp.device).float(),
        "origin_x": origin_x.cpu().float(),
        "origin_y": origin_y.cpu().float(),
        "x_mark": x_mark.to(exp.device).float(),
        "y_mark": y_mark.to(exp.device).float(),
    }


@torch.no_grad()
def run_nsr(exp, batch, fx, gx, adapter, eval_seed, strength, active_steps):
    seed_all(eval_seed)
    sequence = p_sample_loop_pe_exposure_response(
        *sampler_args(exp, batch, fx, gx),
        adapter=adapter,
        strength=float(strength),
        active_steps=active_steps,
        group_size=1,
        center_only=False,
        center_blend=0.0,
        terminal_adapter=None,
        terminal_start_scale=1.0,
        prior_terminal_bridge=None,
        virtual_prior_step=False,
    )
    return torch.stack(sequence)


def fresh_accumulator(n_steps):
    keys = (
        "count",
        "signal_power_sum",
        "train_residual_power_sum",
        "baseline_residual_power_sum",
        "nsr_residual_power_sum",
        "baseline_forward_sq_sum",
        "nsr_forward_sq_sum",
        "baseline_truth_sq_sum",
        "nsr_truth_sq_sum",
        "baseline_truth_abs_sum",
        "nsr_truth_abs_sum",
        "baseline_nsr_sq_sum",
        "baseline_residual_sum",
        "nsr_residual_sum",
    )
    return [{key: 0.0 for key in keys} for _ in range(n_steps + 1)]


def add_tensor(acc, key, value):
    acc[key] += float(value.detach().double().sum().cpu())


@torch.no_grad()
def accumulate(exp, accumulators, training, baseline, nsr, truth, fx, gx):
    n_steps = int(exp.model.num_timesteps)
    scale_sq = gx.clamp_min(EPS)
    for sequence_index in range(n_steps + 1):
        state_label = n_steps - sequence_index
        acc = accumulators[sequence_index]
        train_state = training[sequence_index]
        baseline_state = baseline[sequence_index]
        nsr_state = nsr[sequence_index]
        count = int(train_state.numel())
        acc["count"] += count

        if state_label > 0:
            schedule_t = state_label - 1
            sqrt_alpha = exp.model.alphas_bar_sqrt[schedule_t]
            signal = sqrt_alpha * truth + (1.0 - sqrt_alpha) * fx
            signal_component = signal - fx
            forward_state = train_state
            train_residual = train_state - signal
            baseline_residual = baseline_state - signal
            nsr_residual = nsr_state - signal
            add_tensor(acc, "signal_power_sum", signal_component.square() / scale_sq)
            add_tensor(acc, "train_residual_power_sum", train_residual.square() / scale_sq)
            add_tensor(
                acc, "baseline_residual_power_sum", baseline_residual.square() / scale_sq
            )
            add_tensor(acc, "nsr_residual_power_sum", nsr_residual.square() / scale_sq)
            add_tensor(acc, "baseline_residual_sum", baseline_residual / gx.sqrt().clamp_min(EPS))
            add_tensor(acc, "nsr_residual_sum", nsr_residual / gx.sqrt().clamp_min(EPS))
        else:
            forward_state = truth

        add_tensor(acc, "baseline_forward_sq_sum", (baseline_state - forward_state).square())
        add_tensor(acc, "nsr_forward_sq_sum", (nsr_state - forward_state).square())
        add_tensor(acc, "baseline_truth_sq_sum", (baseline_state - truth).square())
        add_tensor(acc, "nsr_truth_sq_sum", (nsr_state - truth).square())
        add_tensor(acc, "baseline_truth_abs_sum", (baseline_state - truth).abs())
        add_tensor(acc, "nsr_truth_abs_sum", (nsr_state - truth).abs())
        add_tensor(acc, "baseline_nsr_sq_sum", (baseline_state - nsr_state).square())


def safe_ratio(numerator, denominator):
    if denominator == 0.0:
        return float("nan")
    return numerator / denominator


def finish_rows(exp, accumulators):
    rows = []
    n_steps = int(exp.model.num_timesteps)
    for sequence_index, acc in enumerate(accumulators):
        state_label = n_steps - sequence_index
        count = max(float(acc["count"]), 1.0)
        row = {
            "state": f"X_{state_label}",
            "state_label": state_label,
            "schedule_t": state_label - 1 if state_label > 0 else -1,
            "num_scalars": int(acc["count"]),
            "baseline_rmse_to_forward_draw": math.sqrt(acc["baseline_forward_sq_sum"] / count),
            "nsr_rmse_to_forward_draw": math.sqrt(acc["nsr_forward_sq_sum"] / count),
            "baseline_rmse_to_true_x0": math.sqrt(acc["baseline_truth_sq_sum"] / count),
            "nsr_rmse_to_true_x0": math.sqrt(acc["nsr_truth_sq_sum"] / count),
            "baseline_mae_to_true_x0": acc["baseline_truth_abs_sum"] / count,
            "nsr_mae_to_true_x0": acc["nsr_truth_abs_sum"] / count,
            "baseline_nsr_state_rmse": math.sqrt(acc["baseline_nsr_sq_sum"] / count),
        }
        if state_label > 0:
            schedule_t = state_label - 1
            nominal_noise = float(exp.model.betas_bar[schedule_t].detach().cpu())
            signal_power = acc["signal_power_sum"] / count
            train_noise = acc["train_residual_power_sum"] / count
            baseline_noise = acc["baseline_residual_power_sum"] / count
            nsr_noise = acc["nsr_residual_power_sum"] / count
            train_rho = safe_ratio(train_noise, nominal_noise)
            baseline_rho = safe_ratio(baseline_noise, nominal_noise)
            nsr_rho = safe_ratio(nsr_noise, nominal_noise)
            row.update({
                "nominal_noise_power_over_gx": nominal_noise,
                "signal_power_over_gx": signal_power,
                "train_forward_rho": train_rho,
                "baseline_rho": baseline_rho,
                "nsr_rho": nsr_rho,
                "baseline_snr_over_nominal": safe_ratio(1.0, baseline_rho),
                "nsr_snr_over_nominal": safe_ratio(1.0, nsr_rho),
                "rho_reduction_percent": 100.0 * safe_ratio(
                    baseline_rho - nsr_rho, baseline_rho
                ),
                "snr_ratio_improvement_percent": 100.0 * safe_ratio(
                    safe_ratio(1.0, nsr_rho) - safe_ratio(1.0, baseline_rho),
                    safe_ratio(1.0, baseline_rho),
                ),
                "baseline_standardized_residual_mean": acc["baseline_residual_sum"] / count,
                "nsr_standardized_residual_mean": acc["nsr_residual_sum"] / count,
                "nominal_snr": safe_ratio(signal_power, nominal_noise),
                "baseline_actual_snr": safe_ratio(signal_power, baseline_noise),
                "nsr_actual_snr": safe_ratio(signal_power, nsr_noise),
            })
        else:
            row.update({
                "nominal_noise_power_over_gx": float("nan"),
                "signal_power_over_gx": float("nan"),
                "train_forward_rho": float("nan"),
                "baseline_rho": float("nan"),
                "nsr_rho": float("nan"),
                "baseline_snr_over_nominal": float("nan"),
                "nsr_snr_over_nominal": float("nan"),
                "rho_reduction_percent": float("nan"),
                "snr_ratio_improvement_percent": float("nan"),
                "baseline_standardized_residual_mean": float("nan"),
                "nsr_standardized_residual_mean": float("nan"),
                "nominal_snr": float("inf"),
                "baseline_actual_snr": float("nan"),
                "nsr_actual_snr": float("nan"),
            })
        rows.append(row)
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def selected_table(rows):
    wanted = {20, 19, 15, 10, 5, 2, 1, 0}
    return [row for row in rows if row["state_label"] in wanted]


def markdown_report(metadata, rows):
    selected = selected_table(rows)
    lines = [
        "# NSR train-inference X_t alignment diagnostic",
        "",
        "Baseline and NSR use identical data, X_20, and Gaussian innovations. ",
        "For X_k (k>0), schedule_t=k-1 and rho is reverse residual power divided by the nominal forward noise power. ",
        "Thus SNR_actual/SNR_nominal = 1/rho. X_0 has zero nominal forward variance and is reported by endpoint error only.",
        "",
        f"- Checkpoint: `{metadata['checkpoint']}`",
        f"- Adapter: `{metadata['adapter']}`",
        f"- NSR strength: `{metadata['strength']}`",
        f"- Active steps: `{metadata['active_steps']}`",
        f"- Test batches/windows: `{metadata['batches']}` / `{metadata['windows']}`",
        "",
        "| State | Baseline rho | NSR rho | rho reduction | Baseline SNR/nominal | NSR SNR/nominal | Baseline RMSE to truth | NSR RMSE to truth |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in selected:
        if row["state_label"] == 0:
            lines.append(
                f"| X_0 | - | - | - | - | - | {row['baseline_rmse_to_true_x0']:.6f} | {row['nsr_rmse_to_true_x0']:.6f} |"
            )
        else:
            lines.append(
                f"| {row['state']} | {row['baseline_rho']:.4f} | {row['nsr_rho']:.4f} | "
                f"{row['rho_reduction_percent']:+.2f}% | {row['baseline_snr_over_nominal']:.4f} | "
                f"{row['nsr_snr_over_nominal']:.4f} | {row['baseline_rmse_to_true_x0']:.6f} | "
                f"{row['nsr_rmse_to_true_x0']:.6f} |"
            )
    valid = [row for row in rows if row["state_label"] > 0]
    mean_reduction = sum(row["rho_reduction_percent"] for row in valid) / len(valid)
    improved = sum(row["nsr_rho"] < row["baseline_rho"] for row in valid)
    endpoint = rows[-1]
    lines.extend([
        "",
        "## Aggregate",
        "",
        f"- NSR lowers rho at `{improved}/{len(valid)}` noisy states.",
        f"- Mean per-state rho reduction: `{mean_reduction:+.3f}%`.",
        f"- Endpoint X_0 RMSE: `{endpoint['baseline_rmse_to_true_x0']:.6f} -> {endpoint['nsr_rmse_to_true_x0']:.6f}`.",
        f"- Endpoint X_0 MAE: `{endpoint['baseline_mae_to_true_x0']:.6f} -> {endpoint['nsr_mae_to_true_x0']:.6f}`.",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval-seed", type=int, default=20260802)
    parser.add_argument("--strength", type=float, default=0.25)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--max-ratio", type=float, default=2.0)
    parser.add_argument(
        "--active-steps",
        default="all",
        help="all or comma-separated denoiser time labels, e.g. 1,2,...,19",
    )
    parser.add_argument("--max-batches", type=int, default=-1)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = make_exp(args.device, args.seed, with_pridge=False)
    checkpoint_dir = Path(args.ckpt_dir).resolve()
    load_checkpoint_into_experiment(
        exp,
        checkpoint_dir,
        locate_checkpoint_files(checkpoint_dir),
    )
    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()

    adapter = ExposureResponseAdapter(
        exp.dataset.num_features,
        hidden=args.hidden,
        max_ratio=args.max_ratio,
    ).to(exp.device)
    adapter.load_state_dict(torch.load(args.adapter_path, map_location=exp.device))
    adapter.eval()

    active_steps = None
    if args.active_steps.strip().lower() != "all":
        active_steps = {
            int(value) for value in args.active_steps.split(",") if value.strip()
        }

    accumulators = fresh_accumulator(int(exp.model.num_timesteps))
    first_batch_artifacts = None
    batches = 0
    windows = 0
    for batch_index, loader_batch in enumerate(exp.test_loader):
        if args.max_batches > 0 and batch_index >= args.max_batches:
            break
        batch = move_batch(exp, loader_batch)
        fx, gx = compute_prior(exp, batch)
        truth = batch["batch_y"][:, -exp.pred_len :, :]
        batch_seed = int(args.eval_seed) + batch_index
        baseline, _raw_prior = run_baseline(exp, batch, fx, gx, batch_seed)
        nsr = run_nsr(
            exp, batch, fx, gx, adapter, batch_seed, args.strength, active_steps
        )
        if not torch.equal(baseline[0], nsr[0]):
            raise RuntimeError("Baseline and NSR do not share the exact X_20")
        training, epsilon = build_training_xt_trajectory(
            exp, truth, fx, gx, batch_seed
        )
        accumulate(exp, accumulators, training, baseline, nsr, truth, fx, gx)
        if first_batch_artifacts is None:
            first_batch_artifacts = {
                "training_xt_normalized": training.detach().cpu().numpy(),
                "baseline_xt_normalized": baseline.detach().cpu().numpy(),
                "nsr_xt_normalized": nsr.detach().cpu().numpy(),
                "training_xt_real": inverse(exp, training).numpy(),
                "baseline_xt_real": inverse(exp, baseline).numpy(),
                "nsr_xt_real": inverse(exp, nsr).numpy(),
                "truth_normalized": truth.detach().cpu().numpy(),
                "fx_normalized": fx.detach().cpu().numpy(),
                "gx_normalized_variance": gx.detach().cpu().numpy(),
                "forward_epsilon": epsilon.detach().cpu().numpy(),
            }
        batches += 1
        windows += int(truth.shape[0])
        print(f"[nsr-xt] batch={batches} windows={windows}", flush=True)

    rows = finish_rows(exp, accumulators)
    metadata = {
        "checkpoint": str(Path(args.ckpt_dir).resolve()),
        "adapter": str(Path(args.adapter_path).resolve()),
        "training_seed": args.seed,
        "evaluation_seed_base": args.eval_seed,
        "strength": args.strength,
        "active_steps": "all" if active_steps is None else sorted(active_steps),
        "batches": batches,
        "windows": windows,
        "diffusion_steps": int(exp.model.num_timesteps),
        "state_schedule_mapping": "X_k uses schedule_t=k-1 for k>0; X_0 is clean endpoint",
        "forward_formula": "sqrt(alpha_bar_t)*x0+(1-sqrt(alpha_bar_t))*fx+sqrt(beta_bar_t*gx)*epsilon",
        "paired_protocol": "same checkpoint, data, X_20, and Gaussian innovations",
    }
    write_csv(out_dir / "nsr_xt_alignment_by_state.csv", rows)
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    if first_batch_artifacts is not None:
        np.savez_compressed(out_dir / "first_batch_exact_xt.npz", **first_batch_artifacts)
    report = markdown_report(metadata, rows)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
