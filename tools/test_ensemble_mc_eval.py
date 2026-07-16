"""Paired Test evaluation of time-axis MC versus ensemble-grouped MC."""

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torch_timeseries.utils.reproduce import reproducible

from tools.paired_rclr_eval import make_exp


def set_sampler(
    exp, norm=None, strength=0.0, ensemble_strength=0.0,
    ensemble_mode="ensemble", x0_smooth=0.0, final_x0_smooth=0.0,
):
    exp.use_marginal_consistency = 0 if norm is None else 1
    exp.use_trajectory_alignment = 0
    exp.use_rollout_crps_adapter = 0
    exp.use_rclr_v1 = 0
    exp.use_temporal_eps_correction = 0
    exp.use_patch_stc = 0
    exp.use_patch_nsc = 0
    exp.use_fcp_lf = 0
    exp.use_ncc = 0
    exp.use_eps_amp = 0
    exp.use_ns_correction = False
    if norm is None:
        return
    exp.marginal_consistency_norm = str(norm)
    exp.marginal_consistency_strength = float(strength)
    exp.marginal_consistency_ensemble_strength = float(ensemble_strength)
    exp.marginal_consistency_ensemble_mode = str(ensemble_mode)
    exp.marginal_consistency_start_ratio = 1.0
    exp.marginal_consistency_x0_smooth = float(x0_smooth)
    exp.marginal_consistency_time_power = 0.0
    exp.marginal_consistency_final_x0_smooth = float(final_x0_smooth)
    exp.marginal_consistency_struct_lowpass_strength = 0.0
    exp.marginal_consistency_struct_acf_strength = 0.0
    exp.marginal_consistency_error_subspace_strength = 0.0


def evaluate(exp, seed):
    reproducible(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    return exp._evaluate(exp.test_loader)


def metric_delta(metrics, baseline):
    return {key: metrics[key] - baseline[key] for key in baseline if key in metrics}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--out_dir", default="diagnostics/test_ensemble_mc")
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260712)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--group_size", type=int, default=10)
    parser.add_argument("--mc_strength", type=float, default=0.5)
    parser.add_argument("--strength_grid", default="0.1,0.25,0.5")
    parser.add_argument("--ensemble_modes", default="ensemble")
    parser.add_argument("--x0_grid", default="")
    parser.add_argument("--final_x0_grid", default="")
    args = parser.parse_args()

    if 100 % int(args.group_size) != 0:
        raise ValueError("group_size must divide the configured 100 forecast samples")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.minisample = int(args.group_size)
    args.fast_val = True
    args.fast_test = True
    exp = make_exp(args)

    set_sampler(exp, None)
    baseline = evaluate(exp, args.eval_seed)
    set_sampler(exp, "channel", args.mc_strength)
    mc = evaluate(exp, args.eval_seed)

    egmc = []
    for strength in [float(x) for x in args.strength_grid.split(",") if x.strip()]:
        set_sampler(exp, "ensemble", strength)
        metrics = evaluate(exp, args.eval_seed)
        egmc.append({
            "strength": strength,
            "metrics": metrics,
            "delta_minus_baseline": metric_delta(metrics, baseline),
            "delta_minus_mc": metric_delta(metrics, mc),
        })

    mc_plus_egmc = []
    modes = [x.strip() for x in args.ensemble_modes.split(",") if x.strip()]
    for mode in modes:
        for strength in [float(x) for x in args.strength_grid.split(",") if x.strip()]:
            set_sampler(
                exp, "channel", args.mc_strength,
                ensemble_strength=strength, ensemble_mode=mode,
            )
            metrics = evaluate(exp, args.eval_seed)
            mc_plus_egmc.append({
                "ensemble_mode": mode,
                "ensemble_strength": strength,
                "metrics": metrics,
                "delta_minus_baseline": metric_delta(metrics, baseline),
                "delta_minus_mc": metric_delta(metrics, mc),
            })

    mc_smoothing = []
    for smooth in [float(x) for x in args.x0_grid.split(",") if x.strip()]:
        set_sampler(
            exp, "channel", args.mc_strength, x0_smooth=smooth
        )
        metrics = evaluate(exp, args.eval_seed)
        mc_smoothing.append({
            "mode": "x0_temporal",
            "strength": smooth,
            "metrics": metrics,
            "delta_minus_baseline": metric_delta(metrics, baseline),
            "delta_minus_mc": metric_delta(metrics, mc),
        })
    for smooth in [float(x) for x in args.final_x0_grid.split(",") if x.strip()]:
        set_sampler(
            exp, "channel", args.mc_strength, final_x0_smooth=smooth
        )
        metrics = evaluate(exp, args.eval_seed)
        mc_smoothing.append({
            "mode": "final_x0",
            "strength": smooth,
            "metrics": metrics,
            "delta_minus_baseline": metric_delta(metrics, baseline),
            "delta_minus_mc": metric_delta(metrics, mc),
        })

    result = {
        "protocol": {
            "split": "test",
            "fast_test": True,
            "checkpoint": args.ckpt_dir,
            "seed": args.seed,
            "paired_eval_seed": args.eval_seed,
            "forecast_samples": 100,
            "group_size": args.group_size,
        },
        "baseline": baseline,
        "mc": mc,
        "delta_mc_minus_baseline": metric_delta(mc, baseline),
        "egmc": egmc,
        "mc_plus_egmc": mc_plus_egmc,
        "mc_smoothing": mc_smoothing,
        "test_oracle": min(egmc, key=lambda item: item["metrics"]["crps"]),
        "combined_test_oracle": min(
            mc_plus_egmc, key=lambda item: item["metrics"]["crps"]
        ),
    }
    out_path = out_dir / f"etth1_test_egmc_k{args.group_size}.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[test-egmc] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
