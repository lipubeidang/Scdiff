"""Paired ETTh1 test-only ablation for Baseline, MC, Rollout, and MC+Rollout."""

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torch_timeseries.utils.reproduce import reproducible

from src.layer.rollout_crps_adapter import EpsResidualAdapter
from tools.paired_rclr_eval import make_exp


def reset_sampler_flags(exp):
    exp.use_marginal_consistency = 0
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


def set_baseline(exp):
    reset_sampler_flags(exp)


def set_mc(exp, strength):
    reset_sampler_flags(exp)
    exp.use_marginal_consistency = 1
    exp.marginal_consistency_strength = float(strength)
    exp.marginal_consistency_norm = "channel"
    exp.marginal_consistency_start_ratio = 1.0
    exp.marginal_consistency_x0_smooth = 0.0
    exp.marginal_consistency_time_power = 0.0
    exp.marginal_consistency_final_x0_smooth = 0.0


def set_rollout(exp, adapter, adapter_strength, mc_strength):
    reset_sampler_flags(exp)
    exp.rollout_crps_adapter = adapter
    exp.use_rollout_crps_adapter = 1
    exp.rollout_crps_adapter_strength = float(adapter_strength)
    exp.rollout_crps_active_steps = "0,1,2"
    exp.rollout_crps_mc_strength = float(mc_strength)


def evaluate(exp, seed):
    reproducible(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    return exp._evaluate(exp.test_loader)


def delta(metrics, baseline):
    return {key: metrics[key] - baseline[key] for key in baseline if key in metrics}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--out_dir", default="diagnostics/test_rollout_ablation")
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260711)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--max_ratio", type=float, default=0.5)
    parser.add_argument("--mc_strength", type=float, default=0.5)
    parser.add_argument("--strength_grid", default="0.5,1,2,4")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.fast_val = True
    args.fast_test = True
    exp = make_exp(args)

    adapter = EpsResidualAdapter(
        exp.dataset.num_features, hidden=args.hidden, max_ratio=args.max_ratio
    ).to(exp.device)
    adapter.load_state_dict(torch.load(args.adapter_path, map_location=exp.device))
    adapter.eval()

    set_baseline(exp)
    baseline = evaluate(exp, args.eval_seed)
    set_mc(exp, args.mc_strength)
    mc = evaluate(exp, args.eval_seed)

    strengths = [float(x) for x in args.strength_grid.split(",") if x.strip()]
    rollout_results = []
    combined_results = []
    for strength in strengths:
        set_rollout(exp, adapter, strength, mc_strength=0.0)
        metrics = evaluate(exp, args.eval_seed)
        rollout_results.append({
            "strength": strength,
            "metrics": metrics,
            "delta_minus_baseline": delta(metrics, baseline),
        })

        set_rollout(exp, adapter, strength, mc_strength=args.mc_strength)
        metrics = evaluate(exp, args.eval_seed)
        combined_results.append({
            "strength": strength,
            "metrics": metrics,
            "delta_minus_baseline": delta(metrics, baseline),
            "delta_minus_mc": delta(metrics, mc),
        })

    result = {
        "protocol": {
            "split": "test",
            "fast_test": True,
            "paired_eval_seed": args.eval_seed,
            "checkpoint": args.ckpt_dir,
            "adapter_path": args.adapter_path,
            "mc_strength": args.mc_strength,
            "rollout_active_steps": [0, 1, 2],
        },
        "baseline": baseline,
        "mc": mc,
        "delta_mc_minus_baseline": delta(mc, baseline),
        "rollout_only": rollout_results,
        "mc_plus_rollout": combined_results,
        "canonical_strength": 1.0,
        "test_oracle": {
            "rollout_only": min(rollout_results, key=lambda x: x["metrics"]["crps"]),
            "mc_plus_rollout": min(combined_results, key=lambda x: x["metrics"]["crps"]),
        },
    }
    out_path = out_dir / "etth1_test_rollout_ablation.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[test-rollout-ablation] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
