"""Step-location ablation for a trained RCLR-v1 adapter."""

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torch_timeseries.utils.reproduce import reproducible

from src.layer.rclr_v1 import RCLRAdapter
from tools.paired_rclr_eval import make_exp


def evaluate(exp, loader, seed):
    reproducible(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return exp._evaluate(loader)


def set_mc(exp, mc_strength):
    exp.use_rclr_v1 = 0
    exp.use_marginal_consistency = 1
    exp.marginal_consistency_strength = float(mc_strength)
    exp.marginal_consistency_norm = "channel"
    exp.marginal_consistency_start_ratio = 1.0
    exp.marginal_consistency_time_power = 0.0


def set_rclr(exp, adapter, steps, strength, mc_strength):
    exp.rclr_v1_adapter = adapter
    exp.use_rclr_v1 = 1
    exp.use_marginal_consistency = 0
    exp.rclr_v1_strength = float(strength)
    exp.rclr_v1_time_power = 1.0
    exp.rclr_v1_time_floor = 0.0
    exp.rclr_v1_mc_strength = float(mc_strength)
    exp.rclr_v1_active_steps = ",".join(str(step) for step in steps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260710)
    parser.add_argument("--out_dir", default="diagnostics/rclr_step_ablation")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lowpass_kernel", type=int, default=25)
    parser.add_argument("--max_ratio", type=float, default=1.0)
    parser.add_argument("--mc_strength", type=float, default=0.5)
    parser.add_argument("--strength_grid", default="0.05,0.1,0.25,0.5")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.fast_val = True
    args.fast_test = True
    exp = make_exp(args)

    adapter = RCLRAdapter(
        exp.dataset.num_features,
        hidden=args.hidden,
        lowpass_kernel=args.lowpass_kernel,
        max_ratio=args.max_ratio,
    ).to(exp.device)
    state = torch.load(args.adapter_path, map_location=exp.device)
    adapter.load_state_dict(state)
    adapter.eval()

    masks = {
        "t0_only": [0],
        "t1_only": [1],
        "t2_only": [2],
        "last2": [0, 1],
        "last3": [0, 1, 2],
        "last5": [0, 1, 2, 3, 4],
        "skip_even_0_4": [0, 2, 4],
        "skip_even_0_8": [0, 2, 4, 6, 8],
    }
    strengths = [float(x) for x in args.strength_grid.split(",") if x.strip()]

    print("[rclr-step] validation MC baseline", flush=True)
    set_mc(exp, args.mc_strength)
    baseline_val = evaluate(exp, exp.val_loader, args.eval_seed)
    val_results = []
    for name, steps in masks.items():
        for strength in strengths:
            print(f"[rclr-step] validation {name} strength={strength}", flush=True)
            set_rclr(exp, adapter, steps, strength, args.mc_strength)
            metrics = evaluate(exp, exp.val_loader, args.eval_seed)
            val_results.append(
                {"name": name, "steps": steps, "strength": strength, "metrics": metrics}
            )
    best = min(val_results, key=lambda item: item["metrics"]["crps"])

    print("[rclr-step] paired test MC baseline", flush=True)
    set_mc(exp, args.mc_strength)
    baseline_test = evaluate(exp, exp.test_loader, args.eval_seed + 1)
    print(
        f"[rclr-step] paired test {best['name']} strength={best['strength']}", flush=True
    )
    set_rclr(exp, adapter, best["steps"], best["strength"], args.mc_strength)
    rclr_test = evaluate(exp, exp.test_loader, args.eval_seed + 1)
    delta = {key: rclr_test[key] - baseline_test[key] for key in baseline_test if key in rclr_test}

    result = {
        "checkpoint": str(args.ckpt_dir),
        "adapter_path": str(args.adapter_path),
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "baseline_val": baseline_val,
        "val_results": val_results,
        "best_config": {
            "name": best["name"],
            "steps": best["steps"],
            "strength": best["strength"],
            "val_metrics": best["metrics"],
        },
        "baseline_test": baseline_test,
        "rclr_test": rclr_test,
        "delta_rclr_minus_mc": delta,
    }
    out_path = out_dir / f"rclr_step_seed{args.seed}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["best_config"], indent=2), flush=True)
    print(json.dumps({"baseline_test": baseline_test, "rclr_test": rclr_test, "delta": delta}, indent=2), flush=True)
    print(f"[rclr-step] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
