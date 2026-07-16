"""Ablate active correction steps and validation-calibrated residual retention."""

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.layer.exposure_response_alignment import ExposureResponseAdapter
from tools.eval_exposure_response_hybrid import collect, score
from tools.paired_rclr_eval import make_exp
from tools.train_exposure_response_alignment import set_eval_mode


def reconstruct(baseline, corrected, center_weight, residual_scale):
    base_mean = baseline.mean(dim=-1, keepdim=True)
    corrected_mean = corrected.mean(dim=-1, keepdim=True)
    center = base_mean + float(center_weight) * (corrected_mean - base_mean)
    return center + float(residual_scale) * (baseline - base_mean)


def step_patterns(n_steps):
    return {
        "all_steps": "",
        "chain_only": ",".join(str(t) for t in range(1, n_steps)),
        "endpoint_only": "0",
        "late_5": "0,1,2,3,4",
        "every_2": ",".join(str(t) for t in range(0, n_steps, 2)),
        "every_4": ",".join(str(t) for t in range(0, n_steps, 4)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260801)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--max_ratio", type=float, default=2.0)
    parser.add_argument("--strength", type=float, default=0.5)
    parser.add_argument("--center_grid", default="0.5,0.75,1.0")
    parser.add_argument("--residual_grid", default="0.5,0.75,1.0,1.25")
    parser.add_argument(
        "--patterns",
        default="",
        help="Optional comma-separated subset of pattern names.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.mc_strength = 0.0
    args.fast_val = True
    args.fast_test = True
    exp = make_exp(args)
    adapter = ExposureResponseAdapter(
        exp.dataset.num_features,
        hidden=args.hidden,
        max_ratio=args.max_ratio,
    ).to(exp.device)
    adapter.load_state_dict(torch.load(args.adapter_path, map_location=exp.device))
    adapter.eval()

    def configure(enabled, active_steps):
        set_eval_mode(exp, adapter, enabled, args.strength if enabled else 0.0)
        exp.exposure_response_active_steps = active_steps

    configure(False, "")
    baseline_val = collect(exp, exp.val_loader, args.eval_seed)
    baseline_test = collect(exp, exp.test_loader, args.eval_seed + 1)
    baseline_metrics = {
        "validation": score(exp, baseline_val["preds"], baseline_val["truths"]),
        "test": score(exp, baseline_test["preds"], baseline_test["truths"]),
    }

    center_grid = [float(v) for v in args.center_grid.split(",") if v.strip()]
    residual_grid = [
        float(v) for v in args.residual_grid.split(",") if v.strip()
    ]
    patterns = step_patterns(exp.model.num_timesteps)
    if args.patterns.strip():
        selected = {name.strip() for name in args.patterns.split(",")}
        unknown = selected.difference(patterns)
        if unknown:
            raise ValueError(f"unknown patterns: {sorted(unknown)}")
        patterns = {name: steps for name, steps in patterns.items() if name in selected}

    results = []
    for name, active_steps in patterns.items():
        configure(True, active_steps)
        corrected_val = collect(exp, exp.val_loader, args.eval_seed)
        candidates = []
        for center_weight in center_grid:
            for residual_scale in residual_grid:
                predictions = reconstruct(
                    baseline_val["preds"],
                    corrected_val["preds"],
                    center_weight,
                    residual_scale,
                )
                candidates.append(
                    {
                        "center_weight": center_weight,
                        "residual_scale": residual_scale,
                        "metrics": score(exp, predictions, baseline_val["truths"]),
                    }
                )
        best = min(candidates, key=lambda row: row["metrics"]["fast_crps"])

        configure(True, active_steps)
        corrected_test = collect(exp, exp.test_loader, args.eval_seed + 1)
        reconstructed_test = reconstruct(
            baseline_test["preds"],
            corrected_test["preds"],
            best["center_weight"],
            best["residual_scale"],
        )
        test_metrics = score(exp, reconstructed_test, baseline_test["truths"])
        raw_test_metrics = score(
            exp, corrected_test["preds"], baseline_test["truths"]
        )
        delta = {
            key: test_metrics[key] - baseline_metrics["test"][key]
            for key in baseline_metrics["test"]
            if key in test_metrics
        }
        results.append(
            {
                "name": name,
                "active_steps": active_steps or "all",
                "strength": args.strength,
                "best_validation": best,
                "raw_test": raw_test_metrics,
                "reconstructed_test": test_metrics,
                "delta_test_minus_baseline": delta,
            }
        )

    result = {
        "checkpoint": args.ckpt_dir,
        "adapter_path": args.adapter_path,
        "baseline": baseline_metrics,
        "results": results,
        "best_validation_pattern": min(
            results, key=lambda row: row["best_validation"]["metrics"]["fast_crps"]
        )["name"],
    }
    out_path = out_dir / "truth_x0_step_ablation.json"
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[truth-x0-step-ablation] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
