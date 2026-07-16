"""Select a soft blend of NSR and baseline centered ensemble residuals."""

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


def blend_predictions(baseline, corrected, center_weight, baseline_weight):
    base_mean = baseline.mean(dim=-1, keepdim=True)
    corrected_mean = corrected.mean(dim=-1, keepdim=True)
    center = base_mean + float(center_weight) * (corrected_mean - base_mean)
    base_residual = baseline - base_mean
    corrected_residual = corrected - corrected_mean
    residual = (
        float(baseline_weight) * base_residual
        + (1.0 - float(baseline_weight)) * corrected_residual
    )
    return center + residual


def patterns(n_steps):
    return {
        "all_steps": "",
        "chain_only": ",".join(str(t) for t in range(1, n_steps)),
        "every_2": ",".join(str(t) for t in range(0, n_steps, 2)),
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
    parser.add_argument(
        "--baseline_weight_grid",
        default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0",
    )
    parser.add_argument("--qice_tolerance", type=float, default=0.02)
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
    weight_grid = [
        float(v) for v in args.baseline_weight_grid.split(",") if v.strip()
    ]

    results = []
    for name, active_steps in patterns(exp.model.num_timesteps).items():
        configure(True, active_steps)
        corrected_val = collect(exp, exp.val_loader, args.eval_seed)
        candidates = []
        for center_weight in center_grid:
            for baseline_weight in weight_grid:
                prediction = blend_predictions(
                    baseline_val["preds"],
                    corrected_val["preds"],
                    center_weight,
                    baseline_weight,
                )
                candidates.append(
                    {
                        "center_weight": center_weight,
                        "baseline_residual_weight": baseline_weight,
                        "metrics": score(exp, prediction, baseline_val["truths"]),
                    }
                )
        best_crps = min(candidates, key=lambda row: row["metrics"]["fast_crps"])
        qice_limit = baseline_metrics["validation"]["qice"] * (
            1.0 + float(args.qice_tolerance)
        )
        calibrated = [
            row for row in candidates if row["metrics"]["qice"] <= qice_limit
        ]
        best_calibrated = min(
            calibrated or candidates,
            key=lambda row: row["metrics"]["fast_crps"],
        )

        configure(True, active_steps)
        corrected_test = collect(exp, exp.test_loader, args.eval_seed + 1)

        def evaluate_choice(choice):
            prediction = blend_predictions(
                baseline_test["preds"],
                corrected_test["preds"],
                choice["center_weight"],
                choice["baseline_residual_weight"],
            )
            metrics = score(exp, prediction, baseline_test["truths"])
            delta = {
                key: metrics[key] - baseline_metrics["test"][key]
                for key in baseline_metrics["test"]
                if key in metrics
            }
            return {"selection": choice, "test": metrics, "delta": delta}

        results.append(
            {
                "name": name,
                "active_steps": active_steps or "all",
                "pure_crps_selection": evaluate_choice(best_crps),
                "qice_constrained_selection": evaluate_choice(best_calibrated),
            }
        )

    result = {
        "checkpoint": args.ckpt_dir,
        "adapter_path": args.adapter_path,
        "strength": args.strength,
        "qice_tolerance": args.qice_tolerance,
        "baseline": baseline_metrics,
        "results": results,
    }
    out_path = out_dir / "truth_x0_residual_blend.json"
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[truth-x0-residual-blend] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
