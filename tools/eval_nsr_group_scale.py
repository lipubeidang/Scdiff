"""Select NSR group-shared center strength and raw residual scale on validation."""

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
from tools.paired_rclr_eval import fast_ensemble_crps, make_exp
from tools.train_exposure_response_alignment import set_eval_mode


def transform(baseline, corrected, center_weight, residual_scale):
    base_mean = baseline.mean(dim=-1, keepdim=True)
    corr_mean = corrected.mean(dim=-1, keepdim=True)
    center = base_mean + float(center_weight) * (corr_mean - base_mean)
    residual = corrected - corr_mean
    return center + float(residual_scale) * residual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--minisample", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260801)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--max_ratio", type=float, default=2.0)
    parser.add_argument("--strength_grid", default="0.25,0.5,0.75,1")
    parser.add_argument("--center_grid", default="0.5,0.75,1,1.25")
    parser.add_argument("--residual_scale_grid", default="0.8,0.9,1,1.025,1.05,1.075,1.1,1.15,1.2")
    parser.add_argument("--active_steps", default="1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19")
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
        exp.dataset.num_features, hidden=args.hidden, max_ratio=args.max_ratio
    ).to(exp.device)
    adapter.load_state_dict(torch.load(args.adapter_path, map_location=exp.device))
    adapter.eval()

    def configure(enabled, strength):
        set_eval_mode(exp, adapter, enabled, strength, center_only=True)
        exp.exposure_response_active_steps = args.active_steps

    configure(False, 0.0)
    baseline_val = collect(exp, exp.val_loader, args.eval_seed)
    baseline_test = collect(exp, exp.test_loader, args.eval_seed + 1)
    validation = []
    corrected_by_strength = {}
    for strength in [float(v) for v in args.strength_grid.split(",") if v.strip()]:
        configure(True, strength)
        corrected = collect(exp, exp.val_loader, args.eval_seed)
        corrected_by_strength[strength] = corrected
        for center_weight in [float(v) for v in args.center_grid.split(",") if v.strip()]:
            for residual_scale in [
                float(v) for v in args.residual_scale_grid.split(",") if v.strip()
            ]:
                prediction = transform(
                    baseline_val["preds"], corrected["preds"], center_weight, residual_scale
                )
                validation.append(
                    {
                        "strength": strength,
                        "center_weight": center_weight,
                        "residual_scale": residual_scale,
                        "fast_crps": fast_ensemble_crps(prediction, baseline_val["truths"]),
                    }
                )
    best = min(validation, key=lambda row: row["fast_crps"])
    configure(True, best["strength"])
    corrected_test = collect(exp, exp.test_loader, args.eval_seed + 1)
    final_test = transform(
        baseline_test["preds"],
        corrected_test["preds"],
        best["center_weight"],
        best["residual_scale"],
    )
    baseline_metrics = score(exp, baseline_test["preds"], baseline_test["truths"])
    final_metrics = score(exp, final_test, baseline_test["truths"])
    result = {
        "best": best,
        "baseline_test": baseline_metrics,
        "final_test": final_metrics,
        "relative_crps_improvement": (
            baseline_metrics["fast_crps"] - final_metrics["fast_crps"]
        ) / baseline_metrics["fast_crps"],
        "target_reached": final_metrics["fast_crps"] <= baseline_metrics["fast_crps"] * 0.96,
        "validation": validation,
    }
    out_path = out_dir / "nsr_group_scale.json"
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[nsr-group-scale] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
