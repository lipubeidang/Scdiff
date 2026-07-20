"""Evaluate response alignment while preserving baseline ensemble residuals."""

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.layer.exposure_response_alignment import ExposureResponseAdapter
from tools.paired_rclr_eval import (
    collect_rollout_context,
    evaluate_tensor_metrics,
    fast_ensemble_crps,
    make_exp,
)
from tools.train_exposure_response_alignment import set_eval_mode


def hybrid_predictions(baseline, corrected, center_weight):
    base_mean = baseline.mean(dim=-1, keepdim=True)
    corrected_mean = corrected.mean(dim=-1, keepdim=True)
    center = base_mean + float(center_weight) * (corrected_mean - base_mean)
    return center + (baseline - base_mean)


def score(exp, predictions, truths):
    metrics = evaluate_tensor_metrics(exp, predictions, truths)
    # Empirical ensemble CRPS = A - D, where A measures sample-to-truth
    # absolute error and D is the pairwise ensemble-dispersion reward.
    crps_a = (predictions - truths.unsqueeze(-1)).abs().mean()
    ordered = predictions.sort(dim=-1).values
    ensemble_size = ordered.shape[-1]
    coeff = torch.arange(
        1,
        ensemble_size + 1,
        dtype=ordered.dtype,
        device=ordered.device,
    )
    coeff = 2.0 * coeff - float(ensemble_size) - 1.0
    crps_d = (
        (ordered * coeff).sum(dim=-1) / float(ensemble_size * ensemble_size)
    ).mean()
    metrics["crps_A"] = float(crps_a)
    metrics["crps_D"] = float(crps_d)
    metrics["fast_crps"] = float(crps_a - crps_d)
    metrics["mean_sample_std"] = float(
        predictions.std(dim=-1, unbiased=False).mean()
    )
    metrics["ensemble_mean_mae"] = float(
        (predictions.mean(dim=-1) - truths).abs().mean()
    )
    return metrics


def collect(exp, loader, seed):
    return collect_rollout_context(exp, loader, seed, max_batches=-1)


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
    parser.add_argument("--strength_grid", default="0.1,0.25,0.5,0.75,1.0")
    parser.add_argument("--center_grid", default="0.25,0.5,0.75,1.0")
    parser.add_argument("--chain_center_only", action="store_true")
    parser.add_argument(
        "--center_blend_grid",
        default="0",
        help="Within-group individual correction fraction; 0 is shared, 1 is individual.",
    )
    parser.add_argument(
        "--select_raw",
        action="store_true",
        help="Select strength by raw corrected CRPS instead of residual-restored CRPS.",
    )
    parser.add_argument(
        "--active_steps",
        default="",
        help="Optional comma-separated diffusion steps to correct.",
    )
    parser.add_argument(
        "--disable_pridge",
        action="store_true",
        help="Disable PriorTerminalBridge for an NSR-only ablation.",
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
    if args.disable_pridge:
        # Strict checkpoint loading must know the bridge is disabled before
        # experiment construction; clearing it afterwards is too late.
        args.use_prior_bridge = False
    exp = make_exp(args)
    if args.disable_pridge:
        exp.prior_terminal_bridge = None
    adapter = ExposureResponseAdapter(
        exp.dataset.num_features, hidden=args.hidden, max_ratio=args.max_ratio
    ).to(exp.device)
    adapter.load_state_dict(torch.load(args.adapter_path, map_location=exp.device))
    adapter.eval()

    def configure_eval(enabled, strength, center_blend=0.0):
        set_eval_mode(
            exp,
            adapter,
            enabled,
            strength,
            center_only=args.chain_center_only,
            center_blend=center_blend,
        )
        exp.exposure_response_active_steps = str(args.active_steps)

    configure_eval(False, 0.0, 0.0)
    baseline_val = collect(exp, exp.val_loader, args.eval_seed)
    validation = []
    for strength in [float(v) for v in args.strength_grid.split(",") if v.strip()]:
        for center_blend in [
            float(v) for v in args.center_blend_grid.split(",") if v.strip()
        ]:
            configure_eval(True, strength, center_blend)
            corrected = collect(exp, exp.val_loader, args.eval_seed)
            raw_metrics = score(exp, corrected["preds"], corrected["truths"])
            for center_weight in [
                float(v) for v in args.center_grid.split(",") if v.strip()
            ]:
                hybrid = hybrid_predictions(
                    baseline_val["preds"], corrected["preds"], center_weight
                )
                validation.append(
                    {
                        "strength": strength,
                        "center_blend": center_blend,
                        "center_weight": center_weight,
                        "raw_corrected": raw_metrics,
                        "hybrid": score(exp, hybrid, baseline_val["truths"]),
                    }
                )
    baseline_val_metrics = score(
        exp, baseline_val["preds"], baseline_val["truths"]
    )
    best = min(
        validation,
        key=lambda row: row["raw_corrected"]["fast_crps"]
        if args.select_raw
        else row["hybrid"]["fast_crps"],
    )

    test_seed = args.eval_seed + 1
    configure_eval(False, 0.0, 0.0)
    baseline_test = collect(exp, exp.test_loader, test_seed)
    configure_eval(True, best["strength"], best.get("center_blend", 0.0))
    corrected_test = collect(exp, exp.test_loader, test_seed)
    hybrid_test = hybrid_predictions(
        baseline_test["preds"], corrected_test["preds"], best["center_weight"]
    )
    test_metrics = {
        "baseline": score(exp, baseline_test["preds"], baseline_test["truths"]),
        "raw_corrected": score(
            exp, corrected_test["preds"], corrected_test["truths"]
        ),
        "dispersion_preserved": score(
            exp, hybrid_test, baseline_test["truths"]
        ),
    }
    delta = {
        key: test_metrics["dispersion_preserved"][key]
        - test_metrics["baseline"][key]
        for key in test_metrics["baseline"]
        if key in test_metrics["dispersion_preserved"]
    }
    result = {
        "baseline_validation": baseline_val_metrics,
        "validation": validation,
        "best": {
            "strength": best["strength"],
            "center_blend": best.get("center_blend", 0.0),
            "center_weight": best["center_weight"],
            "metrics": best["hybrid"],
        },
        "test": test_metrics,
        "delta_dispersion_preserved_minus_baseline": delta,
    }
    out_path = out_dir / "exposure_response_hybrid.json"
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[response-hybrid] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
