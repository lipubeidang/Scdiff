"""Evaluate sparse history/prior center interventions inside the NSR chain.

The history/prior coefficients are frozen before the test split is evaluated.
At an active reverse step, the intervention shifts the ensemble clean-state
center and leaves its centered residual unchanged.  A frozen endpoint residual
gate can optionally be applied after sampling so chain effects and final
dispersion recovery are reported separately.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.layer.exposure_response_alignment import ExposureResponseAdapter
from tools.eval_exposure_response_hybrid import score
from tools.paired_rclr_eval import collect_rollout_context, make_exp
from tools.train_exposure_response_alignment import set_eval_mode
from tools.train_nsr_conditional_gate import (
    ConditionalNSRGate,
    normalize_features,
    raw_features,
)


CONTEXT_NAMES = ("anchor", "gx", "trend", "last", "hist_scale")


def parse_variants(text: str):
    """Parse ``name:steps:strength`` entries separated by semicolons."""
    variants = []
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        name, steps, strength = item.split(":", 2)
        variants.append(
            {
                "name": name.strip(),
                "steps": steps.strip(),
                "strength": float(strength),
            }
        )
    return variants


def configure(exp, adapter, *, enabled, strength, anchor_steps, anchor_strength,
              weight_last, weight_prior):
    set_eval_mode(exp, adapter, enabled, strength if enabled else 0.0)
    # NSR corrects the reverse chain; the separate endpoint postprocessor below
    # handles the final t=0 location/dispersion calibration.
    exp.exposure_response_active_steps = ",".join(
        str(t) for t in range(1, exp.model.num_timesteps)
    )
    exp.exposure_response_context_anchor_steps = str(anchor_steps)
    exp.exposure_response_context_anchor_strength = float(anchor_strength)
    exp.exposure_response_context_anchor_weight_last = float(weight_last)
    exp.exposure_response_context_anchor_weight_prior = float(weight_prior)


@torch.no_grad()
def endpoint_prediction(baseline, corrected, gate_checkpoint, weight_last,
                        weight_prior):
    context = {name: baseline[name] for name in CONTEXT_NAMES}
    features = raw_features(baseline["preds"], corrected["preds"], context)
    features, _, _ = normalize_features(
        features,
        gate_checkpoint["feature_mean"],
        gate_checkpoint["feature_std"],
    )
    gate = ConditionalNSRGate(
        features.shape[-1],
        gate_checkpoint["config"]["hidden"],
        gate_checkpoint["config"]["max_offset_ratio"],
    )
    gate.load_state_dict(gate_checkpoint["state_dict"])
    gate.eval()
    _center_weight, residual_weight, _offset = gate(features)

    base_center = baseline["preds"].mean(dim=-1)
    corrected_center = corrected["preds"].mean(dim=-1)
    base_residual = (baseline["preds"] - base_center.unsqueeze(-1)).sort(
        dim=-1
    ).values
    corrected_residual = (
        corrected["preds"] - corrected_center.unsqueeze(-1)
    ).sort(dim=-1).values
    residual = (
        residual_weight.unsqueeze(-1) * base_residual
        + (1.0 - residual_weight).unsqueeze(-1) * corrected_residual
    )
    center = (
        corrected_center
        + float(weight_last) * (baseline["last"] - corrected_center)
        + float(weight_prior) * (baseline["anchor"] - corrected_center)
    )
    return center.unsqueeze(-1) + residual, {
        "residual_weight_mean": float(residual_weight.mean()),
        "residual_weight_std": float(residual_weight.std(unbiased=False)),
    }


def baseline_endpoint_prediction(baseline, weight_last, weight_prior):
    """Apply the same endpoint location formula without NSR."""
    center = baseline["preds"].mean(dim=-1)
    residual = baseline["preds"] - center.unsqueeze(-1)
    transported = (
        center
        + float(weight_last) * (baseline["last"] - center)
        + float(weight_prior) * (baseline["anchor"] - center)
    )
    return transported.unsqueeze(-1) + residual


def collect(exp, loader, seed, max_batches):
    return collect_rollout_context(
        exp, loader, seed, max_batches=int(max_batches)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--gate_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--minisample", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260901)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--max_ratio", type=float, default=2.0)
    parser.add_argument("--nsr_strength", type=float, default=0.5)
    parser.add_argument("--weight_last", type=float, default=0.14591485261917114)
    parser.add_argument("--weight_prior", type=float, default=-0.3597332239151001)
    parser.add_argument(
        "--no_nsr_weight_last", type=float, default=0.14665767550468445
    )
    parser.add_argument(
        "--no_nsr_weight_prior", type=float, default=-0.28003108501434326
    )
    parser.add_argument(
        "--variants",
        default=(
            "final_only::0;"
            "sparse_10_5_1:10,5,1:0.25;"
            "sparse_10_5_1_half:10,5,1:0.5;"
            "sparse_10_5_1_full:10,5,1:1.0;"
            "every4:17,13,9,5,1:0.25;"
            "all_chain:1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19:0.25"
        ),
    )
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--max_batches", type=int, default=-1)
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
    gate_checkpoint = torch.load(args.gate_path, map_location="cpu")
    loader = exp.val_loader if args.split == "val" else exp.test_loader

    configure(
        exp, adapter, enabled=False, strength=args.nsr_strength,
        anchor_steps="", anchor_strength=0.0,
        weight_last=args.weight_last, weight_prior=args.weight_prior,
    )
    baseline = collect(exp, loader, args.eval_seed, args.max_batches)
    baseline_metrics = score(exp, baseline["preds"], baseline["truths"])
    baseline_endpoint_same = score(
        exp,
        baseline_endpoint_prediction(
            baseline, args.weight_last, args.weight_prior
        ),
        baseline["truths"],
    )
    baseline_endpoint_refit = score(
        exp,
        baseline_endpoint_prediction(
            baseline, args.no_nsr_weight_last, args.no_nsr_weight_prior
        ),
        baseline["truths"],
    )

    rows = []
    for variant in parse_variants(args.variants):
        configure(
            exp, adapter, enabled=True, strength=args.nsr_strength,
            anchor_steps=variant["steps"],
            anchor_strength=variant["strength"],
            weight_last=args.weight_last,
            weight_prior=args.weight_prior,
        )
        corrected = collect(exp, loader, args.eval_seed, args.max_batches)
        raw_metrics = score(exp, corrected["preds"], baseline["truths"])
        dispersion_prediction, endpoint_stats = endpoint_prediction(
            baseline, corrected, gate_checkpoint, 0.0, 0.0,
        )
        dispersion_metrics = score(
            exp, dispersion_prediction, baseline["truths"]
        )
        final_prediction, _ = endpoint_prediction(
            baseline, corrected, gate_checkpoint,
            args.weight_last, args.weight_prior,
        )
        final_metrics = score(exp, final_prediction, baseline["truths"])
        rows.append(
            {
                **variant,
                "raw": raw_metrics,
                "dispersion_restored": dispersion_metrics,
                "endpoint_calibrated": final_metrics,
                "endpoint_stats": endpoint_stats,
                "relative_crps_improvement_vs_baseline": (
                    baseline_metrics["fast_crps"] - final_metrics["fast_crps"]
                ) / baseline_metrics["fast_crps"],
            }
        )
        print(
            f"[sparse-anchor] {variant['name']}: "
            f"raw={raw_metrics['fast_crps']:.6f}, "
            f"D-restored={dispersion_metrics['fast_crps']:.6f}, "
            f"final={final_metrics['fast_crps']:.6f}",
            flush=True,
        )

    result = {
        "protocol": {
            "split": args.split,
            "max_batches": args.max_batches,
            "same_sampling_seed": args.eval_seed,
            "ensemble_group_size": args.minisample,
            "nsr_strength": args.nsr_strength,
            "nsr_active_steps": "19_to_1",
            "weight_last": args.weight_last,
            "weight_prior": args.weight_prior,
            "test_truth_used_for_selection": False,
        },
        "checkpoint": args.ckpt_dir,
        "adapter_path": args.adapter_path,
        "gate_path": args.gate_path,
        "baseline": baseline_metrics,
        "baseline_endpoint_same_coefficients": baseline_endpoint_same,
        "baseline_endpoint_validation_refit": baseline_endpoint_refit,
        "variants": rows,
    }
    out_path = out_dir / f"nsr_sparse_context_anchor_{args.split}.json"
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[sparse-anchor] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
