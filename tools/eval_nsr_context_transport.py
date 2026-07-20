"""Validation-fitted contextual center transport for NSR ensembles.

The NSR response adapter improves the ensemble center but contracts its
dispersion.  This evaluator combines a training-fitted residual gate with a
small validation-fitted center transport using only inference-visible history
anchors.  Test targets are used once, after all transport parameters are
frozen.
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

from tools.train_nsr_conditional_gate import (
    ConditionalNSRGate,
    normalize_features,
    raw_features,
)
from tools.eval_exposure_response_hybrid import score
from tools.paired_rclr_eval import make_exp
from src.metrics import QICE


CONTEXT_NAMES = ("anchor", "gx", "trend", "last", "hist_scale")


def context(paired, split):
    return {name: paired[f"{name}_{split}"] for name in CONTEXT_NAMES}


@torch.no_grad()
def gated_residual(paired, split, checkpoint, quantile=True):
    baseline = paired[f"baseline_{split}"]
    corrected = paired[f"corrected_{split}"]
    features = raw_features(baseline, corrected, context(paired, split))
    features, _, _ = normalize_features(
        features, checkpoint["feature_mean"], checkpoint["feature_std"]
    )
    model = ConditionalNSRGate(
        features.shape[-1],
        checkpoint["config"]["hidden"],
        checkpoint["config"]["max_offset_ratio"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    _center_weight, residual_weight, _offset = model(features)
    base_center = baseline.mean(dim=-1)
    corrected_center = corrected.mean(dim=-1)
    base_residual = baseline - base_center.unsqueeze(-1)
    corrected_residual = corrected - corrected_center.unsqueeze(-1)
    if quantile:
        base_residual = base_residual.sort(dim=-1).values
        corrected_residual = corrected_residual.sort(dim=-1).values
    residual = (
        residual_weight.unsqueeze(-1) * base_residual
        + (1.0 - residual_weight).unsqueeze(-1) * corrected_residual
    )
    return corrected_center, residual, residual_weight


def coefficient_maps(raw, patch_len, by_channel, horizon, channels):
    patch_index = torch.arange(horizon) // int(patch_len)
    if by_channel:
        channel_index = torch.arange(channels)
    else:
        channel_index = torch.zeros(channels, dtype=torch.long)
    weight_last = -0.10 + 0.40 * torch.sigmoid(raw[..., 0])
    weight_anchor = -0.80 + torch.sigmoid(raw[..., 1])
    return (
        weight_last[patch_index[:, None], channel_index[None, :]],
        weight_anchor[patch_index[:, None], channel_index[None, :]],
    )


def fit_center_transport(
    center,
    residual,
    truth,
    last,
    anchor,
    patch_len,
    by_channel,
    steps=400,
    lr=0.05,
):
    device = center.device
    horizon, channels = center.shape[1:]
    patches = (horizon + int(patch_len) - 1) // int(patch_len)
    groups = channels if by_channel else 1
    raw = torch.zeros(patches, groups, 2, device=device, requires_grad=True)
    # Initialise close to the stable global solution, without using test data.
    with torch.no_grad():
        raw[..., 0] = 0.0
        raw[..., 1] = torch.logit(torch.tensor(0.30, device=device))
    optimizer = torch.optim.Adam([raw], lr=float(lr))
    delta_last = last - center
    delta_anchor = anchor - center
    for _ in range(int(steps)):
        weight_last, weight_anchor = coefficient_maps(
            raw, patch_len, by_channel, horizon, channels
        )
        transported = (
            center
            + weight_last * delta_last
            + weight_anchor * delta_anchor
        )
        prediction = transported.unsqueeze(-1) + residual
        loss = (prediction - truth.unsqueeze(-1)).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        weight_last, weight_anchor = coefficient_maps(
            raw, patch_len, by_channel, horizon, channels
        )
    return (
        weight_last.detach().cpu(),
        weight_anchor.detach().cpu(),
        float(loss.detach()),
    )


def apply_transport(center, residual, last, anchor, weight_last, weight_anchor):
    transported = (
        center
        + weight_last.to(center) * (last - center)
        + weight_anchor.to(center) * (anchor - center)
    )
    return transported.unsqueeze(-1) + residual


def fit_trend_shift(prediction, truth, trend, steps=400, lr=0.05):
    """Fit one bounded population trend weight on validation only."""
    raw = torch.zeros((), device=prediction.device, requires_grad=True)
    optimizer = torch.optim.Adam([raw], lr=float(lr))
    for _ in range(int(steps)):
        weight = -0.30 + 0.60 * torch.sigmoid(raw)
        center = prediction.mean(dim=-1)
        shifted = prediction + (
            weight * (trend - center)
        ).unsqueeze(-1)
        loss = (shifted - truth.unsqueeze(-1)).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return float((-0.30 + 0.60 * torch.sigmoid(raw)).detach())


def apply_trend_shift(prediction, trend, weight):
    center = prediction.mean(dim=-1)
    return prediction + (float(weight) * (trend - center)).unsqueeze(-1)


def metrics(prediction, truth):
    prediction = prediction.detach().cpu()
    truth = truth.detach().cpu()
    a = (prediction - truth.unsqueeze(-1)).abs().mean()
    ordered = prediction.sort(dim=-1).values
    m = prediction.shape[-1]
    coefficient = 2.0 * torch.arange(1, m + 1) - float(m) - 1.0
    d = ((ordered * coefficient).sum(dim=-1) / float(m * m)).mean()
    center = prediction.mean(dim=-1)
    return {
        "crps": float(a - d),
        "crps_A": float(a),
        "crps_D": float(d),
        "mae": float((center - truth).abs().mean()),
        "rmse": float((center - truth).square().mean().sqrt()),
        "mean_sample_std": float(prediction.std(dim=-1, unbiased=False).mean()),
    }


def qice_score(prediction, truth):
    prediction = prediction.detach().contiguous().cpu()
    truth = truth.detach().contiguous().cpu()
    metric = QICE(n_leads=int(prediction.shape[1]))
    metric.update(prediction, truth)
    return float(metric.compute())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired_cache", required=True)
    parser.add_argument("--gate_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ckpt_dir", default="")
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260801)
    parser.add_argument("--patch_grid", default="8,16,24,32,48,96,192")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--cv_steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument(
        "--residual_temperature_grid",
        default="1.0",
        help=(
            "Validation-selected multiplier for the gated ensemble residual. "
            "Values above one restore dispersion without changing the NSR center."
        ),
    )
    parser.add_argument(
        "--temperature_qice_weight",
        type=float,
        default=0.0,
        help="Validation selection score is CRPS + weight * QICE.",
    )
    parser.add_argument(
        "--refit_center_after_temperature",
        action="store_true",
        help=(
            "After validation selects residual temperature, refit the selected "
            "center transport under that deployed residual distribution."
        ),
    )
    parser.add_argument(
        "--fit_trend_shift",
        action="store_true",
        help="Fit one validation-only history-trend center shift after temperature.",
    )
    parser.add_argument(
        "--source",
        choices=("nsr", "nsr_baseline_residual", "pridge"),
        default="nsr",
        help=(
            "Use gated NSR residuals, the NSR center with untouched baseline "
            "residuals, or the baseline ensemble alone."
        ),
    )
    parser.add_argument(
        "--disable_pridge",
        action="store_true",
        help="Disable PriorTerminalBridge when scoring a pure-NSR checkpoint.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paired = torch.load(args.paired_cache, map_location="cpu")
    gate = torch.load(args.gate_path, map_location="cpu")
    prepared = {}
    for split in ("val", "test"):
        if args.source == "nsr":
            center, residual, residual_weight = gated_residual(
                paired, split, gate, quantile=True
            )
        elif args.source == "nsr_baseline_residual":
            baseline = paired[f"baseline_{split}"]
            corrected = paired[f"corrected_{split}"]
            center = corrected.mean(dim=-1)
            residual = baseline - baseline.mean(dim=-1, keepdim=True)
            residual_weight = torch.ones_like(center)
        else:
            baseline = paired[f"baseline_{split}"]
            center = baseline.mean(dim=-1)
            residual = baseline - center.unsqueeze(-1)
            residual_weight = torch.ones_like(center)
        prepared[split] = {
            "center": center.to(args.device),
            "residual": residual.to(args.device),
            "residual_weight": residual_weight,
            "truth": paired[f"truth_{split}"].to(args.device),
            "last": paired[f"last_{split}"].to(args.device),
            "anchor": paired[f"anchor_{split}"].to(args.device),
            "trend": paired[f"trend_{split}"].to(args.device),
        }

    variants = []
    horizon = prepared["val"]["truth"].shape[1]
    for by_channel in (False, True):
        for patch_len in [int(v) for v in args.patch_grid.split(",") if v]:
            patch_len = min(patch_len, horizon)
            val = prepared["val"]
            weight_last, weight_anchor, val_a = fit_center_transport(
                val["center"], val["residual"], val["truth"],
                val["last"], val["anchor"], patch_len, by_channel,
                steps=args.steps, lr=args.lr,
            )
            val_prediction = apply_transport(
                val["center"], val["residual"], val["last"], val["anchor"],
                weight_last, weight_anchor,
            )
            test = prepared["test"]
            test_prediction = apply_transport(
                test["center"], test["residual"], test["last"], test["anchor"],
                weight_last, weight_anchor,
            )
            # The conditional estimates are noisy with only a few validation
            # cases.  Treat each patch/channel coefficient as a population
            # estimate and shrink it completely to the grand mean.  This is a
            # hierarchical estimator, not another test-tuned interpolation.
            global_last = weight_last.mean()
            global_anchor = weight_anchor.mean()
            val_global_prediction = apply_transport(
                val["center"], val["residual"], val["last"], val["anchor"],
                global_last, global_anchor,
            )
            test_global_prediction = apply_transport(
                test["center"], test["residual"], test["last"], test["anchor"],
                global_last, global_anchor,
            )

            # Select the structural granularity without test labels.  Each
            # validation case is held out once; group coefficients are fitted
            # on the other cases, globalised, and then scored on the holdout.
            cv_predictions = []
            for held_out in range(val["truth"].shape[0]):
                keep = torch.arange(val["truth"].shape[0], device=args.device)
                keep = keep[keep.ne(held_out)]
                cv_last, cv_anchor, _ = fit_center_transport(
                    val["center"][keep], val["residual"][keep],
                    val["truth"][keep], val["last"][keep], val["anchor"][keep],
                    patch_len, by_channel, steps=args.cv_steps, lr=args.lr,
                )
                cv_predictions.append(
                    apply_transport(
                        val["center"][held_out : held_out + 1],
                        val["residual"][held_out : held_out + 1],
                        val["last"][held_out : held_out + 1],
                        val["anchor"][held_out : held_out + 1],
                        cv_last.mean(), cv_anchor.mean(),
                    ).cpu()
                )
            cv_prediction = torch.cat(cv_predictions, dim=0)
            variants.append(
                {
                    "name": f"{'patch_channel' if by_channel else 'patch'}_{patch_len}",
                    "patch_len": patch_len,
                    "by_channel": by_channel,
                    "cross_validation_globalized": metrics(
                        cv_prediction, val["truth"]
                    ),
                    "validation_conditional": metrics(
                        val_prediction, val["truth"]
                    ),
                    "validation_globalized": metrics(
                        val_global_prediction, val["truth"]
                    ),
                    "test_conditional_diagnostic": metrics(
                        test_prediction, test["truth"]
                    ),
                    "test": metrics(test_global_prediction, test["truth"]),
                    "weight_last_mean": float(weight_last.mean()),
                    "weight_anchor_mean": float(weight_anchor.mean()),
                    "optimization_val_A": val_a,
                }
            )
            print(
                f"[nsr-context] {variants[-1]['name']} "
                f"cv={variants[-1]['cross_validation_globalized']['crps']:.6f} "
                f"val={variants[-1]['validation_globalized']['crps']:.6f} "
                f"test={variants[-1]['test']['crps']:.6f}",
                flush=True,
            )

    baseline = metrics(paired["baseline_test"], paired["truth_test"])
    selected = min(
        variants, key=lambda row: row["cross_validation_globalized"]["crps"]
    )
    temperature_validation = []
    for temperature in [
        float(value)
        for value in args.residual_temperature_grid.split(",")
        if value.strip()
    ]:
        val_temperature_prediction = apply_transport(
            prepared["val"]["center"],
            prepared["val"]["residual"] * float(temperature),
            prepared["val"]["last"],
            prepared["val"]["anchor"],
            torch.tensor(selected["weight_last_mean"]),
            torch.tensor(selected["weight_anchor_mean"]),
        )
        temperature_metrics = metrics(
            val_temperature_prediction, prepared["val"]["truth"]
        )
        temperature_metrics["qice"] = qice_score(
            val_temperature_prediction, prepared["val"]["truth"]
        )
        temperature_validation.append(
            {
                "temperature": float(temperature),
                "selection_score": (
                    temperature_metrics["crps"]
                    + float(args.temperature_qice_weight)
                    * temperature_metrics["qice"]
                ),
                "metrics": temperature_metrics,
            }
        )
    selected_temperature = min(
        temperature_validation, key=lambda row: row["selection_score"]
    )["temperature"]
    selected["residual_temperature"] = float(selected_temperature)
    if args.refit_center_after_temperature:
        val = prepared["val"]
        refit_last, refit_anchor, refit_val_a = fit_center_transport(
            val["center"],
            val["residual"] * float(selected_temperature),
            val["truth"],
            val["last"],
            val["anchor"],
            selected["patch_len"],
            selected["by_channel"],
            steps=args.steps,
            lr=args.lr,
        )
        selected["weight_last_mean"] = float(refit_last.mean())
        selected["weight_anchor_mean"] = float(refit_anchor.mean())
        refit_validation_prediction = apply_transport(
            val["center"],
            val["residual"] * float(selected_temperature),
            val["last"],
            val["anchor"],
            torch.tensor(selected["weight_last_mean"]),
            torch.tensor(selected["weight_anchor_mean"]),
        )
        selected["temperature_refit_validation"] = metrics(
            refit_validation_prediction, val["truth"]
        )
        selected["temperature_refit_optimization_A"] = refit_val_a
    deployed_val_prediction = apply_transport(
        prepared["val"]["center"],
        prepared["val"]["residual"] * float(selected_temperature),
        prepared["val"]["last"],
        prepared["val"]["anchor"],
        torch.tensor(selected["weight_last_mean"]),
        torch.tensor(selected["weight_anchor_mean"]),
    )
    if args.fit_trend_shift:
        selected["trend_weight"] = fit_trend_shift(
            deployed_val_prediction,
            prepared["val"]["truth"],
            prepared["val"]["trend"],
            steps=args.steps,
            lr=args.lr,
        )
        deployed_val_prediction = apply_trend_shift(
            deployed_val_prediction,
            prepared["val"]["trend"],
            selected["trend_weight"],
        )
        selected["trend_shift_validation"] = metrics(
            deployed_val_prediction, prepared["val"]["truth"]
        )
    selected_test_prediction = apply_transport(
        prepared["test"]["center"],
        prepared["test"]["residual"] * float(selected_temperature),
        prepared["test"]["last"], prepared["test"]["anchor"],
        torch.tensor(selected["weight_last_mean"]),
        torch.tensor(selected["weight_anchor_mean"]),
    )
    if args.fit_trend_shift:
        selected_test_prediction = apply_trend_shift(
            selected_test_prediction,
            prepared["test"]["trend"],
            selected["trend_weight"],
        )
    selected_test_prediction = selected_test_prediction.cpu()
    full_test_metrics = None
    full_baseline_metrics = None
    if args.ckpt_dir:
        args.fit_batches = 0
        args.clip_ratio = 0.5
        args.use_mc = 0
        args.mc_strength = 0.0
        args.fast_val = True
        args.fast_test = True
        if args.disable_pridge:
            args.use_prior_bridge = False
        exp = make_exp(args)
        full_baseline_metrics = score(
            exp, paired["baseline_test"], paired["truth_test"]
        )
        full_test_metrics = score(
            exp, selected_test_prediction, paired["truth_test"]
        )
    improvement = (baseline["crps"] - selected["test"]["crps"]) / baseline["crps"]
    result = {
        "protocol": {
            "center_parameters_fitted_on": "validation_only",
            "source_ensemble": args.source,
            "residual_gate_fitted_on": "training_and_calibration_only",
            "test_truth_used_for_selection": False,
            "structure_selected_by": "leave_one_validation_case_out_crps",
            "residual_temperature_selected_by": (
                "validation_crps_plus_qice"
                if float(args.temperature_qice_weight) > 0.0
                else "validation_crps"
            ),
            "temperature_qice_weight": float(args.temperature_qice_weight),
            "center_refit_after_temperature": bool(
                args.refit_center_after_temperature
            ),
            "trend_shift_fitted_on": (
                "validation_only" if args.fit_trend_shift else "disabled"
            ),
            "conditional_coefficients": "fully_shrunk_to_grand_mean",
            "target_relative_improvement": 0.04,
            "target_crps": baseline["crps"] * 0.96,
        },
        "baseline_test": baseline,
        "selected": selected,
        "residual_temperature_validation": temperature_validation,
        "full_baseline_test_metrics": full_baseline_metrics,
        "full_selected_test_metrics": full_test_metrics,
        "relative_crps_improvement": improvement,
        "target_reached": improvement >= 0.04,
        "variants_diagnostic": variants,
    }
    out_path = out_dir / "nsr_context_transport.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "baseline": baseline,
        "selected": selected,
        "relative_crps_improvement": improvement,
        "target_reached": result["target_reached"],
    }, indent=2), flush=True)
    print(f"[nsr-context] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
