"""Diagnose and calibrate conditional NSR center/dispersion recovery.

The test set is never used to select a deployable configuration.  Selection
maps are fitted on validation CRPS and then applied unchanged to test.  Extra
truth-aware test selections are reported only as diagnostic ceilings.
"""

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


def element_crps_terms(predictions, truths):
    """Return A, D, and CRPS for each [case, horizon, channel] position."""
    a = (predictions - truths.unsqueeze(-1)).abs().mean(dim=-1)
    ordered = predictions.sort(dim=-1).values
    m = ordered.shape[-1]
    coeff = torch.arange(1, m + 1, dtype=ordered.dtype, device=ordered.device)
    coeff = 2.0 * coeff - float(m) - 1.0
    d = (ordered * coeff).sum(dim=-1) / float(m * m)
    return a, d, a - d


def candidate_prediction(
    baseline, corrected, center_weight, baseline_weight, residual_mode="paired"
):
    base_mean = baseline.mean(dim=-1, keepdim=True)
    corr_mean = corrected.mean(dim=-1, keepdim=True)
    center = base_mean + float(center_weight) * (corr_mean - base_mean)
    base_residual = baseline - base_mean
    corr_residual = corrected - corr_mean
    if residual_mode == "quantile":
        # Ensemble member ids have no probabilistic meaning.  Align the two
        # centered empirical distributions by rank before interpolation so a
        # high baseline quantile cannot cancel a low corrected quantile merely
        # because they happened to share the same Monte-Carlo index.
        base_residual = base_residual.sort(dim=-1).values
        corr_residual = corr_residual.sort(dim=-1).values
    elif residual_mode != "paired":
        raise ValueError(f"unknown residual_mode={residual_mode!r}")
    residual = (
        float(baseline_weight) * base_residual
        + (1.0 - float(baseline_weight)) * corr_residual
    )
    return center + residual


def candidate_terms(baseline, corrected, truths, candidates, residual_mode="paired"):
    rows = []
    for candidate in candidates:
        prediction = candidate_prediction(
            baseline,
            corrected,
            candidate["center_weight"],
            candidate["baseline_residual_weight"],
            residual_mode,
        )
        a, d, crps = element_crps_terms(prediction, truths)
        rows.append({"a": a, "d": d, "crps": crps})
    return {
        key: torch.stack([row[key] for row in rows], dim=0)
        for key in ("a", "d", "crps")
    }


def fit_selection_map(crps_terms, patch_len, by_channel):
    """Fit a [horizon, channel] candidate-index map on validation CRPS."""
    _, _, horizon, channels = crps_terms.shape
    selection = torch.zeros(horizon, channels, dtype=torch.long)
    for start in range(0, horizon, int(patch_len)):
        end = min(horizon, start + int(patch_len))
        if by_channel:
            for channel in range(channels):
                values = crps_terms[:, :, start:end, channel].mean(dim=(1, 2))
                selection[start:end, channel] = int(values.argmin())
        else:
            values = crps_terms[:, :, start:end, :].mean(dim=(1, 2, 3))
            selection[start:end, :] = int(values.argmin())
    return selection


def selected_term_mean(terms, selection):
    # terms: [candidate, case, horizon, channel]
    index = selection.unsqueeze(0).unsqueeze(0).expand(
        1, terms.shape[1], -1, -1
    )
    return float(torch.gather(terms, 0, index).squeeze(0).mean())


def apply_selection(
    baseline, corrected, candidates, selection, residual_mode="paired"
):
    output = torch.empty_like(baseline)
    for candidate_index, candidate in enumerate(candidates):
        mask = selection.eq(candidate_index)
        if not bool(mask.any()):
            continue
        prediction = candidate_prediction(
            baseline,
            corrected,
            candidate["center_weight"],
            candidate["baseline_residual_weight"],
            residual_mode,
        )
        output[:, mask, :] = prediction[:, mask, :]
    return output


def selection_summary(selection, candidates):
    counts = torch.bincount(selection.reshape(-1), minlength=len(candidates))
    rows = []
    total = max(int(counts.sum()), 1)
    for index, count in enumerate(counts.tolist()):
        if count:
            rows.append(
                {
                    **candidates[index],
                    "positions": int(count),
                    "fraction": float(count) / float(total),
                }
            )
    return rows


def truth_aware_ceiling(terms, candidates):
    values, indices = terms["crps"].min(dim=0)
    gather_index = indices.unsqueeze(0)
    a = torch.gather(terms["a"], 0, gather_index).squeeze(0)
    d = torch.gather(terms["d"], 0, gather_index).squeeze(0)
    counts = torch.bincount(indices.reshape(-1), minlength=len(candidates))
    return {
        "crps": float(values.mean()),
        "crps_A": float(a.mean()),
        "crps_D": float(d.mean()),
        "selection_distribution": [
            {
                **candidates[index],
                "positions": int(count),
                "fraction": float(count) / float(max(int(counts.sum()), 1)),
            }
            for index, count in enumerate(counts.tolist())
            if count
        ],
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
    parser.add_argument("--center_grid", default="0.5,0.75,1.0,1.25")
    parser.add_argument(
        "--baseline_weight_grid",
        default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0",
    )
    parser.add_argument("--patch_grid", default="8,16,32,48,96,192")
    parser.add_argument("--cache_path", default="")
    parser.add_argument(
        "--disable_pridge",
        action="store_true",
        help=(
            "Construct the experiment without PRIDGE.  This is required for "
            "legacy baseline checkpoints whose args.json predates the "
            "use_prior_bridge field."
        ),
    )
    parser.add_argument(
        "--residual_mode",
        choices=("paired", "quantile"),
        default="paired",
        help="Interpolate residuals by Monte-Carlo id or by empirical quantile.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_path) if args.cache_path else out_dir / "paired_predictions.pt"

    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.mc_strength = 0.0
    args.fast_val = True
    args.fast_test = True
    if args.disable_pridge:
        # Apply this before experiment construction.  Disabling the component
        # afterwards would leave randomly initialized bridge parameters in a
        # strict checkpoint load and would invalidate the reference result.
        args.use_prior_bridge = False
    exp = make_exp(args)
    adapter = ExposureResponseAdapter(
        exp.dataset.num_features, hidden=args.hidden, max_ratio=args.max_ratio
    ).to(exp.device)
    adapter.load_state_dict(torch.load(args.adapter_path, map_location=exp.device))
    adapter.eval()

    if cache_path.exists():
        paired = torch.load(cache_path, map_location="cpu")
        print(f"[nsr-cond] loaded paired predictions from {cache_path}", flush=True)
    else:
        def configure(enabled):
            set_eval_mode(exp, adapter, enabled, args.strength if enabled else 0.0)
            # chain-only: correct reverse transitions t=19,...,1, but not endpoint t=0.
            exp.exposure_response_active_steps = ",".join(
                str(t) for t in range(1, exp.model.num_timesteps)
            )

        configure(False)
        baseline_val = collect(exp, exp.val_loader, args.eval_seed)
        baseline_test = collect(exp, exp.test_loader, args.eval_seed + 1)
        configure(True)
        corrected_val = collect(exp, exp.val_loader, args.eval_seed)
        corrected_test = collect(exp, exp.test_loader, args.eval_seed + 1)
        paired = {
            "baseline_val": baseline_val["preds"],
            "corrected_val": corrected_val["preds"],
            "truth_val": baseline_val["truths"],
            "baseline_test": baseline_test["preds"],
            "corrected_test": corrected_test["preds"],
            "truth_test": baseline_test["truths"],
        }
        for name in ("anchor", "gx", "trend", "last", "hist_scale"):
            paired[f"{name}_val"] = baseline_val[name]
            paired[f"{name}_test"] = baseline_test[name]
        torch.save(paired, cache_path)
        print(f"[nsr-cond] wrote paired predictions to {cache_path}", flush=True)

    candidates = [
        {"center_weight": center, "baseline_residual_weight": residual}
        for center in [float(v) for v in args.center_grid.split(",") if v.strip()]
        for residual in [
            float(v) for v in args.baseline_weight_grid.split(",") if v.strip()
        ]
    ]
    val_terms = candidate_terms(
        paired["baseline_val"], paired["corrected_val"], paired["truth_val"], candidates,
        residual_mode=args.residual_mode,
    )
    test_terms = candidate_terms(
        paired["baseline_test"], paired["corrected_test"], paired["truth_test"], candidates,
        residual_mode=args.residual_mode,
    )

    baseline_metrics = {
        "validation": score(exp, paired["baseline_val"], paired["truth_val"]),
        "test": score(exp, paired["baseline_test"], paired["truth_test"]),
    }
    variants = []
    horizon = paired["truth_val"].shape[1]
    for by_channel in (False, True):
        for patch_len in [int(v) for v in args.patch_grid.split(",") if v.strip()]:
            patch_len = min(patch_len, horizon)
            selection = fit_selection_map(val_terms["crps"], patch_len, by_channel)
            test_prediction = apply_selection(
                paired["baseline_test"], paired["corrected_test"], candidates, selection,
                residual_mode=args.residual_mode,
            )
            test_metrics = score(exp, test_prediction, paired["truth_test"])
            variants.append(
                {
                    "name": f"{'patch_channel' if by_channel else 'patch'}_{patch_len}",
                    "patch_len": patch_len,
                    "by_channel": by_channel,
                    "validation_fast_crps": selected_term_mean(val_terms["crps"], selection),
                    "test": test_metrics,
                    "relative_crps_improvement": (
                        baseline_metrics["test"]["fast_crps"] - test_metrics["fast_crps"]
                    ) / baseline_metrics["test"]["fast_crps"],
                    "selection": selection_summary(selection, candidates),
                }
            )

    result = {
        "checkpoint": args.ckpt_dir,
        "adapter_path": args.adapter_path,
        "protocol": {
            "strength": args.strength,
            "active_steps": "chain_only_19_to_1",
            "residual_mode": args.residual_mode,
            "pridge_disabled": bool(args.disable_pridge),
            "selection_source": "validation_only",
            "target_relative_improvement": 0.04,
            "target_test_crps": baseline_metrics["test"]["fast_crps"] * 0.96,
        },
        "baseline": baseline_metrics,
        "variants": variants,
        "best_by_validation": min(variants, key=lambda row: row["validation_fast_crps"]),
        "best_test_for_diagnosis_only": min(
            variants, key=lambda row: row["test"]["fast_crps"]
        ),
        "truth_aware_position_ceiling": {
            "validation": truth_aware_ceiling(val_terms, candidates),
            "test": truth_aware_ceiling(test_terms, candidates),
        },
    }
    out_path = out_dir / "nsr_conditional_dispersion.json"
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[nsr-cond] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
