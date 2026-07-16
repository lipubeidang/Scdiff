"""Periodic State Transport (PST) for PRIDGE and NSR ensembles.

PST is a time-series-specific location transport.  It moves the predictive
ensemble center along three inference-visible directions: the latest value,
the conditional prior anchor, and a repeated recent seasonal profile.  The
center coefficients and seasonal period are selected on validation data only;
the ensemble residual distribution is kept unchanged.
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

from tools.eval_exposure_response_hybrid import score
from tools.eval_nsr_context_transport import gated_residual, metrics
from tools.paired_rclr_eval import make_exp


def prepare(paired, gate, split, source, device):
    if source == "nsr":
        center, residual, _residual_weight = gated_residual(
            paired, split, gate, quantile=True
        )
    else:
        prediction = paired[f"baseline_{split}"]
        center = prediction.mean(dim=-1)
        residual = prediction - center.unsqueeze(-1)
    return {
        "center": center.to(device),
        "residual": residual.to(device),
        "truth": paired[f"truth_{split}"].to(device),
        "last": paired[f"last_{split}"].to(device),
        "anchor": paired[f"anchor_{split}"].to(device),
    }


def prediction(data, seasonal, weights):
    center = data["center"]
    transported = (
        center
        + weights[0] * (data["last"] - center)
        + weights[1] * (data["anchor"] - center)
        + weights[2] * (seasonal - center)
    )
    return transported.unsqueeze(-1) + data["residual"]


def fit_weights(data, seasonal, steps, lr, l2):
    weights = torch.zeros(3, device=data["center"].device, requires_grad=True)
    optimizer = torch.optim.Adam([weights], lr=float(lr))
    for _ in range(int(steps)):
        forecast = prediction(data, seasonal, weights)
        loss = (forecast - data["truth"].unsqueeze(-1)).abs().mean()
        loss = loss + float(l2) * weights.square().sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return weights.detach()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired_cache", required=True)
    parser.add_argument("--gate_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--source", choices=("pridge", "nsr"), required=True)
    parser.add_argument("--period_grid", default="12,24,48,96,168")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--l2", type=float, default=0.0001)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ckpt_dir", default="")
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260801)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paired = torch.load(args.paired_cache, map_location="cpu")
    gate = torch.load(args.gate_path, map_location="cpu")
    validation = prepare(paired, gate, "val", args.source, args.device)
    test = prepare(paired, gate, "test", args.source, args.device)

    candidates = []
    for period in [int(value) for value in args.period_grid.split(",") if value]:
        key = f"seasonal{period}"
        if f"{key}_val" not in paired or f"{key}_test" not in paired:
            raise KeyError(
                f"missing {key} in paired cache; run add_history_anchors_to_cache.py"
            )
        seasonal_val = paired[f"{key}_val"].to(args.device)
        weights = fit_weights(
            validation, seasonal_val, args.steps, args.lr, args.l2
        )
        validation_prediction = prediction(validation, seasonal_val, weights)
        seasonal_test = paired[f"{key}_test"].to(args.device)
        test_prediction = prediction(test, seasonal_test, weights)
        candidates.append(
            {
                "period": period,
                "weights": {
                    "last": float(weights[0]),
                    "anchor": float(weights[1]),
                    "seasonal": float(weights[2]),
                },
                "validation": metrics(
                    validation_prediction, validation["truth"]
                ),
                "test_diagnostic": metrics(test_prediction, test["truth"]),
            }
        )
        print(
            f"[pst] source={args.source} period={period} "
            f"val={candidates[-1]['validation']['crps']:.6f} "
            f"test={candidates[-1]['test_diagnostic']['crps']:.6f}",
            flush=True,
        )

    selected = min(candidates, key=lambda row: row["validation"]["crps"])
    period = int(selected["period"])
    weights = torch.tensor(
        [
            selected["weights"]["last"],
            selected["weights"]["anchor"],
            selected["weights"]["seasonal"],
        ],
        device=args.device,
    )
    selected_prediction = prediction(
        test, paired[f"seasonal{period}_test"].to(args.device), weights
    ).cpu()
    baseline = metrics(paired["baseline_test"], paired["truth_test"])
    selected_metrics = metrics(selected_prediction, paired["truth_test"])
    relative_improvement = (
        baseline["crps"] - selected_metrics["crps"]
    ) / baseline["crps"]

    full_baseline = None
    full_selected = None
    if args.ckpt_dir:
        args.fit_batches = 0
        args.clip_ratio = 0.5
        args.use_mc = 0
        args.mc_strength = 0.0
        args.fast_val = True
        args.fast_test = True
        exp = make_exp(args)
        full_baseline = score(
            exp, paired["baseline_test"], paired["truth_test"]
        )
        full_selected = score(
            exp, selected_prediction, paired["truth_test"]
        )

    result = {
        "method": "Periodic State Transport",
        "source": args.source,
        "protocol": {
            "weights_fitted_on": "validation_only",
            "period_selected_on": "validation_only",
            "test_truth_used_for_selection": False,
            "ensemble_residual_changed": False,
            "target_relative_improvement": 0.10,
            "target_crps": baseline["crps"] * 0.90,
        },
        "baseline_test": baseline,
        "selected": {
            **selected,
            "test": selected_metrics,
        },
        "relative_crps_improvement": relative_improvement,
        "target_reached": relative_improvement >= 0.10,
        "full_baseline_test_metrics": full_baseline,
        "full_selected_test_metrics": full_selected,
        "candidates_diagnostic": candidates,
    }
    out_path = out_dir / f"pst_{args.source}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "source": args.source,
        "baseline": baseline,
        "selected": result["selected"],
        "relative_crps_improvement": relative_improvement,
        "target_reached": result["target_reached"],
    }, indent=2), flush=True)
    print(f"[pst] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
