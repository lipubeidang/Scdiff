"""Evaluate a weighted mixture of narrow NSR and broad Baseline residuals."""

import argparse
import json
from pathlib import Path

import torch


def empirical_d(predictions):
    ordered = predictions.sort(dim=-1).values
    m = ordered.shape[-1]
    coeff = torch.arange(1, m + 1, dtype=ordered.dtype)
    coeff = 2.0 * coeff - float(m) - 1.0
    return (ordered * coeff).sum(dim=-1) / float(m * m)


def cross_absolute_distance(left, right):
    """Return E|left-right| without materializing the M by M distance matrix."""
    shape = left.shape[:-1]
    m = left.shape[-1]
    x = left.reshape(-1, m)
    y = right.reshape(-1, m).sort(dim=-1).values
    prefix = torch.cat(
        [torch.zeros(y.shape[0], 1, dtype=y.dtype), y.cumsum(dim=-1)], dim=-1
    )
    index = torch.searchsorted(y, x).clamp(0, m)
    left_sum = torch.gather(prefix, 1, index)
    total = prefix[:, -1:].expand_as(x)
    right_sum = total - left_sum
    distance = (
        index.to(x.dtype) * x
        - left_sum
        + right_sum
        - (float(m) - index.to(x.dtype)) * x
    )
    return (distance.mean(dim=-1) / float(m)).reshape(shape)


def residual_dispersion(baseline, corrected):
    base_residual = baseline - baseline.mean(dim=-1, keepdim=True)
    corr_residual = corrected - corrected.mean(dim=-1, keepdim=True)
    return {
        "narrow": empirical_d(corr_residual),
        "broad": empirical_d(base_residual),
        "cross": cross_absolute_distance(corr_residual, base_residual),
    }


def mixture_terms(
    baseline, corrected, truths, center_weight, broad_weight, dispersion
):
    base_mean = baseline.mean(dim=-1, keepdim=True)
    corr_mean = corrected.mean(dim=-1, keepdim=True)
    center = base_mean + float(center_weight) * (corr_mean - base_mean)
    narrow = center + corrected - corr_mean
    broad = center + baseline - base_mean
    p = float(broad_weight)
    a_narrow = (narrow - truths.unsqueeze(-1)).abs().mean(dim=-1)
    a_broad = (broad - truths.unsqueeze(-1)).abs().mean(dim=-1)
    a = (1.0 - p) * a_narrow + p * a_broad

    d = (
        (1.0 - p) ** 2 * dispersion["narrow"]
        + p**2 * dispersion["broad"]
        + p * (1.0 - p) * dispersion["cross"]
    )
    return a, d, a - d


def fit_selection(terms, patch_len, by_channel):
    # terms: [candidate, case, horizon, channel]
    _, _, horizon, channels = terms.shape
    selection = torch.zeros(horizon, channels, dtype=torch.long)
    for start in range(0, horizon, int(patch_len)):
        end = min(horizon, start + int(patch_len))
        if by_channel:
            for channel in range(channels):
                values = terms[:, :, start:end, channel].mean(dim=(1, 2))
                selection[start:end, channel] = int(values.argmin())
        else:
            values = terms[:, :, start:end, :].mean(dim=(1, 2, 3))
            selection[start:end, :] = int(values.argmin())
    return selection


def selected_mean(terms, selection):
    index = selection.unsqueeze(0).unsqueeze(0).expand(1, terms.shape[1], -1, -1)
    return float(torch.gather(terms, 0, index).squeeze(0).mean())


def summarize_selection(selection, candidates):
    counts = torch.bincount(selection.reshape(-1), minlength=len(candidates))
    total = max(int(counts.sum()), 1)
    return [
        {
            **candidates[index],
            "positions": int(count),
            "fraction": float(count) / float(total),
        }
        for index, count in enumerate(counts.tolist())
        if count
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired_cache", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--center_grid", default="0.5,0.75,1,1.25")
    parser.add_argument(
        "--broad_weight_grid",
        default="0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,1",
    )
    parser.add_argument("--patch_grid", default="8,16,32,48,96,192")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paired = torch.load(args.paired_cache, map_location="cpu")
    candidates = [
        {"center_weight": center, "broad_mixture_weight": broad}
        for center in [float(v) for v in args.center_grid.split(",") if v.strip()]
        for broad in [float(v) for v in args.broad_weight_grid.split(",") if v.strip()]
    ]

    split_terms = {}
    for split in ("val", "test"):
        dispersion = residual_dispersion(
            paired[f"baseline_{split}"], paired[f"corrected_{split}"]
        )
        rows = [
            mixture_terms(
                paired[f"baseline_{split}"],
                paired[f"corrected_{split}"],
                paired[f"truth_{split}"],
                candidate["center_weight"],
                candidate["broad_mixture_weight"],
                dispersion,
            )
            for candidate in candidates
        ]
        split_terms[split] = {
            key: torch.stack([row[index] for row in rows], dim=0)
            for index, key in enumerate(("a", "d", "crps"))
        }

    baseline_crps = float(
        (
            (paired["baseline_test"] - paired["truth_test"].unsqueeze(-1))
            .abs()
            .mean(dim=-1)
            - empirical_d(paired["baseline_test"])
        ).mean()
    )
    variants = []
    horizon = paired["truth_val"].shape[1]
    for by_channel in (False, True):
        for patch_len in [int(v) for v in args.patch_grid.split(",") if v.strip()]:
            patch_len = min(patch_len, horizon)
            selection = fit_selection(
                split_terms["val"]["crps"], patch_len, by_channel
            )
            test_a = selected_mean(split_terms["test"]["a"], selection)
            test_d = selected_mean(split_terms["test"]["d"], selection)
            test_crps = selected_mean(split_terms["test"]["crps"], selection)
            variants.append(
                {
                    "name": f"{'patch_channel' if by_channel else 'patch'}_{patch_len}",
                    "validation_crps": selected_mean(
                        split_terms["val"]["crps"], selection
                    ),
                    "test": {"crps": test_crps, "crps_A": test_a, "crps_D": test_d},
                    "relative_crps_improvement": (
                        baseline_crps - test_crps
                    ) / baseline_crps,
                    "selection": summarize_selection(selection, candidates),
                }
            )

    test_values, test_indices = split_terms["test"]["crps"].min(dim=0)
    result = {
        "baseline_test_crps": baseline_crps,
        "target_test_crps": baseline_crps * 0.96,
        "variants": variants,
        "best_by_validation": min(variants, key=lambda row: row["validation_crps"]),
        "best_test_for_diagnosis_only": min(
            variants, key=lambda row: row["test"]["crps"]
        ),
        "truth_aware_position_ceiling": float(test_values.mean()),
        "truth_aware_selection": summarize_selection(test_indices, candidates),
    }
    out_path = out_dir / "nsr_mixture_dispersion.json"
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[nsr-mixture] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
