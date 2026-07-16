"""Combine complementary NSR center corrections with Baseline residuals."""

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.eval_nsr_mixture_dispersion import empirical_d


def candidate_terms(baseline, truth_nsr, response_nsr, truths, wt, wr):
    base_mean = baseline.mean(dim=-1, keepdim=True)
    truth_mean = truth_nsr.mean(dim=-1, keepdim=True)
    response_mean = response_nsr.mean(dim=-1, keepdim=True)
    center = (
        base_mean
        + float(wt) * (truth_mean - base_mean)
        + float(wr) * (response_mean - base_mean)
    )
    prediction = center + baseline - base_mean
    a = (prediction - truths.unsqueeze(-1)).abs().mean(dim=-1)
    d = empirical_d(prediction)
    return a, d, a - d, center.squeeze(-1)


def fit_selection(terms, patch_len, by_channel):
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


def summary(selection, candidates):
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
    parser.add_argument("--truth_cache", required=True)
    parser.add_argument("--response_cache", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--truth_weight_grid", default="-0.5,-0.25,0,0.25,0.5,0.75,1,1.25,1.5")
    parser.add_argument("--response_weight_grid", default="0,0.25,0.5,0.75,1,1.25,1.5")
    parser.add_argument("--patch_grid", default="8,16,32,48,96,192")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    truth_data = torch.load(args.truth_cache, map_location="cpu")
    response_data = torch.load(args.response_cache, map_location="cpu")
    candidates = [
        {"truth_weight": wt, "response_weight": wr}
        for wt in [float(v) for v in args.truth_weight_grid.split(",") if v.strip()]
        for wr in [float(v) for v in args.response_weight_grid.split(",") if v.strip()]
    ]
    split_terms = {}
    for split in ("val", "test"):
        baseline = truth_data[f"baseline_{split}"]
        if not torch.equal(baseline, response_data[f"baseline_{split}"]):
            raise RuntimeError(f"paired baseline mismatch on {split}")
        rows = [
            candidate_terms(
                baseline,
                truth_data[f"corrected_{split}"],
                response_data[f"corrected_{split}"],
                truth_data[f"truth_{split}"],
                candidate["truth_weight"],
                candidate["response_weight"],
            )
            for candidate in candidates
        ]
        split_terms[split] = {
            key: torch.stack([row[index] for row in rows], dim=0)
            for index, key in enumerate(("a", "d", "crps", "center"))
        }

    baseline = truth_data["baseline_test"]
    truths = truth_data["truth_test"]
    baseline_a = float((baseline - truths.unsqueeze(-1)).abs().mean())
    baseline_d = float(empirical_d(baseline).mean())
    baseline_crps = baseline_a - baseline_d
    variants = []
    horizon = truths.shape[1]
    for by_channel in (False, True):
        for patch_len in [int(v) for v in args.patch_grid.split(",") if v.strip()]:
            patch_len = min(patch_len, horizon)
            selection = fit_selection(split_terms["val"]["crps"], patch_len, by_channel)
            center_index = selection.unsqueeze(0).unsqueeze(0).expand(
                1, truths.shape[0], -1, -1
            )
            center = torch.gather(
                split_terms["test"]["center"], 0, center_index
            ).squeeze(0)
            test_a = selected_mean(split_terms["test"]["a"], selection)
            test_d = selected_mean(split_terms["test"]["d"], selection)
            test_crps = test_a - test_d
            variants.append(
                {
                    "name": f"{'patch_channel' if by_channel else 'patch'}_{patch_len}",
                    "validation_crps": selected_mean(
                        split_terms["val"]["crps"], selection
                    ),
                    "test": {
                        "crps": test_crps,
                        "crps_A": test_a,
                        "crps_D": test_d,
                        "center_mae": float((center - truths).abs().mean()),
                        "center_rmse": float((center - truths).square().mean().sqrt()),
                    },
                    "relative_crps_improvement": (baseline_crps - test_crps) / baseline_crps,
                    "selection": summary(selection, candidates),
                }
            )

    result = {
        "baseline": {"crps": baseline_crps, "crps_A": baseline_a, "crps_D": baseline_d},
        "target_test_crps": baseline_crps * 0.96,
        "variants": variants,
        "best_by_validation": min(variants, key=lambda row: row["validation_crps"]),
        "best_test_for_diagnosis_only": min(variants, key=lambda row: row["test"]["crps"]),
    }
    out_path = out_dir / "nsr_dual_center.json"
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[nsr-dual] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
