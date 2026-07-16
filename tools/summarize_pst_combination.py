"""Build the fixed-protocol PRIDGE/NSR/PST comparison table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--pridge_pst", required=True)
    parser.add_argument("--nsr", required=True)
    parser.add_argument("--nsr_pst", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    raw = load(args.raw)["metrics"]
    pridge_pst = load(args.pridge_pst)
    nsr = load(args.nsr)
    nsr_pst = load(args.nsr_pst)
    methods = {
        "raw_nsdiff": {
            "crps": raw["CRPS"],
            "A": raw["A_accuracy"],
            "D": raw["half_D"],
            "mae": raw["ensemble_mean_MAE"],
            "std": raw["mean_sample_std"],
        },
        "pridge": {
            "crps": pridge_pst["full_baseline_test_metrics"]["fast_crps"],
            "A": pridge_pst["full_baseline_test_metrics"]["crps_A"],
            "D": pridge_pst["full_baseline_test_metrics"]["crps_D"],
            "mae": pridge_pst["full_baseline_test_metrics"]["mae"],
            "std": pridge_pst["full_baseline_test_metrics"]["mean_sample_std"],
            "qice": pridge_pst["full_baseline_test_metrics"]["qice"],
        },
        "pridge_pst": {
            "crps": pridge_pst["full_selected_test_metrics"]["fast_crps"],
            "A": pridge_pst["full_selected_test_metrics"]["crps_A"],
            "D": pridge_pst["full_selected_test_metrics"]["crps_D"],
            "mae": pridge_pst["full_selected_test_metrics"]["mae"],
            "std": pridge_pst["full_selected_test_metrics"]["mean_sample_std"],
            "qice": pridge_pst["full_selected_test_metrics"]["qice"],
        },
        "pridge_nsr": {
            "crps": nsr["full_selected_test_metrics"]["fast_crps"],
            "A": nsr["full_selected_test_metrics"]["crps_A"],
            "D": nsr["full_selected_test_metrics"]["crps_D"],
            "mae": nsr["full_selected_test_metrics"]["mae"],
            "std": nsr["full_selected_test_metrics"]["mean_sample_std"],
            "qice": nsr["full_selected_test_metrics"]["qice"],
        },
        "pridge_nsr_pst": {
            "crps": nsr_pst["full_selected_test_metrics"]["fast_crps"],
            "A": nsr_pst["full_selected_test_metrics"]["crps_A"],
            "D": nsr_pst["full_selected_test_metrics"]["crps_D"],
            "mae": nsr_pst["full_selected_test_metrics"]["mae"],
            "std": nsr_pst["full_selected_test_metrics"]["mean_sample_std"],
            "qice": nsr_pst["full_selected_test_metrics"]["qice"],
        },
    }
    raw_crps = methods["raw_nsdiff"]["crps"]
    pridge_crps = methods["pridge"]["crps"]
    for row in methods.values():
        row["relative_improvement_vs_raw"] = (raw_crps - row["crps"]) / raw_crps
        row["relative_improvement_vs_pridge"] = (
            pridge_crps - row["crps"]
        ) / pridge_crps

    result = {
        "protocol": {
            "dataset": "ETTh1",
            "test_windows": 8,
            "ensemble_samples": 100,
            "eval_seed": 20260802,
            "period_selected_on_validation": True,
            "test_truth_used_for_selection": False,
            "target_combined_improvement": 0.10,
        },
        "pst_selected_period": nsr_pst["selected"]["period"],
        "pst_weights": nsr_pst["selected"]["weights"],
        "methods": methods,
        "target_reached_vs_raw": (
            methods["pridge_nsr_pst"]["relative_improvement_vs_raw"] >= 0.10
        ),
        "target_reached_vs_pridge": (
            methods["pridge_nsr_pst"]["relative_improvement_vs_pridge"] >= 0.10
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
