"""Clean validation-selected evaluation for the PRIDGE + NSR chain.

This entry point deliberately excludes PST, output-center transport, residual
gates, and dispersion-restoration post-processing. Adapter strength is chosen
on validation data; the test loader is evaluated once for the selected setting.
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
from tools.paired_rclr_eval import evaluate, make_exp
from tools.train_exposure_response_alignment import set_eval_mode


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
    parser.add_argument("--strength_grid", default="0.25,0.5,0.75,1.0")
    parser.add_argument("--chain_center_only", action="store_true")
    parser.add_argument(
        "--active_steps",
        default="",
        help="Optional comma-separated diffusion steps to correct.",
    )
    parser.add_argument(
        "--fast_eval",
        action="store_true",
        help="Use the original 8-window validation/test shortcut (diagnostics only).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.mc_strength = 0.0
    args.fast_val = bool(args.fast_eval)
    args.fast_test = bool(args.fast_eval)

    exp = make_exp(args)
    adapter = ExposureResponseAdapter(
        exp.dataset.num_features,
        hidden=args.hidden,
        max_ratio=args.max_ratio,
    ).to(exp.device)
    adapter.load_state_dict(torch.load(args.adapter_path, map_location=exp.device))
    adapter.eval()

    def configure(enabled, strength):
        set_eval_mode(
            exp,
            adapter,
            enabled,
            strength,
            center_only=args.chain_center_only,
            center_blend=0.0,
        )
        exp.exposure_response_active_steps = str(args.active_steps)

    configure(False, 0.0)
    baseline_validation = evaluate(exp, exp.val_loader, args.eval_seed)

    validation = []
    for strength in (
        float(value) for value in args.strength_grid.split(",") if value.strip()
    ):
        configure(True, strength)
        validation.append(
            {
                "strength": strength,
                "metrics": evaluate(exp, exp.val_loader, args.eval_seed),
            }
        )
    best = min(validation, key=lambda row: row["metrics"]["crps"])

    test_seed = args.eval_seed + 1
    configure(False, 0.0)
    baseline_test = evaluate(exp, exp.test_loader, test_seed)
    configure(True, best["strength"])
    corrected_test = evaluate(exp, exp.test_loader, test_seed)

    delta = {
        key: corrected_test[key] - baseline_test[key]
        for key in baseline_test
        if key in corrected_test
    }
    result = {
        "scope": "NsDiff + PRIDGE + NSR only",
        "fast_eval": bool(args.fast_eval),
        "baseline_validation": baseline_validation,
        "validation": validation,
        "selected_strength": best["strength"],
        "test": {
            "baseline": baseline_test,
            "pridge_nsr": corrected_test,
            "delta_pridge_nsr_minus_baseline": delta,
        },
    }
    out_path = out_dir / "pridge_nsr_evaluation.json"
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[pridge-nsr] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
