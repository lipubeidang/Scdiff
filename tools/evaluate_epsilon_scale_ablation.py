"""Paired Test ablation of the denoiser epsilon-mean contribution."""

import argparse
import json
import sys
from pathlib import Path
from types import MethodType

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torch_timeseries.utils.reproduce import reproducible

from tools.paired_rclr_eval import make_exp


@torch.no_grad()
def evaluate(exp, seed):
    reproducible(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    return exp._evaluate(exp.test_loader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--out_dir", default="diagnostics/epsilon_scale_ablation")
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--minisample", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260720)
    parser.add_argument("--scales", default="0,0.25,0.5,1,1.5,2")
    args = parser.parse_args()
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.mc_strength = 0.0
    args.fast_val = True
    args.fast_test = True
    exp = make_exp(args)
    exp.model.eval()
    original_forward = exp.model.forward
    scales = [float(value) for value in args.scales.split(",")]
    results = []

    for scale in scales:
        def scaled_forward(self, x, x_mark, y_t, y_0_hat, gx, t, _scale=scale):
            eps, sigma = original_forward(x, x_mark, y_t, y_0_hat, gx, t)
            return eps * float(_scale), sigma

        exp.model.forward = MethodType(scaled_forward, exp.model)
        metrics = evaluate(exp, args.eval_seed)
        results.append({"epsilon_scale": scale, "metrics": metrics})
    exp.model.forward = original_forward
    baseline = next(item for item in results if item["epsilon_scale"] == 1.0)["metrics"]
    for item in results:
        item["delta_minus_scale1"] = {
            key: value - baseline[key] for key, value in item["metrics"].items()
            if key in baseline
        }

    result = {
        "protocol": {
            "split": "test", "fast_test": True,
            "paired_eval_seed": args.eval_seed,
            "variance_head_unchanged": True,
            "checkpoint": args.ckpt_dir,
        },
        "results": results,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "epsilon_scale_ablation_test.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[epsilon-scale] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
