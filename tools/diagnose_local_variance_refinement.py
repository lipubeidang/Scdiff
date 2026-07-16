"""Measure how much local variance refinement changes NsDiff's predicted g_x."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.paired_rclr_eval import make_exp


@torch.no_grad()
def diagnose(exp, max_batches: int = -1):
    exp.cond_pred_model_g.eval()
    ratios = []
    raw_values = []
    refined_values = []
    for batch_index, batch in enumerate(exp.test_loader):
        if max_batches > 0 and batch_index >= max_batches:
            break
        batch_x = batch[0].to(exp.device).float()
        raw = exp.cond_pred_model_g(batch_x).clamp_min(1e-8)
        refined = exp._diffusion_local_variance(raw)
        ratios.append((refined / raw - 1.0).detach().cpu().flatten())
        raw_values.append(raw.detach().cpu().flatten())
        refined_values.append(refined.detach().cpu().flatten())

    relative_change = torch.cat(ratios)
    raw = torch.cat(raw_values)
    refined = torch.cat(refined_values)
    absolute_change = relative_change.abs()
    return {
        "points": int(relative_change.numel()),
        "raw_gx_mean": float(raw.mean()),
        "refined_gx_mean": float(refined.mean()),
        "mean_relative_change": float(relative_change.mean()),
        "mean_absolute_relative_change": float(absolute_change.mean()),
        "rms_relative_change": float(relative_change.square().mean().sqrt()),
        "max_absolute_relative_change": float(absolute_change.max()),
        "changed_fraction": float((absolute_change > 1e-7).float().mean()),
        "absolute_relative_change_quantiles": {
            str(q): float(torch.quantile(absolute_change, q))
            for q in (0.5, 0.9, 0.95, 0.99)
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--out_path", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--max_batches", type=int, default=-1)
    args = parser.parse_args()

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exp_args = SimpleNamespace(
        ckpt_dir=args.ckpt_dir,
        out_dir=str(out_path.parent),
        model_type="",
        dataset_type=args.dataset_type,
        device=args.device,
        batch_size=args.batch_size,
        minisample=args.minisample,
        seed=args.seed,
        fit_batches=0,
        use_mc=0,
        mc_strength=0.0,
        fast_val=True,
        fast_test=True,
    )
    exp = make_exp(exp_args)
    result = {
        "checkpoint": args.ckpt_dir,
        "configuration": {
            "strength": float(exp.local_variance_strength),
            "kernel": int(exp.local_variance_kernel),
            "max_relative_change": float(exp.local_variance_max_change),
        },
        "test": diagnose(exp, args.max_batches),
    }
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
