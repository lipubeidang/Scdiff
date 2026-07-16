"""Add inference-visible periodic history anchors to a paired rollout cache."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torch_timeseries.utils.reproduce import reproducible

from tools.paired_rclr_eval import make_exp


PERIODS = (12, 24, 48, 96, 168)


def anchors_from_history(history, horizon):
    output = {}
    for period in PERIODS:
        tail = history[:, -period:, :]
        copies = int(math.ceil(float(horizon) / float(period)))
        output[f"seasonal{period}"] = tail.repeat(1, copies, 1)[:, :horizon, :]
    for window in (12, 24, 48, 96, 168):
        mean = history[:, -window:, :].mean(dim=1, keepdim=True)
        output[f"mean{window}"] = mean.expand(-1, horizon, -1)
    return output


@torch.no_grad()
def collect(loader, expected_truth, seed, max_batches, pred_len):
    reproducible(int(seed))
    chunks = {name: [] for name in [
        *(f"seasonal{period}" for period in PERIODS),
        *(f"mean{window}" for window in (12, 24, 48, 96, 168)),
    ]}
    truths = []
    for batch_index, batch in enumerate(loader):
        if int(max_batches) > 0 and batch_index >= int(max_batches):
            break
        batch_x, batch_y = batch[0].float(), batch[1].float()
        truth = batch_y[:, -int(pred_len):, :]
        truths.append(truth.cpu())
        for name, value in anchors_from_history(batch_x, int(pred_len)).items():
            chunks[name].append(value.cpu())
    truth = torch.cat(truths, dim=0)
    if truth.shape != expected_truth.shape or not torch.allclose(
        truth, expected_truth, atol=1e-5, rtol=1e-5
    ):
        raise RuntimeError(
            f"loader/cache mismatch: collected={tuple(truth.shape)} "
            f"expected={tuple(expected_truth.shape)} max_abs="
            f"{float((truth - expected_truth[:truth.shape[0]]).abs().max())}"
        )
    return {name: torch.cat(values, dim=0) for name, values in chunks.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--paired_cache", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--fit_seed", type=int, default=20260901)
    parser.add_argument("--fit_batches", type=int, default=16)
    parser.add_argument("--out_dir", default="diagnostics/history_anchor_cache")
    args = parser.parse_args()
    args.fast_val = True
    args.fast_test = True
    args.use_mc = 0
    args.mc_strength = 0.0
    exp = make_exp(args)
    cache_path = Path(args.paired_cache)
    paired = torch.load(cache_path, map_location="cpu")
    specifications = (
        ("fit", exp.train_loader, args.fit_seed, args.fit_batches),
        ("val", exp.val_loader, args.fit_seed + 101, -1),
        ("test", exp.test_loader, args.fit_seed + 102, -1),
    )
    for split, loader, seed, max_batches in specifications:
        values = collect(
            loader, paired[f"truth_{split}"], seed, max_batches, exp.pred_len
        )
        for name, value in values.items():
            paired[f"{name}_{split}"] = value
        print(f"[history-anchor] added {split}: {tuple(paired[f'truth_{split}'].shape)}")
    torch.save(paired, cache_path)
    print(f"[history-anchor] updated {cache_path}")


if __name__ == "__main__":
    main()
