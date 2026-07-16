"""Stream one paired trajectory over the complete ETTh1 test split."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from tools.record_xt_trajectories import (
    build_training_xt_trajectory,
    compute_prior,
    load_checkpoint,
    make_exp,
    run_baseline,
    run_mc,
    run_pridge,
)


def to_device_batch(exp, raw):
    batch_x, batch_y, origin_x, origin_y, x_mark, y_mark = raw
    return {
        "batch_x": batch_x.to(exp.device).float(),
        "batch_y": batch_y.to(exp.device).float(),
        "origin_x": origin_x.cpu().float(),
        "origin_y": origin_y.cpu().float(),
        "x_mark": x_mark.to(exp.device).float(),
        "y_mark": y_mark.to(exp.device).float(),
    }


class Accumulator:
    def __init__(self, n_states=21):
        self.n_states = n_states
        self.count = 0
        self.sum_abs_from_start = np.zeros(n_states, dtype=np.float64)
        self.sum_abs_to_truth = np.zeros(n_states, dtype=np.float64)
        self.sum_train_abs_to_truth = np.zeros(n_states, dtype=np.float64)
        self.sum_infer = np.zeros(n_states, dtype=np.float64)
        self.sum_infer_sq = np.zeros(n_states, dtype=np.float64)
        self.sum_path = 0.0
        self.direction_correct = 0
        self.initial_required = 0.0
        self.final_net = 0.0

    def update(self, train_seq, infer_seq, truth):
        train_seq = train_seq.detach().cpu().double()
        infer_seq = infer_seq.detach().cpu().double()
        truth = truth.detach().cpu().double()
        start = infer_seq[0]
        n = truth.numel()
        self.count += n
        dims = tuple(range(1, infer_seq.ndim))
        self.sum_abs_from_start += (infer_seq - start).abs().sum(dim=dims).numpy()
        self.sum_abs_to_truth += (infer_seq - truth).abs().sum(dim=dims).numpy()
        self.sum_train_abs_to_truth += (train_seq - truth).abs().sum(dim=dims).numpy()
        self.sum_infer += infer_seq.sum(dim=dims).numpy()
        self.sum_infer_sq += infer_seq.square().sum(dim=dims).numpy()
        net = infer_seq[-1] - start
        required = truth - start
        self.sum_path += float((infer_seq[1:] - infer_seq[:-1]).abs().sum())
        self.direction_correct += int(((net * required) > 0).sum())
        self.initial_required += float(required.abs().sum())
        self.final_net += float(net.abs().sum())

    def summary(self):
        mean = self.sum_infer / self.count
        std = np.sqrt(np.maximum(self.sum_infer_sq / self.count - mean * mean, 0.0))
        rows = []
        for index in range(self.n_states):
            rows.append({
                "state_t": self.n_states - 1 - index,
                "infer_mean": float(mean[index]),
                "infer_std": float(std[index]),
                "infer_abs_displacement_from_X20": float(self.sum_abs_from_start[index] / self.count),
                "infer_abs_distance_to_true_X0": float(self.sum_abs_to_truth[index] / self.count),
                "train_abs_distance_to_true_X0": float(self.sum_train_abs_to_truth[index] / self.count),
            })
        final_net = self.final_net / self.count
        required = self.initial_required / self.count
        path = self.sum_path / self.count
        return rows, {
            "coordinates": int(self.count),
            "mean_abs_required_from_infer_X20_to_true_X0": required,
            "mean_abs_net_displacement_infer_X20_to_infer_X0": final_net,
            "net_displacement_over_required": final_net / max(required, 1e-12),
            "direction_correct_fraction": self.direction_correct / self.count,
            "mean_reverse_path_length": path,
            "net_displacement_over_path_length": final_net / max(path, 1e-12),
            "mean_abs_final_error": float(self.sum_abs_to_truth[-1] / self.count),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_ckpt", required=True)
    parser.add_argument("--pridge_ckpt", required=True)
    parser.add_argument("--out_dir", default="diagnostics/full_test_xt_dynamics_etth1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260711)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_exp = make_exp(args.device, args.seed, False)
    pridge_exp = make_exp(args.device, args.seed, True)
    load_checkpoint(base_exp, args.base_ckpt)
    load_checkpoint(pridge_exp, args.pridge_ckpt)
    acc = {name: Accumulator() for name in ("baseline", "mc", "pridge")}

    for batch_index, raw in enumerate(base_exp.test_loader):
        batch = to_device_batch(base_exp, raw)
        truth = batch["batch_y"][:, -base_exp.pred_len :, :]
        fx_base, gx_base = compute_prior(base_exp, batch)
        fx_pridge, gx_pridge = compute_prior(pridge_exp, batch)
        run_seed = args.eval_seed + batch_index
        baseline_seq, _ = run_baseline(base_exp, batch, fx_base, gx_base, run_seed)
        mc_seq, _ = run_mc(base_exp, batch, fx_base, gx_base, run_seed, 0.5, "channel")
        pridge_seq, _ = run_pridge(pridge_exp, batch, fx_pridge, gx_pridge, run_seed)
        baseline_train, _ = build_training_xt_trajectory(
            base_exp, truth, fx_base, gx_base, run_seed
        )
        pridge_train, _ = build_training_xt_trajectory(
            pridge_exp, truth, fx_pridge, gx_pridge, run_seed
        )
        acc["baseline"].update(baseline_train, baseline_seq, truth)
        acc["mc"].update(baseline_train, mc_seq, truth)
        acc["pridge"].update(pridge_train, pridge_seq, truth)
        print(f"batch {batch_index + 1}/{len(base_exp.test_loader)}", flush=True)

    result = {
        "dataset": "ETTh1",
        "split": "complete test split",
        "one_reverse_draw_per_window": True,
        "methods": {},
    }
    for name, accumulator in acc.items():
        rows, totals = accumulator.summary()
        result["methods"][name] = {"totals": totals, "states": rows}
        with (out_dir / f"{name}_full_test_xt_states.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (out_dir / "full_test_xt_dynamics.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
