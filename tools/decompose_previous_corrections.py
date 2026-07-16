"""Paired CRPS decomposition for the main previously tested corrections."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.paired_marginal_consistency_eval import make_exp, set_sampler
from tools.paired_temporal_x0_eval import set_temporal
from tools.record_xt_trajectories import seed_all
from tools.train_time_estimator_eval import reset_flags, set_alignment


CKPT = (
    ROOT / "results" / "runs" /
    "NsDiff_ETTh1_linear_PRIOR_DISTRIBUTIONAL_BRIDGE" / "ETTh1" /
    "w168h1s192" / "1b9a223b2d2845fb77559cd3cd6c7134"
)

MC_CONFIG = {
    "name": "mcc_channel_r100_s050_x025",
    "norm": "channel",
    "start_ratio": 1.0,
    "strength": 0.5,
    "x0_smooth": 0.25,
}

X0_CONFIG = {
    "name": "tx0_s030_hf025",
    "strength": 0.3,
    "highfreq_weight": 0.25,
    "raw_weight": 1.0,
    "boundary_weight": 0.5,
    "prior_weight": 0.5,
    "time_power": 1.0,
    "time_mode": "late",
    "correction_mode": "late_delta",
    "clip_ratio": 0.5,
    "gate_tau": 0.1,
    "xt_gate_tau": 1.0,
}


def decompose(predictions: torch.Tensor, truth: torch.Tensor):
    # predictions: B,O,N,M; truth: B,O,N
    samples = predictions.permute(0, 3, 1, 2).double()
    truth = truth.double().unsqueeze(1)
    m = samples.shape[1]
    accuracy = (samples - truth).abs().mean()
    ordered, _ = samples.sort(dim=1)
    coef = (2 * torch.arange(1, m + 1, dtype=torch.double) - m - 1).view(1, m, 1, 1)
    spread = 2 * (ordered * coef).sum(dim=1).mean() / (m * m)
    lower = torch.quantile(samples, 0.05, dim=1)
    upper = torch.quantile(samples, 0.95, dim=1)
    coverage = ((truth[:, 0] >= lower) & (truth[:, 0] <= upper)).double().mean()
    return {
        "A_accuracy": float(accuracy),
        "D_pairwise_spread": float(spread),
        "half_D": float(0.5 * spread),
        "CRPS": float(accuracy - 0.5 * spread),
        "ensemble_mean_MAE": float((samples.mean(dim=1) - truth[:, 0]).abs().mean()),
        "mean_sample_std": float(samples.std(dim=1, unbiased=False).mean()),
        "coverage90": float(coverage),
    }


@torch.no_grad()
def forecast(exp, batch, seed):
    seed_all(seed)
    batch_x, batch_y, _origin_x, _origin_y, x_mark, y_mark = batch
    predictions, truth = exp._process_val_batch(
        batch_x.to(exp.device).float(),
        batch_y.to(exp.device).float(),
        x_mark.to(exp.device).float(),
        y_mark.to(exp.device).float(),
    )
    return predictions.cpu(), truth.cpu()


def main():
    args = SimpleNamespace(
        model_type="DECOMPOSE_PREVIOUS_CORRECTIONS",
        dataset_type="ETTh1",
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        seed=1,
        minisample=10,
        out_dir=str(ROOT / "diagnostics" / "previous_corrections_decomposition"),
        ckpt_dir=str(CKPT),
    )
    exp = make_exp(args)
    exp.diffusion_config.testing.n_z_samples = 100
    exp.diffusion_config.testing.minisample = 10
    batch = next(iter(exp.test_loader))
    bridge = exp.prior_terminal_bridge
    methods = {}

    reset_flags(exp)
    exp.prior_terminal_bridge = None
    methods["raw_nsdiff"] = forecast(exp, batch, 20260720)

    reset_flags(exp)
    exp.prior_terminal_bridge = bridge
    methods["pridge_xt"] = forecast(exp, batch, 20260720)

    reset_flags(exp)
    exp.prior_terminal_bridge = bridge
    set_sampler(exp, MC_CONFIG)
    methods["mc_xtminus1"] = forecast(exp, batch, 20260720)

    exp.prior_terminal_bridge = bridge
    set_alignment(exp, "two_pass", 1.0, 4.0)
    methods["correct_t_two_pass"] = forecast(exp, batch, 20260720)

    reset_flags(exp)
    exp.prior_terminal_bridge = bridge
    set_temporal(exp, X0_CONFIG)
    methods["correct_x0"] = forecast(exp, batch, 20260720)

    result = {
        "protocol": {
            "dataset": "ETTh1",
            "checkpoint": str(CKPT.relative_to(ROOT)),
            "scope": "fast_test=True, 8 non-overlapping test windows",
            "samples": 100,
            "paired_seed": 20260720,
            "mc_config": MC_CONFIG,
            "t_config": {"mode": "two_pass", "strength": 1.0, "max_shift": 4.0},
            "x0_config": X0_CONFIG,
        },
        "methods": {},
    }
    for name, (pred, truth) in methods.items():
        result["methods"][name] = decompose(pred, truth)
    raw = result["methods"]["raw_nsdiff"]
    pridge = result["methods"]["pridge_xt"]
    result["delta_vs_raw"] = {
        name: {key: values[key] - raw[key] for key in raw}
        for name, values in result["methods"].items()
        if name != "raw_nsdiff"
    }
    result["delta_vs_pridge"] = {
        name: {key: values[key] - pridge[key] for key in pridge}
        for name, values in result["methods"].items()
        if name not in ("raw_nsdiff", "pridge_xt")
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "crps_decomposition.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
