"""Paired A/D CRPS decomposition for T=20 baseline and PRIDGE seeds 1 and 3."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.decompose_previous_corrections import decompose, forecast
from tools.paired_marginal_consistency_eval import make_exp
from tools.train_time_estimator_eval import reset_flags


CHECKPOINTS = {
    "seed1": {
        "baseline": ROOT / "results/runs/NsDiff_ETTh1_linear_base/ETTh1/w168h1s192/0d68c16716f5f09ae65cf2dca7be2454",
        "pridge": ROOT / "results/runs/NsDiff_ETTh1_linear_PRIOR_DISTRIBUTIONAL_BRIDGE/ETTh1/w168h1s192/3cac3ddc1b7509486312a92386e58382",
    },
    "seed3": {
        "baseline": ROOT / "results/runs/NsDiff_ETTh1_linear_base/ETTh1/w168h1s192/0acd633191bdca0fc5084e1efbc74694",
        "pridge": ROOT / "results/runs/NsDiff_ETTh1_linear_PRIOR_DISTRIBUTIONAL_BRIDGE/ETTh1/w168h1s192/1b9a223b2d2845fb77559cd3cd6c7134",
    },
}


def evaluate_checkpoint(name: str, ckpt: Path, train_seed: int, eval_seed: int):
    args = SimpleNamespace(
        model_type=f"DECOMPOSE_T20_{name.upper()}",
        dataset_type="ETTh1",
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        seed=train_seed,
        minisample=10,
        out_dir=str(ROOT / "diagnostics/t20_seed1_seed3_crps_decomposition"),
        ckpt_dir=str(ckpt),
    )
    exp = make_exp(args)
    exp.diffusion_config.testing.n_z_samples = 100
    exp.diffusion_config.testing.minisample = 10
    reset_flags(exp)
    if name == "baseline":
        exp.prior_terminal_bridge = None
    batch = next(iter(exp.test_loader))
    predictions, truth = forecast(exp, batch, eval_seed)
    metrics = decompose(predictions, truth)
    del predictions, truth, exp
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def main():
    eval_seed = 20260720
    output = {
        "protocol": {
            "dataset": "ETTh1",
            "diffusion_steps": 20,
            "scope": "same fast-test batch: 8 non-overlapping windows",
            "samples": 100,
            "paired_eval_seed": eval_seed,
            "identity": "CRPS = A - 0.5 * D",
        },
        "seeds": {},
    }
    for seed_label, methods in CHECKPOINTS.items():
        train_seed = int(seed_label.removeprefix("seed"))
        output["seeds"][seed_label] = {}
        for method, ckpt in methods.items():
            print(f"Evaluating {seed_label} {method}", flush=True)
            output["seeds"][seed_label][method] = evaluate_checkpoint(
                method, ckpt, train_seed, eval_seed
            )
        base = output["seeds"][seed_label]["baseline"]
        pridge = output["seeds"][seed_label]["pridge"]
        output["seeds"][seed_label]["delta_pridge_minus_baseline"] = {
            key: pridge[key] - base[key] for key in base
        }

    out_dir = ROOT / "diagnostics/t20_seed1_seed3_crps_decomposition"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "crps_decomposition.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
