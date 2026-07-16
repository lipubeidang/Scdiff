"""Measure whether the trained T=20 PRIDGE contracts prior ensembles."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.formal_t20_t1000_crps_decomposition import make_exp, load_components
from tools.record_xt_trajectories import compute_prior, first_test_batch, seed_all


def pairwise_distance(samples: torch.Tensor) -> float:
    """Mean ordered-pair absolute distance over ensemble dimension 1."""
    samples = samples.double()
    m = samples.shape[1]
    ordered, _ = samples.sort(dim=1)
    coef = (2 * torch.arange(1, m + 1, dtype=torch.double) - m - 1).view(1, m, 1, 1)
    return float(2 * (ordered * coef).sum(dim=1).mean() / (m * m))


@torch.no_grad()
def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    draws = 100
    seed_all(20260712)
    exp = make_exp(device, 1, 20, True, "DIAGNOSE_PRIDGE_CONTRACTION")
    load_components(
        exp,
        ROOT / "diagnostics" / "formal_t20_t1000_crps" / "t20_pridge_ckpt",
        True,
    )
    exp.prior_terminal_bridge.eval()
    batch = first_test_batch(exp)
    truth = batch["batch_y"][:, -exp.pred_len :, :]
    fx, gx = compute_prior(exp, batch)
    b, o, n = fx.shape

    raw = fx[:, None] + torch.sqrt(gx[:, None]) * torch.randn(
        b, draws, o, n, device=exp.device
    )
    raw_flat = raw.reshape(b * draws, o, n)
    fx_flat = fx[:, None].expand_as(raw).reshape(b * draws, o, n)
    gx_flat = gx[:, None].expand_as(raw).reshape(b * draws, o, n)
    bridged = exp.prior_terminal_bridge(raw_flat, fx_flat, gx_flat).reshape_as(raw)

    sqrt_ab = exp.model.alphas_bar_sqrt[-1]
    beta_bar = exp.model.betas_bar[-1]
    target_mean = sqrt_ab * truth + (1.0 - sqrt_ab) * fx
    target = target_mean[:, None] + torch.sqrt(beta_bar * gx[:, None]) * torch.randn_like(raw)

    perturb = 0.01 * torch.sqrt(gx[:, None]) * torch.randn_like(raw)
    perturbed_out = exp.prior_terminal_bridge(
        (raw + perturb).reshape(b * draws, o, n), fx_flat, gx_flat
    ).reshape_as(raw)
    local_gain = (perturbed_out - bridged).square().mean().sqrt() / perturb.square().mean().sqrt()

    def std(x: torch.Tensor) -> float:
        return float(x.std(dim=1, unbiased=False).mean())

    raw_d = pairwise_distance(raw.cpu())
    bridge_d = pairwise_distance(bridged.cpu())
    target_d = pairwise_distance(target.cpu())
    raw_std = std(raw)
    bridge_std = std(bridged)
    target_std = std(target)
    result = {
        "scope": "ETTh1 first full-sliding test batch, 32 conditions, 100 samples",
        "sqrt_alpha_bar_T": float(sqrt_ab),
        "beta_bar_T": float(beta_bar),
        "theoretical_conditional_std_ratio_target_to_prior": float(torch.sqrt(beta_bar)),
        "raw_prior": {"mean_std": raw_std, "pairwise_D": raw_d},
        "bridged": {"mean_std": bridge_std, "pairwise_D": bridge_d},
        "training_terminal_target": {"mean_std": target_std, "pairwise_D": target_d},
        "ratios": {
            "bridge_to_raw_std": bridge_std / raw_std,
            "bridge_to_raw_D": bridge_d / raw_d,
            "bridge_to_target_std": bridge_std / target_std,
            "bridge_to_target_D": bridge_d / target_d,
        },
        "finite_difference_local_gain": float(local_gain),
        "ensemble_mean_mae_to_training_terminal_mean": {
            "raw": float((raw.mean(dim=1) - target_mean).abs().mean()),
            "bridge": float((bridged.mean(dim=1) - target_mean).abs().mean()),
        },
    }
    out = ROOT / "diagnostics" / "formal_t20_t1000_crps" / "t20_pridge_contraction.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
