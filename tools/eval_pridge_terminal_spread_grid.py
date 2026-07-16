"""Post-hoc terminal spread restoration for a trained T=20 PRIDGE."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.layer.nsdiff_utils import p_sample_pe, p_sample_t_1to0_pe
from tools.formal_t20_t1000_crps_decomposition import decomposition, load_components, make_exp
from tools.record_xt_trajectories import compute_prior, first_test_batch, seed_all


RHO_GRID = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5)


@torch.no_grad()
def reverse_from_state(exp, batch, fx, gx, state):
    model = exp.model
    current = state
    for step in reversed(range(1, model.num_timesteps)):
        current = p_sample_pe(
            model, batch["batch_x"], batch["x_mark"], current, fx, gx, fx, step,
            model.alphas, model.one_minus_alphas_bar_sqrt,
            model.alphas_cumprod, model.alphas_cumprod_sum,
            model.alphas_cumprod_prev, model.alphas_cumprod_sum_prev,
            model.betas_tilde, model.betas_bar,
            model.betas_tilde_m_1, model.betas_bar_m_1,
            None, model.num_timesteps,
        )
    return p_sample_t_1to0_pe(
        model, batch["batch_x"], batch["x_mark"], current, fx, gx, fx,
        model.one_minus_alphas_bar_sqrt, model.alphas,
        model.alphas_cumprod, model.alphas_cumprod_sum,
        model.alphas_cumprod_prev, model.alphas_cumprod_sum_prev,
        model.betas_tilde, model.betas_bar,
        model.betas_tilde_m_1, model.betas_bar_m_1,
        None, model.num_timesteps,
    )


def pairwise_distance(samples):
    samples = samples.double()
    m = samples.shape[1]
    ordered, _ = samples.sort(dim=1)
    coef = (2 * torch.arange(1, m + 1, dtype=torch.double) - m - 1).view(1, m, 1, 1)
    return float(2 * (ordered * coef).sum(dim=1).mean() / (m * m))


@torch.no_grad()
def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    draws = 100
    group = 4
    exp = make_exp(device, 1, 20, True, "PRIDGE_TERMINAL_SPREAD_GRID")
    load_components(
        exp,
        ROOT / "diagnostics" / "formal_t20_t1000_crps" / "t20_pridge_ckpt",
        True,
    )
    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()
    exp.prior_terminal_bridge.eval()
    batch = first_test_batch(exp)
    truth = batch["batch_y"][:, -exp.pred_len :, :]
    fx, gx = compute_prior(exp, batch)
    b, o, n = fx.shape

    seed_all(20260713)
    raw = fx[:, None] + torch.sqrt(gx[:, None]) * torch.randn(
        b, draws, o, n, device=exp.device
    )
    flat_raw = raw.reshape(b * draws, o, n)
    flat_fx = fx[:, None].expand_as(raw).reshape(b * draws, o, n)
    flat_gx = gx[:, None].expand_as(raw).reshape(b * draws, o, n)
    bridged = exp.prior_terminal_bridge(flat_raw, flat_fx, flat_gx).reshape_as(raw)
    bridge_mean = bridged.mean(dim=1, keepdim=True)

    result = {
        "scope": "ETTh1 first full-sliding test batch, 32 conditions",
        "draws": draws,
        "timesteps": 20,
        "paired_prior_and_reverse_noise": True,
        "rho": {},
    }
    for rho in RHO_GRID:
        calibrated = bridge_mean + rho * (bridged - bridge_mean)
        finals = []
        for start in range(0, draws, group):
            stop = min(start + group, draws)
            size = stop - start
            local_state = calibrated[:, start:stop].reshape(b * size, o, n)
            local_batch = {
                "batch_x": batch["batch_x"].repeat_interleave(size, dim=0),
                "x_mark": batch["x_mark"].repeat_interleave(size, dim=0),
            }
            local_fx = fx.repeat_interleave(size, dim=0)
            local_gx = gx.repeat_interleave(size, dim=0)
            seed_all(20260800 + start // group)
            final = reverse_from_state(exp, local_batch, local_fx, local_gx, local_state)
            finals.append(final.reshape(b, size, o, n).cpu())
        samples = torch.cat(finals, dim=1)
        starts = calibrated.cpu()
        metrics = decomposition(samples, starts, truth)
        metrics["start_mean_std"] = float(starts.std(dim=1, unbiased=False).mean())
        metrics["start_pairwise_D"] = pairwise_distance(starts)
        result["rho"][f"{rho:.1f}"] = metrics
        print(json.dumps({"rho": rho, **metrics}), flush=True)

    best = min(result["rho"].items(), key=lambda item: item[1]["CRPS_decomposed"])
    result["best_rho"] = float(best[0])
    result["best_CRPS"] = best[1]["CRPS_decomposed"]
    out = ROOT / "diagnostics" / "formal_t20_t1000_crps" / "t20_pridge_terminal_spread_grid.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
