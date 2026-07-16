"""Last-step epsilon adapter trained through free-running ensemble CRPS."""

import torch
import torch.nn as nn

from src.layer.marginal_consistent_sampling import _standardize_residual
from src.layer.nsdiff_utils import (
    EPS,
    adapt_terminal_start,
    calc_gammas,
    extract,
    p_sample_prior_to_terminal,
)
from src.layer.rclr_v1 import linear_history_anchor


class EpsResidualAdapter(nn.Module):
    def __init__(self, channels, hidden=64, max_ratio=0.25):
        super().__init__()
        self.channels = int(channels)
        self.hidden = int(hidden)
        self.max_ratio = float(max_ratio)
        self.net = nn.Sequential(
            nn.Conv1d(self.channels * 4 + 1, self.hidden, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(self.hidden, self.hidden, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(self.hidden, self.channels, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, history, y_t, eps_theta, prior, gx, t, n_steps):
        scale = gx.clamp_min(EPS).sqrt()
        hist_anchor = linear_history_anchor(history, y_t.shape[1])
        time_value = float(t) / float(max(int(n_steps) - 1, 1))
        time_map = torch.full_like(y_t[:, :, :1], time_value)
        features = torch.cat(
            [
                (y_t - prior) / scale,
                eps_theta,
                (hist_anchor - prior) / scale,
                torch.tanh(torch.log(scale.clamp_min(1e-4))),
                time_map,
            ],
            dim=2,
        )
        raw = self.net(features.transpose(1, 2)).transpose(1, 2)
        return self.max_ratio * torch.tanh(raw)


def empirical_ensemble_crps(samples, truth):
    """samples [B,H,C,M], truth [B,H,C]."""
    obs = (samples - truth.unsqueeze(-1)).abs().mean(dim=-1)
    pair = (samples.unsqueeze(-1) - samples.unsqueeze(-2)).abs().mean(dim=(-1, -2))
    return (obs - 0.5 * pair).mean()


def reverse_step_pe(
    model, adapter, history, x, x_mark, y, prior, gx, t, n_steps,
    alphas, one_minus, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled_m_1, betas_bar_m_1, betas_bar,
    adapter_strength=1.0, active=True, mc_strength=0.5,
):
    device = y.device
    t_tensor = torch.tensor([int(t)], device=device)
    eps_theta, sigma_theta = model(x, x_mark, y, prior, gx, t_tensor)
    eps_delta = adapter(history, y, eps_theta, prior, gx, t, n_steps) \
        if active else torch.zeros_like(eps_theta)
    eps_corr = eps_theta + float(adapter_strength) * eps_delta

    sqrt_one_minus = extract(one_minus, t_tensor, y)
    sqrt_alpha = (1.0 - sqrt_one_minus.square()).sqrt()
    beta_bar_t = extract(betas_bar, t_tensor, y)
    noise_std = torch.sqrt((beta_bar_t * gx).clamp_min(EPS))
    x0_corr = (
        y - (1.0 - sqrt_alpha) * prior - eps_corr * noise_std
    ) / sqrt_alpha.clamp_min(EPS)

    gamma_0, gamma_1, gamma_2 = calc_gammas(
        alphas, alphas_cumprod, alphas_cumprod_sum, alpha_bar_prev,
        alphas_cumprod_sum_prev, betas_tiled_m_1, betas_bar_m_1,
        gx, gx, t_tensor,
    )
    posterior_mean = gamma_0 * x0_corr + gamma_1 * y + gamma_2 * prior
    # Variance learning is not part of this adapter experiment.
    y_raw = posterior_mean + torch.sqrt(sigma_theta.detach().clamp_min(EPS)) * torch.randn_like(y)

    if float(mc_strength) <= 0.0:
        return y_raw, eps_delta, x0_corr
    t_prev = torch.full((y.shape[0],), max(int(t) - 1, 0), device=device, dtype=torch.long)
    sqrt_alpha_prev = extract(torch.sqrt(alphas_cumprod), t_prev, y)
    beta_bar_prev = extract(betas_bar, t_prev, y)
    marginal_mean = sqrt_alpha_prev * x0_corr + (1.0 - sqrt_alpha_prev) * prior
    target_std = torch.sqrt((beta_bar_prev * gx).clamp_min(EPS))
    residual = _standardize_residual(y_raw - marginal_mean, target_std, "channel")
    projected = marginal_mean + residual
    y_next = y_raw + min(max(float(mc_strength), 0.0), 1.0) * (projected - y_raw)
    return y_next, eps_delta, x0_corr


def final_step_pe(
    model, adapter, history, x, x_mark, y, prior, gx, n_steps,
    one_minus, betas_bar, adapter_strength=1.0, active=True,
):
    t_tensor = torch.tensor([0], device=y.device)
    eps_theta, _sigma = model(x, x_mark, y, prior, gx, t_tensor)
    eps_delta = adapter(history, y, eps_theta, prior, gx, 0, n_steps) \
        if active else torch.zeros_like(eps_theta)
    eps_corr = eps_theta + float(adapter_strength) * eps_delta
    sqrt_one_minus = extract(one_minus, t_tensor, y)
    sqrt_alpha = (1.0 - sqrt_one_minus.square()).sqrt()
    beta_bar_t = extract(betas_bar, t_tensor, y)
    noise_std = torch.sqrt((beta_bar_t * gx).clamp_min(EPS))
    x0 = (y - (1.0 - sqrt_alpha) * prior - eps_corr * noise_std) \
        / sqrt_alpha.clamp_min(EPS)
    return x0, eps_delta


@torch.no_grad()
def p_sample_loop_pe_rollout_adapter(
    model, x, x_mark, y_0_hat, gx, y_T_mean, n_steps,
    alphas, one_minus, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    adapter, adapter_strength=1.0, active_steps=(0, 1, 2), mc_strength=0.5,
    terminal_adapter=None, terminal_start_scale=1.0, prior_terminal_bridge=None,
    virtual_prior_step=False,
):
    cur_y = adapt_terminal_start(
        y_T_mean, gx, terminal_adapter, terminal_start_scale, prior_terminal_bridge
    ).to(x.device)
    if virtual_prior_step:
        cur_y = p_sample_prior_to_terminal(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean,
            n_steps, torch.sqrt(alphas_cumprod), betas_bar,
        )
    active_steps = {int(step) for step in active_steps}
    history = x[:, :, -gx.shape[2]:]
    seq = [cur_y]
    for t in reversed(range(1, n_steps)):
        cur_y, _delta, _x0 = reverse_step_pe(
            model, adapter, history, x, x_mark, cur_y, y_T_mean, gx, t, n_steps,
            alphas, one_minus, alphas_cumprod, alphas_cumprod_sum,
            alpha_bar_prev, alphas_cumprod_sum_prev,
            betas_tiled_m_1, betas_bar_m_1, betas_bar,
            adapter_strength=adapter_strength, active=t in active_steps,
            mc_strength=mc_strength,
        )
        seq.append(cur_y)
    x0, _delta = final_step_pe(
        model, adapter, history, x, x_mark, cur_y, y_T_mean, gx, n_steps,
        one_minus, betas_bar, adapter_strength=adapter_strength,
        active=0 in active_steps,
    )
    seq.append(x0)
    return seq
