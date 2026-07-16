"""Rollout-conditioned low-frequency clean-state rectification (RCLR-v1)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.layer.marginal_consistent_sampling import _standardize_residual
from src.layer.nsdiff_utils import (
    EPS,
    adapt_terminal_start,
    calc_gammas,
    extract,
    p_sample_prior_to_terminal,
)


def lowpass_time(x, kernel=25):
    kernel = max(1, int(kernel))
    if kernel <= 1:
        return x
    if kernel % 2 == 0:
        kernel += 1
    pad = kernel // 2
    xt = x.transpose(1, 2)
    return F.avg_pool1d(
        F.pad(xt, (pad, pad), mode="replicate"), kernel_size=kernel, stride=1
    ).transpose(1, 2)


def linear_history_anchor(history, horizon, lookback=24):
    k = min(int(lookback), history.shape[1])
    tail = history[:, -k:, :]
    grid = torch.arange(k, dtype=tail.dtype, device=tail.device)
    grid = grid - grid.mean()
    slope = (tail * grid.view(1, k, 1)).sum(1) / grid.square().sum().clamp_min(1.0)
    steps = torch.arange(1, horizon + 1, dtype=tail.dtype, device=tail.device)
    return tail[:, -1:, :] + steps.view(1, horizon, 1) * slope.unsqueeze(1)


class RCLRAdapter(nn.Module):
    """Small temporal adapter predicting a normalized low-frequency x0 correction."""

    def __init__(self, channels, hidden=64, lowpass_kernel=25, max_ratio=1.0):
        super().__init__()
        self.channels = int(channels)
        self.hidden = int(hidden)
        self.lowpass_kernel = int(lowpass_kernel)
        self.max_ratio = float(max_ratio)
        in_channels = self.channels * 5 + 1
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, self.hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(self.hidden, self.hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(self.hidden, self.channels, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def normalized_delta(self, history, y_t, x0_raw, prior, gx, t, n_steps):
        scale = gx.clamp_min(EPS).sqrt()
        hist_anchor = linear_history_anchor(history, x0_raw.shape[1])
        time_value = float(t) / float(max(int(n_steps) - 1, 1))
        time_map = torch.full_like(x0_raw[:, :, :1], time_value)
        features = torch.cat(
            [
                (x0_raw - prior) / scale,
                (y_t - prior) / scale,
                (hist_anchor - prior) / scale,
                (x0_raw - hist_anchor) / scale,
                torch.tanh(torch.log(scale.clamp_min(1e-4))),
                time_map,
            ],
            dim=2,
        )
        raw = self.net(features.transpose(1, 2)).transpose(1, 2)
        smooth = lowpass_time(raw, self.lowpass_kernel)
        return self.max_ratio * torch.tanh(smooth)

    def correction(self, history, y_t, x0_raw, prior, gx, t, n_steps):
        return self.normalized_delta(history, y_t, x0_raw, prior, gx, t, n_steps) \
            * gx.clamp_min(EPS).sqrt()


def late_weight(t, n_steps, power=1.0, floor=0.0):
    progress = 1.0 - float(t) / float(max(int(n_steps) - 1, 1))
    return float(floor) + (1.0 - float(floor)) * (max(progress, 0.0) ** float(power))


def _clean_estimate(model, x, x_mark, y, y_0_hat, gx, y_T_mean, t, one_minus, betas_bar):
    device = next(model.parameters()).device
    t_tensor = torch.tensor([int(t)], device=device)
    eps_theta, sigma_theta = model(x, x_mark, y, y_0_hat, gx, t_tensor)
    eps_theta = eps_theta.detach()
    sigma_theta = sigma_theta.detach()
    sqrt_one_minus = extract(one_minus, t_tensor, y)
    sqrt_alpha = (1.0 - sqrt_one_minus.square()).sqrt()
    beta_bar = extract(betas_bar, t_tensor, y)
    noise_std = torch.sqrt((beta_bar * gx).clamp_min(EPS))
    x0_raw = (
        y - (1.0 - sqrt_alpha) * y_T_mean - eps_theta * noise_std
    ) / sqrt_alpha.clamp_min(EPS)
    return x0_raw, sigma_theta, t_tensor


@torch.no_grad()
def p_sample_loop_pe_rclr(
    model, x, x_mark, y_0_hat, gx, y_T_mean, n_steps,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    adapter, strength=0.5, time_power=1.0, time_floor=0.0,
    active_steps=None,
    mc_strength=0.5, mc_norm="channel",
    terminal_adapter=None, terminal_start_scale=1.0, prior_terminal_bridge=None,
    virtual_prior_step=False,
):
    device = next(model.parameters()).device
    cur_y = adapt_terminal_start(
        y_T_mean, gx, terminal_adapter, terminal_start_scale, prior_terminal_bridge
    ).to(device)
    if virtual_prior_step:
        cur_y = p_sample_prior_to_terminal(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean,
            n_steps, torch.sqrt(alphas_cumprod), betas_bar,
        )

    history = x[:, :, -gx.shape[2]:]
    active_steps = None if active_steps is None else {int(step) for step in active_steps}
    seq = [cur_y]
    for t in reversed(range(1, n_steps)):
        x0_raw, sigma_theta, t_tensor = _clean_estimate(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean, t,
            one_minus_alphas_bar_sqrt, betas_bar,
        )
        is_active = active_steps is None or int(t) in active_steps
        weight = 0.0
        if is_active:
            weight = float(strength) * late_weight(
                t, n_steps, power=time_power, floor=time_floor
            )
        delta = adapter.correction(history, cur_y, x0_raw, y_T_mean, gx, t, n_steps) \
            if is_active else torch.zeros_like(x0_raw)
        x0_corr = x0_raw + weight * delta

        gamma_0, gamma_1, gamma_2 = calc_gammas(
            alphas, alphas_cumprod, alphas_cumprod_sum, alpha_bar_prev,
            alphas_cumprod_sum_prev, betas_tiled_m_1, betas_bar_m_1,
            gx, gx, t_tensor,
        )
        posterior_mean = gamma_0 * x0_corr + gamma_1 * cur_y + gamma_2 * y_T_mean
        y_raw = posterior_mean + torch.sqrt(sigma_theta.clamp_min(EPS)) * torch.randn_like(cur_y)

        if float(mc_strength) > 0.0:
            t_prev = torch.full(
                (cur_y.shape[0],), max(t - 1, 0), device=device, dtype=torch.long
            )
            sqrt_alpha_prev = extract(torch.sqrt(alphas_cumprod), t_prev, cur_y)
            beta_bar_prev = extract(betas_bar, t_prev, cur_y)
            marginal_mean = sqrt_alpha_prev * x0_corr + (1.0 - sqrt_alpha_prev) * y_T_mean
            target_std = torch.sqrt((beta_bar_prev * gx).clamp_min(EPS))
            residual = _standardize_residual(
                y_raw - marginal_mean, target_std, mc_norm
            )
            projected = marginal_mean + residual
            cur_y = y_raw + min(max(float(mc_strength), 0.0), 1.0) * (projected - y_raw)
        else:
            cur_y = y_raw
        seq.append(cur_y)

    x0_raw, _sigma, _t_tensor = _clean_estimate(
        model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean, 0,
        one_minus_alphas_bar_sqrt, betas_bar,
    )
    if active_steps is None or 0 in active_steps:
        delta = adapter.correction(history, cur_y, x0_raw, y_T_mean, gx, 0, n_steps)
        x0_raw = x0_raw + float(strength) * delta
    seq.append(x0_raw)
    return seq
