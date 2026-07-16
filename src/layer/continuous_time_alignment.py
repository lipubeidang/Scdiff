"""Continuous effective-time alignment for gx-only NsDiff sampling."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.layer.nsdiff_utils import (
    EPS,
    adapt_terminal_start,
    calc_gammas,
    extract,
    p_sample_loop_pe,
)


def inverse_beta_time(variance_ratio, betas_bar):
    """Invert the monotone beta-bar table with linear interpolation."""
    table = betas_bar.detach().flatten()
    values = variance_ratio.to(device=table.device, dtype=table.dtype)
    values = values.clamp(table[0], table[-1])
    hi = torch.searchsorted(table, values, right=False).clamp(0, table.numel() - 1)
    lo = (hi - 1).clamp(0, table.numel() - 1)
    low_value = table[lo]
    high_value = table[hi]
    weight = (values - low_value) / (high_value - low_value).clamp_min(EPS)
    return lo.to(values.dtype) + weight


def effective_time_from_anchor(
    state, anchor, prior, gx, nominal_t, alphas_cumprod, betas_bar,
    max_shift=4.0,
):
    """Estimate continuous noise time using a fixed clean endpoint anchor."""
    batch = state.shape[0]
    t_vec = torch.full(
        (batch,), int(nominal_t), device=state.device, dtype=torch.long
    )
    sqrt_alpha = torch.sqrt(extract(alphas_cumprod, t_vec, state).clamp_min(EPS))
    nominal_mean = sqrt_alpha * anchor + (1.0 - sqrt_alpha) * prior
    variance_ratio = (
        (state - nominal_mean).square() / gx.clamp_min(EPS)
    ).mean(dim=(1, 2))
    effective_t = inverse_beta_time(variance_ratio, betas_bar)
    limit = float(max_shift)
    if limit > 0.0:
        effective_t = effective_t.clamp(
            min=max(float(nominal_t) - limit, 0.0),
            max=min(float(nominal_t) + limit, float(betas_bar.numel() - 1)),
        )
    return effective_t


def temporal_time_features(state, prior, gx, nominal_t, n_steps, kernel=25, lag=24):
    """Four compact features: nominal time, low/high energy, daily correlation."""
    residual = (state - prior) / torch.sqrt(gx.clamp_min(EPS))
    kernel = max(1, int(kernel))
    if kernel % 2 == 0:
        kernel += 1
    pad = kernel // 2
    residual_cf = residual.transpose(1, 2)
    low = F.avg_pool1d(
        F.pad(residual_cf, (pad, pad), mode="replicate"),
        kernel_size=kernel,
        stride=1,
    ).transpose(1, 2)
    high = residual - low
    low_energy = torch.log1p(low.square().mean(dim=(1, 2)))
    high_energy = torch.log1p(high.square().mean(dim=(1, 2)))
    lag = min(max(1, int(lag)), residual.shape[1] - 1)
    left = residual[:, :-lag]
    right = residual[:, lag:]
    periodicity = (left * right).mean(dim=(1, 2)) / torch.sqrt(
        left.square().mean(dim=(1, 2))
        * right.square().mean(dim=(1, 2))
    ).clamp_min(EPS)
    time_feature = torch.full_like(
        low_energy, float(nominal_t) / float(max(int(n_steps) - 1, 1))
    )
    return torch.stack(
        [time_feature, low_energy, high_energy, periodicity], dim=-1
    )


class TemporalTimeEstimator(nn.Module):
    def __init__(self, hidden=32, max_shift=4.0):
        super().__init__()
        self.max_shift = float(max_shift)
        self.register_buffer("feature_mean", torch.zeros(4))
        self.register_buffer("feature_std", torch.ones(4))
        last = nn.Linear(hidden, 1)
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            last,
        )
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def set_normalization(self, mean, std):
        self.feature_mean.copy_(mean.detach())
        self.feature_std.copy_(std.detach().clamp_min(1e-5))

    def forward(self, features, nominal_t):
        normalized = (features - self.feature_mean) / self.feature_std
        delta = self.max_shift * torch.tanh(self.net(normalized).squeeze(-1))
        return nominal_t.to(delta.dtype) + delta


@torch.no_grad()
def reverse_step_with_condition(
    model, x, x_mark, state, prior, gx, nominal_t, condition_t,
    alphas, one_minus, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled_m_1, betas_bar_m_1, betas_bar,
):
    batch = state.shape[0]
    nominal = torch.full(
        (batch,), int(nominal_t), device=state.device, dtype=torch.long
    )
    condition = condition_t.to(device=state.device, dtype=state.dtype).clamp(
        0.0, float(model.num_timesteps)
    )
    eps_theta, sigma_theta = model(x, x_mark, state, prior, gx, condition)
    sqrt_one_minus = extract(one_minus, nominal, state)
    sqrt_alpha = torch.sqrt((1.0 - sqrt_one_minus.square()).clamp_min(EPS))
    noise_scale = torch.sqrt(
        (extract(betas_bar, nominal, state) * gx).clamp_min(EPS)
    )
    x0 = (
        state - (1.0 - sqrt_alpha) * prior - eps_theta * noise_scale
    ) / sqrt_alpha.clamp_min(EPS)
    if int(nominal_t) == 0:
        return x0
    gamma_0, gamma_1, gamma_2 = calc_gammas(
        alphas, alphas_cumprod, alphas_cumprod_sum,
        alpha_bar_prev, alphas_cumprod_sum_prev,
        betas_tiled_m_1, betas_bar_m_1, gx, gx, nominal,
    )
    mean = gamma_0 * x0 + gamma_1 * state + gamma_2 * prior
    return mean + torch.sqrt(sigma_theta.clamp_min(EPS)) * torch.randn_like(state)


def _rng_state():
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return cpu, cuda


def _restore_rng(state):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state_all(state[1])


@torch.no_grad()
def p_sample_loop_pe_two_pass_time(
    model, x, x_mark, y_0_hat, gx, y_T_mean, n_steps,
    alphas, one_minus, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    time_strength=1.0, max_shift=4.0,
    terminal_adapter=None, terminal_start_scale=1.0,
    prior_terminal_bridge=None,
):
    saved_rng = _rng_state()
    first_sequence = p_sample_loop_pe(
        model, x, x_mark, y_0_hat, gx, y_T_mean, n_steps,
        alphas, one_minus, alphas_cumprod, alphas_cumprod_sum,
        alpha_bar_prev, alphas_cumprod_sum_prev,
        betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
        terminal_adapter=terminal_adapter,
        terminal_start_scale=terminal_start_scale,
        prior_terminal_bridge=prior_terminal_bridge,
    )
    anchor = first_sequence[-1].detach()
    _restore_rng(saved_rng)
    state = adapt_terminal_start(
        y_T_mean, gx, terminal_adapter, terminal_start_scale,
        prior_terminal_bridge,
    ).to(x.device)
    sequence = [state]
    for t in reversed(range(n_steps)):
        effective = effective_time_from_anchor(
            state, anchor, y_T_mean, gx, t,
            alphas_cumprod, betas_bar, max_shift=max_shift,
        )
        condition = float(t) + float(time_strength) * (effective - float(t))
        state = reverse_step_with_condition(
            model, x, x_mark, state, y_T_mean, gx, t, condition,
            alphas, one_minus, alphas_cumprod, alphas_cumprod_sum,
            alpha_bar_prev, alphas_cumprod_sum_prev,
            betas_tiled_m_1, betas_bar_m_1, betas_bar,
        )
        sequence.append(state)
    return sequence


@torch.no_grad()
def p_sample_loop_pe_time_estimator(
    model, estimator, x, x_mark, y_0_hat, gx, y_T_mean, n_steps,
    alphas, one_minus, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    time_strength=1.0,
    terminal_adapter=None, terminal_start_scale=1.0,
    prior_terminal_bridge=None,
):
    state = adapt_terminal_start(
        y_T_mean, gx, terminal_adapter, terminal_start_scale,
        prior_terminal_bridge,
    ).to(x.device)
    sequence = [state]
    for t in reversed(range(n_steps)):
        features = temporal_time_features(state, y_T_mean, gx, t, n_steps)
        nominal = torch.full(
            (state.shape[0],), float(t), device=state.device, dtype=state.dtype
        )
        predicted = estimator(features, nominal).clamp(0.0, float(n_steps - 1))
        condition = nominal + float(time_strength) * (predicted - nominal)
        state = reverse_step_with_condition(
            model, x, x_mark, state, y_T_mean, gx, t, condition,
            alphas, one_minus, alphas_cumprod, alphas_cumprod_sum,
            alpha_bar_prev, alphas_cumprod_sum_prev,
            betas_tiled_m_1, betas_bar_m_1, betas_bar,
        )
        sequence.append(state)
    return sequence
