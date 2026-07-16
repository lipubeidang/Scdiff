import torch
import torch.nn.functional as F

from src.layer.nsdiff_utils import (
    EPS,
    extract,
    calc_gammas,
    adapt_terminal_start,
    p_sample_prior_to_terminal,
    p_sample_t_1to0_pe,
)


def _lowpass_time(y, kernel):
    kernel = max(1, int(kernel))
    if kernel <= 1:
        return y
    pad_left = kernel // 2
    pad_right = kernel - 1 - pad_left
    y_cf = y.transpose(1, 2)
    return F.avg_pool1d(
        F.pad(y_cf, (pad_left, pad_right), mode="replicate"),
        kernel_size=kernel,
        stride=1,
    ).transpose(1, 2)


def _to_patches(y, patch_len):
    bsz, horizon, channels = y.shape
    patch_len = max(1, int(patch_len))
    n_patches = max(1, (horizon + patch_len - 1) // patch_len)
    pad_len = n_patches * patch_len - horizon
    if pad_len > 0:
        y = F.pad(y.transpose(1, 2), (0, pad_len), mode="replicate").transpose(1, 2)
    return y.reshape(bsz, n_patches, patch_len, channels), horizon


def _from_patches(patches, horizon):
    bsz, n_patches, patch_len, channels = patches.shape
    return patches.reshape(bsz, n_patches * patch_len, channels)[:, :horizon, :]


def _time_weight(t, n_steps, start_ratio, strength, time_power):
    start_step = max(1, int(round(float(n_steps) * float(start_ratio))))
    if int(t) > start_step:
        return 0.0
    progress = 1.0 - (float(max(int(t) - 1, 0)) / float(start_step))
    progress = min(1.0, max(0.0, progress))
    return float(strength) * (progress ** float(time_power))


def _patchwise_rescale_eps(
    eps_theta,
    eps_eff,
    t,
    n_steps,
    patch_len,
    strength,
    start_ratio,
    time_power,
    scale_min,
    scale_max,
    gate_tau,
    gate_k,
):
    base = _time_weight(t, n_steps, start_ratio, strength, time_power)
    if base == 0.0:
        return eps_theta

    eps_p, horizon = _to_patches(eps_theta, patch_len)
    eff_p, _ = _to_patches(eps_eff, patch_len)
    eps_rms = eps_p.square().mean(dim=2, keepdim=True).sqrt().clamp_min(EPS)
    eff_rms = eff_p.square().mean(dim=2, keepdim=True).sqrt().clamp_min(EPS)

    raw_scale = (eff_rms / eps_rms).clamp(float(scale_min), float(scale_max))
    mismatch = (raw_scale - 1.0).abs()
    if float(gate_tau) < 0.0:
        gate = torch.ones_like(mismatch)
    else:
        gate = torch.sigmoid(float(gate_k) * (mismatch - float(gate_tau)))
    scale = 1.0 + base * gate * (raw_scale - 1.0)
    return _from_patches(eps_p * scale, horizon)


@torch.no_grad()
def p_sample_pe_eps_amp(
    model, x, x_mark, y, y_0_hat, gx, y_T_mean, t,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled_all, betas_bar_all, betas_tiled_m_1_all, betas_bar_m_1_all,
    patch_len=48, lowpass_kernel=25, strength=0.5, start_ratio=1.0,
    time_power=1.0, scale_min=0.5, scale_max=1.5, gate_tau=0.05, gate_k=8.0,
):
    device = next(model.parameters()).device
    t_tensor = torch.tensor([t], device=device)

    eps_theta, sigma_theta = model(x, x_mark, y, y_0_hat, gx, t_tensor)
    eps_theta = eps_theta.to(device).detach()
    sigma_theta = sigma_theta.to(device).detach()

    z = torch.randn_like(y)
    sqrt_one_minus_alpha_bar_t = extract(one_minus_alphas_bar_sqrt, t_tensor, y)
    sqrt_alpha_bar_t = (1 - sqrt_one_minus_alpha_bar_t.square()).sqrt()
    betas_bar = extract(betas_bar_all, t_tensor, y)
    noise_std = torch.sqrt((betas_bar * gx).clamp_min(EPS))

    y0_raw = (
        y - (1.0 - sqrt_alpha_bar_t) * y_T_mean - eps_theta * noise_std
    ) / sqrt_alpha_bar_t.clamp_min(EPS)
    y0_anchor = _lowpass_time(y0_raw, lowpass_kernel)
    eps_eff = (
        y - (1.0 - sqrt_alpha_bar_t) * y_T_mean - sqrt_alpha_bar_t * y0_anchor
    ) / noise_std.clamp_min(EPS)
    eps_proj = _patchwise_rescale_eps(
        eps_theta, eps_eff, t, int(model.num_timesteps), patch_len,
        strength, start_ratio, time_power, scale_min, scale_max, gate_tau, gate_k,
    )
    y0_proj = (
        y - (1.0 - sqrt_alpha_bar_t) * y_T_mean - eps_proj * noise_std
    ) / sqrt_alpha_bar_t.clamp_min(EPS)

    gamma_0, gamma_1, gamma_2 = calc_gammas(
        alphas, alphas_cumprod, alphas_cumprod_sum, alpha_bar_prev,
        alphas_cumprod_sum_prev, betas_tiled_m_1_all, betas_bar_m_1_all,
        gx, gx, t_tensor,
    )
    mean = gamma_0 * y0_proj + gamma_1 * y + gamma_2 * y_T_mean
    return mean.to(device) + torch.sqrt(sigma_theta.clamp_min(EPS)) * z.to(device)


@torch.no_grad()
def p_sample_loop_pe_eps_amp(
    model, x, x_mark, y_0_hat, gx, y_T_mean, n_steps,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    patch_len=48, lowpass_kernel=25, strength=0.5, start_ratio=1.0,
    time_power=1.0, scale_min=0.5, scale_max=1.5, gate_tau=0.05, gate_k=8.0,
    terminal_adapter=None, terminal_start_scale=1.0,
    prior_terminal_bridge=None, virtual_prior_step=False,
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

    y_p_seq = [cur_y]
    for t in reversed(range(1, n_steps)):
        cur_y = p_sample_pe_eps_amp(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean, t,
            alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
            alpha_bar_prev, alphas_cumprod_sum_prev,
            betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
            patch_len=patch_len, lowpass_kernel=lowpass_kernel,
            strength=strength, start_ratio=start_ratio, time_power=time_power,
            scale_min=scale_min, scale_max=scale_max, gate_tau=gate_tau, gate_k=gate_k,
        )
        y_p_seq.append(cur_y)
    assert len(y_p_seq) == n_steps

    y_0 = p_sample_t_1to0_pe(
        model, x, x_mark, y_p_seq[-1], y_0_hat, gx, y_T_mean,
        one_minus_alphas_bar_sqrt, alphas, alphas_cumprod, alphas_cumprod_sum,
        alpha_bar_prev, alphas_cumprod_sum_prev,
        betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    )
    y_p_seq.append(y_0)
    return y_p_seq
