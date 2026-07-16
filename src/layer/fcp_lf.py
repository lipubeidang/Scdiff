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


def _time_bell(t, n_steps, power):
    if n_steps <= 1:
        return 1.0
    rho = 1.0 - float(t) / float(n_steps - 1)
    rho = min(1.0, max(0.0, rho))
    return float(torch.sin(torch.tensor(rho) * torch.pi).item()) ** float(power)


def _patchwise_project_eps(
    eps_theta,
    eps_eff,
    t,
    n_steps,
    patch_len,
    strength,
    time_power,
    clip_ratio,
    gate_tau,
    gate_k,
):
    base = float(strength) * _time_bell(t, n_steps, time_power)
    if base == 0.0:
        return eps_theta

    diff = eps_eff - eps_theta
    diff_p, horizon = _to_patches(diff, patch_len)
    eps_p, _ = _to_patches(eps_theta, patch_len)

    diff_rms = diff_p.square().mean(dim=2, keepdim=True).sqrt()
    eps_rms = eps_p.square().mean(dim=2, keepdim=True).sqrt().clamp_min(EPS)
    mismatch = diff_rms / eps_rms

    if float(gate_tau) < 0.0:
        gate = torch.ones_like(mismatch)
    else:
        gate = torch.sigmoid(float(gate_k) * (mismatch - float(gate_tau)))

    if float(clip_ratio) > 0.0:
        max_abs = float(clip_ratio) * eps_rms
        diff_p = diff_p.clamp(-max_abs, max_abs)

    corrected = eps_p + base * gate * diff_p
    return _from_patches(corrected, horizon)


@torch.no_grad()
def p_sample_pe_fcp_lf(
    model, x, x_mark, y, y_0_hat, gx, y_T_mean, t,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled_all, betas_bar_all, betas_tiled_m_1_all, betas_bar_m_1_all,
    patch_len=48, lowpass_kernel=25, strength=0.1, time_power=1.0,
    clip_ratio=0.5, gate_tau=0.2, gate_k=8.0,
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
    eps_proj = _patchwise_project_eps(
        eps_theta, eps_eff, t, int(model.num_timesteps),
        patch_len, strength, time_power, clip_ratio, gate_tau, gate_k,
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
def p_sample_loop_pe_fcp_lf(
    model, x, x_mark, y_0_hat, gx, y_T_mean, n_steps,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    patch_len=48, lowpass_kernel=25, strength=0.1, time_power=1.0,
    clip_ratio=0.5, gate_tau=0.2, gate_k=8.0,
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
        cur_y = p_sample_pe_fcp_lf(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean, t,
            alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
            alpha_bar_prev, alphas_cumprod_sum_prev,
            betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
            patch_len=patch_len, lowpass_kernel=lowpass_kernel,
            strength=strength, time_power=time_power,
            clip_ratio=clip_ratio, gate_tau=gate_tau, gate_k=gate_k,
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
