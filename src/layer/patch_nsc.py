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


def _highpass(y, kernel_size):
    kernel_size = int(kernel_size)
    if kernel_size <= 1:
        return y
    if kernel_size % 2 == 0:
        kernel_size += 1
    pad = kernel_size // 2
    y_cf = y.transpose(1, 2)
    smooth = F.avg_pool1d(F.pad(y_cf, (pad, pad), mode="replicate"), kernel_size, stride=1)
    return y - smooth.transpose(1, 2)


def _patch_energy(y, patch_len):
    bsz, horizon, channels = y.shape
    patch_len = max(1, int(patch_len))
    n_patches = max(1, (horizon + patch_len - 1) // patch_len)
    pad_len = n_patches * patch_len - horizon
    if pad_len > 0:
        y = F.pad(y.transpose(1, 2), (0, pad_len), mode="replicate").transpose(1, 2)
    patches = y.reshape(bsz, n_patches, patch_len, channels)
    return patches.square().mean(dim=2)


def _expand_patch_values(values, horizon, patch_len):
    expanded = values.repeat_interleave(max(1, int(patch_len)), dim=1)
    if expanded.shape[1] < horizon:
        expanded = F.pad(expanded.transpose(1, 2), (0, horizon - expanded.shape[1]), mode="replicate").transpose(1, 2)
    return expanded[:, :horizon, :]


def _smooth_patch_values(values):
    if values.shape[1] <= 2:
        return values
    v = values.transpose(1, 2)
    v = F.avg_pool1d(F.pad(v, (1, 1), mode="replicate"), kernel_size=3, stride=1)
    return v.transpose(1, 2)


def patch_noise_energy(y_t, f_phi, gx, patch_len=24, highpass_kernel=9):
    residual = (y_t - f_phi) / torch.sqrt(gx.clamp_min(EPS))
    residual_hf = _highpass(residual, highpass_kernel)
    return _patch_energy(residual_hf, patch_len)


@torch.no_grad()
def build_patch_nsc_reference(model, f_phi, gx, y0, patch_len=24, highpass_kernel=9, n_draws=4):
    """Reference forward-manifold patch noise energy, shaped (T, P, C)."""
    device = gx.device
    T = int(model.num_timesteps)
    ref = []
    for t in range(T):
        t_idx = torch.full((y0.shape[0],), t, device=device, dtype=torch.long)
        sqrt_alpha_bar = extract(model.alphas_bar_sqrt, t_idx, y0)
        betas_bar = extract(model.betas_bar, t_idx, y0)
        mean_t = sqrt_alpha_bar * y0 + (1.0 - sqrt_alpha_bar) * f_phi
        var_t = (betas_bar * gx).clamp_min(EPS)
        acc = 0.0
        for _ in range(max(1, int(n_draws))):
            y_t = mean_t + torch.sqrt(var_t) * torch.randn_like(y0)
            acc = acc + patch_noise_energy(y_t, f_phi, gx, patch_len, highpass_kernel).mean(dim=0)
        ref.append(acc / max(1, int(n_draws)))
    return torch.stack(ref, dim=0).clamp_min(EPS)


def patch_nsc_scale(cur_y, f_phi, gx, ref, t, patch_len=24, highpass_kernel=9, gain=0.1, max_scale=0.2):
    cur = patch_noise_energy(cur_y, f_phi, gx, patch_len, highpass_kernel)
    ref_t = ref[int(t)].to(cur.device).unsqueeze(0)
    mismatch = torch.log(cur.clamp_min(EPS)) - torch.log(ref_t.clamp_min(EPS))
    scale_patch = 1.0 + float(gain) * torch.tanh(mismatch)
    scale_patch = scale_patch.clamp(1.0 - float(max_scale), 1.0 + float(max_scale))
    scale_patch = _smooth_patch_values(scale_patch)
    return _expand_patch_values(scale_patch, cur_y.shape[1], patch_len)


@torch.no_grad()
def p_sample_pe_patch_nsc(
    model, x, x_mark, y, y_0_hat, gx, y_T_mean, t,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled_all, betas_bar_all, betas_tiled_m_1_all, betas_bar_m_1_all,
    patch_ref, patch_len=24, highpass_kernel=9, gain=0.1, max_scale=0.2,
):
    device = next(model.parameters()).device
    t_tensor = torch.tensor([t], device=device)

    eps_theta, sigma_theta = model(x, x_mark, y, y_0_hat, gx, t_tensor)
    eps_theta = eps_theta.to(device).detach()
    sigma_theta = sigma_theta.to(device).detach()

    eps_scale = patch_nsc_scale(
        y, y_T_mean, gx, patch_ref, t,
        patch_len=patch_len, highpass_kernel=highpass_kernel,
        gain=gain, max_scale=max_scale,
    )
    eps_theta = eps_theta * eps_scale

    z = torch.randn_like(y)
    sqrt_one_minus_alpha_bar_t = extract(one_minus_alphas_bar_sqrt, t_tensor, y)
    sqrt_alpha_bar_t = (1 - sqrt_one_minus_alpha_bar_t.square()).sqrt()
    betas_bar = extract(betas_bar_all, t_tensor, y)
    noise = betas_bar * gx

    y_0_reparam = 1 / sqrt_alpha_bar_t * (
        y - (1 - sqrt_alpha_bar_t) * y_T_mean - eps_theta * torch.sqrt(noise)
    )
    gamma_0, gamma_1, gamma_2 = calc_gammas(
        alphas, alphas_cumprod, alphas_cumprod_sum, alpha_bar_prev,
        alphas_cumprod_sum_prev, betas_tiled_m_1_all, betas_bar_m_1_all,
        gx, gx, t_tensor,
    )
    y_t_m_1_hat = gamma_0 * y_0_reparam + gamma_1 * y + gamma_2 * y_T_mean
    return y_t_m_1_hat.to(device) + torch.sqrt(sigma_theta) * z.to(device)


@torch.no_grad()
def p_sample_loop_pe_patch_nsc(
    model, x, x_mark, y_0_hat, gx, y_T_mean, n_steps,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    patch_ref, patch_len=24, highpass_kernel=9, gain=0.1, max_scale=0.2,
    start_ratio=0.5, terminal_adapter=None, terminal_start_scale=1.0,
    prior_terminal_bridge=None, virtual_prior_step=False,
):
    device = next(model.parameters()).device
    patch_ref = patch_ref.to(device)
    cur_y = adapt_terminal_start(
        y_T_mean, gx, terminal_adapter, terminal_start_scale, prior_terminal_bridge
    ).to(device)
    if virtual_prior_step:
        cur_y = p_sample_prior_to_terminal(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean,
            n_steps, torch.sqrt(alphas_cumprod), betas_bar,
        )

    start_step = max(1, int(round(float(n_steps) * float(start_ratio))))
    y_p_seq = [cur_y]
    for t in reversed(range(1, n_steps)):
        if t <= start_step:
            cur_y = p_sample_pe_patch_nsc(
                model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean, t,
                alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
                alpha_bar_prev, alphas_cumprod_sum_prev,
                betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
                patch_ref, patch_len, highpass_kernel, gain, max_scale,
            )
        else:
            from src.layer.nsdiff_utils import p_sample_pe
            cur_y = p_sample_pe(
                model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean, t,
                alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
                alpha_bar_prev, alphas_cumprod_sum_prev,
                betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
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
