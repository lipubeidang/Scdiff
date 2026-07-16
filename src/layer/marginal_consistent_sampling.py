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


def _standardize_residual(residual, target_std, mode, group_size=1):
    mode = str(mode).strip().lower()
    if mode in ("none", "off", "0"):
        return residual
    if mode in (
        "ensemble", "group", "egmc", "ensemble_mean", "ensemble_scale"
    ):
        group_size = int(group_size)
        if group_size <= 1:
            return residual
        if residual.shape[0] % group_size != 0:
            raise ValueError(
                f"ensemble MC requires batch {residual.shape[0]} divisible "
                f"by group_size={group_size}"
            )
        batch_size = residual.shape[0] // group_size
        grouped = residual.reshape(batch_size, group_size, *residual.shape[1:])
        grouped_std = target_std.reshape(batch_size, group_size, *target_std.shape[1:])
        innovation = grouped / grouped_std.clamp_min(EPS)
        innovation_mean = innovation.mean(dim=1, keepdim=True)
        centered = innovation - innovation_mean
        if mode == "ensemble_mean":
            projected = centered
        else:
            innovation_std = centered.std(
                dim=1, keepdim=True, unbiased=False
            ).clamp_min(EPS)
            scaled = centered / innovation_std
            projected = innovation_mean + scaled \
                if mode == "ensemble_scale" else scaled
        return (projected * grouped_std).reshape_as(residual)
    dims = (1, 2) if mode in ("sample", "global") else (1,)
    residual = residual - residual.mean(dim=dims, keepdim=True)
    std = residual.std(dim=dims, keepdim=True, unbiased=False).clamp_min(EPS)
    tgt = target_std
    if mode in ("sample", "global"):
        tgt = target_std.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(EPS)
    return residual / std * tgt


def _moving_average_time(x, kernel):
    kernel = int(kernel)
    if kernel <= 1:
        return torch.zeros_like(x)
    if kernel % 2 == 0:
        kernel += 1
    pad = kernel // 2
    x_ch = x.transpose(1, 2)
    smooth = F.avg_pool1d(
        F.pad(x_ch, (pad, pad), mode="replicate"),
        kernel_size=kernel,
        stride=1,
    )
    return smooth.transpose(1, 2)


def _remove_lag_acf(z, strength=0.0, lag=1):
    strength = float(strength)
    lag = int(lag)
    if strength <= 0.0 or lag <= 0 or z.shape[1] <= lag:
        return z
    prev = z[:, :-lag, :]
    cur = z[:, lag:, :]
    rho = (cur * prev).mean(dim=1, keepdim=True) / prev.square().mean(dim=1, keepdim=True).clamp_min(EPS)
    rho = rho.clamp(-0.95, 0.95)
    pred = torch.zeros_like(z)
    pred[:, lag:, :] = rho * prev
    return z - min(max(strength, 0.0), 1.0) * pred


def _project_structured_noise(
    residual,
    target_std,
    norm_mode,
    lowpass_strength=0.0,
    lowpass_kernel=25,
    acf_strength=0.0,
    acf_lag=1,
    error_basis=None,
    error_strength=0.0,
    error_topk=0,
    error_gate=1.0,
    group_size=1,
):
    z = residual / target_std.clamp_min(EPS)
    lp_strength = min(max(float(lowpass_strength), 0.0), 1.0)
    if lp_strength > 0.0:
        z = z - lp_strength * _moving_average_time(z, int(lowpass_kernel))
    z = _remove_lag_acf(z, strength=float(acf_strength), lag=int(acf_lag))
    err_strength = min(max(float(error_strength), 0.0), 1.0)
    if err_strength > 0.0 and error_basis is not None:
        basis = error_basis.to(device=z.device, dtype=z.dtype)
        basis = basis.reshape(basis.shape[0], -1)
        if int(error_topk) > 0:
            basis = basis[: int(error_topk)]
        flat = z.reshape(z.shape[0], -1)
        if basis.numel() > 0 and basis.shape[1] == flat.shape[1]:
            basis = basis / basis.norm(dim=1, keepdim=True).clamp_min(EPS)
            coeff = flat @ basis.transpose(0, 1)
            delta = coeff @ basis
            z = z - err_strength * min(max(float(error_gate), 0.0), 1.0) * delta.reshape_as(z)
    return _standardize_residual(
        z * target_std, target_std, norm_mode, group_size=group_size
    )


@torch.no_grad()
def p_sample_pe_marginal_consistent(
    model, x, x_mark, y, y_0_hat, gx, y_T_mean, t,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled_all, betas_bar_all, betas_tiled_m_1_all, betas_bar_m_1_all,
    strength=0.0, norm_mode="channel", x0_anchor=None, x0_smooth=0.0,
    struct_lowpass_strength=0.0, struct_lowpass_kernel=25,
    struct_acf_strength=0.0, struct_acf_lag=1,
    error_basis=None, error_subspace_strength=0.0, error_subspace_topk=0,
    error_subspace_time_gate=True,
    group_size=1,
    ensemble_strength=0.0,
    ensemble_mode="ensemble",
):
    """gx-only reverse step with marginal-consistency projection.

    Baseline p_sample_pe obtains x0_reparam from the model and samples a
    posterior state. The projection below asks whether that sampled state is
    still compatible with the training marginal q(x_{t-1}|x0_reparam). It only
    changes the output state; the denoiser, schedule, and learned variance are
    untouched.
    """
    device = next(model.parameters()).device
    t_tensor = torch.tensor([t], device=device)

    eps_theta, sigma_theta = model(x, x_mark, y, y_0_hat, gx, t_tensor)
    eps_theta = eps_theta.to(device).detach()
    sigma_theta = sigma_theta.to(device).detach()

    z = torch.randn_like(y)
    sqrt_one_minus_alpha_bar_t = extract(one_minus_alphas_bar_sqrt, t_tensor, y)
    sqrt_alpha_bar_t = (1 - sqrt_one_minus_alpha_bar_t.square()).sqrt()
    betas_bar = extract(betas_bar_all, t_tensor, y)
    noise = betas_bar * gx

    y_0_reparam = 1 / sqrt_alpha_bar_t.clamp_min(EPS) * (
        y - (1 - sqrt_alpha_bar_t) * y_T_mean - eps_theta * torch.sqrt(noise.clamp_min(EPS))
    )
    if x0_anchor is not None and float(x0_smooth) > 0.0:
        smooth = min(max(float(x0_smooth), 0.0), 1.0)
        y_0_used = (1.0 - smooth) * y_0_reparam + smooth * x0_anchor
    else:
        y_0_used = y_0_reparam
    gamma_0, gamma_1, gamma_2 = calc_gammas(
        alphas, alphas_cumprod, alphas_cumprod_sum, alpha_bar_prev,
        alphas_cumprod_sum_prev, betas_tiled_m_1_all, betas_bar_m_1_all,
        gx, gx, t_tensor,
    )
    y_t_m_1_hat = gamma_0 * y_0_used + gamma_1 * y + gamma_2 * y_T_mean
    y_raw = y_t_m_1_hat.to(device) + torch.sqrt(sigma_theta.clamp_min(EPS)) * z.to(device)

    w = float(strength)
    if w <= 0.0:
        return y_raw, y_0_used.detach()

    t_prev = torch.full((y.shape[0],), max(int(t) - 1, 0), device=device, dtype=torch.long)
    sqrt_alpha_bar_prev = extract(torch.sqrt(alphas_cumprod), t_prev, y)
    betas_bar_prev = extract(betas_bar_all, t_prev, y)
    marginal_mean = sqrt_alpha_bar_prev * y_0_used + (1.0 - sqrt_alpha_bar_prev) * y_T_mean
    target_std = torch.sqrt((betas_bar_prev * gx).clamp_min(EPS))
    if bool(error_subspace_time_gate):
        signal = sqrt_alpha_bar_prev.mean()
        noise_scale = target_std.mean()
        error_gate = signal / (signal + noise_scale).clamp_min(EPS)
    else:
        error_gate = 1.0

    residual = y_raw - marginal_mean
    residual = _project_structured_noise(
        residual, target_std, norm_mode,
        lowpass_strength=struct_lowpass_strength,
        lowpass_kernel=struct_lowpass_kernel,
        acf_strength=struct_acf_strength,
        acf_lag=struct_acf_lag,
        error_basis=error_basis,
        error_strength=error_subspace_strength,
        error_topk=error_subspace_topk,
        error_gate=float(error_gate),
        group_size=int(group_size),
    )
    y_projected = marginal_mean + residual
    y_corrected = y_raw + min(max(w, 0.0), 1.0) * (y_projected - y_raw)

    ensemble_weight = min(max(float(ensemble_strength), 0.0), 1.0)
    if ensemble_weight > 0.0 and int(group_size) > 1:
        corrected_residual = y_corrected - marginal_mean
        ensemble_residual = _standardize_residual(
            corrected_residual, target_std, str(ensemble_mode),
            group_size=int(group_size)
        )
        ensemble_projected = marginal_mean + ensemble_residual
        y_corrected = y_corrected + ensemble_weight * (
            ensemble_projected - y_corrected
        )
    return y_corrected, y_0_used.detach()


@torch.no_grad()
def p_sample_loop_pe_marginal_consistent(
    model, x, x_mark, y_0_hat, gx, y_T_mean, n_steps,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    strength=0.0, norm_mode="channel", start_ratio=1.0, x0_smooth=0.0,
    time_power=0.0, final_x0_smooth=0.0,
    struct_lowpass_strength=0.0, struct_lowpass_kernel=25,
    struct_acf_strength=0.0, struct_acf_lag=1,
    error_basis=None, error_subspace_strength=0.0, error_subspace_topk=0,
    error_subspace_time_gate=True,
    group_size=1,
    ensemble_strength=0.0,
    ensemble_mode="ensemble",
    terminal_adapter=None, terminal_start_scale=1.0, prior_terminal_bridge=None,
    virtual_prior_step=False,
):
    """Sample with per-step trajectory alignment to the training marginal.

    The denoiser is still called exactly as in the gx-only sampler. After each
    reverse transition x_t -> x_{t-1}, the sampled state is softly projected
    toward the forward marginal q(x_{t-1}|x0_hat, f_phi, g_psi) that the model
    saw during training. This acts on the whole denoising trajectory, not only
    on the endpoint prior f/g or the final x0 estimate.
    """
    device = next(model.parameters()).device
    cur_y = adapt_terminal_start(
        y_T_mean, gx, terminal_adapter, terminal_start_scale, prior_terminal_bridge
    ).to(device)
    if virtual_prior_step:
        cur_y = p_sample_prior_to_terminal(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean,
            n_steps, torch.sqrt(alphas_cumprod), betas_bar,
        )

    start_step = max(1, int(round(float(n_steps) * float(start_ratio))))
    base_strength = min(max(float(strength), 0.0), 1.0)
    time_power = float(time_power)
    y_p_seq = [cur_y]
    x0_anchor = None
    for t in reversed(range(1, n_steps)):
        if t <= start_step:
            if time_power > 0.0:
                late_frac = 1.0 - (float(max(t - 1, 0)) / float(max(start_step, 1)))
                step_strength = base_strength * (late_frac ** time_power)
            else:
                step_strength = base_strength
        else:
            step_strength = 0.0
        cur_y, x0_anchor = p_sample_pe_marginal_consistent(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean, t,
            alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
            alpha_bar_prev, alphas_cumprod_sum_prev,
            betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
            strength=step_strength, norm_mode=norm_mode,
            x0_anchor=x0_anchor, x0_smooth=float(x0_smooth),
            struct_lowpass_strength=float(struct_lowpass_strength),
            struct_lowpass_kernel=int(struct_lowpass_kernel),
            struct_acf_strength=float(struct_acf_strength),
            struct_acf_lag=int(struct_acf_lag),
            error_basis=error_basis,
            error_subspace_strength=float(error_subspace_strength),
            error_subspace_topk=int(error_subspace_topk),
            error_subspace_time_gate=bool(error_subspace_time_gate),
            group_size=int(group_size),
            ensemble_strength=float(ensemble_strength),
            ensemble_mode=str(ensemble_mode),
        )
        y_p_seq.append(cur_y)
    assert len(y_p_seq) == n_steps

    y_0 = p_sample_t_1to0_pe(
        model, x, x_mark, y_p_seq[-1], y_0_hat, gx, y_T_mean,
        one_minus_alphas_bar_sqrt, alphas, alphas_cumprod, alphas_cumprod_sum,
        alpha_bar_prev, alphas_cumprod_sum_prev,
        betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    )
    if x0_anchor is not None and float(final_x0_smooth) > 0.0:
        smooth = min(max(float(final_x0_smooth), 0.0), 1.0)
        y_0 = (1.0 - smooth) * y_0 + smooth * x0_anchor
    y_p_seq.append(y_0)
    return y_p_seq
