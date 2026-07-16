import math
import torch
import numpy as np
import torch.nn.functional as F

EPS = 10e-8


def make_beta_schedule(schedule="linear", num_timesteps=1000, start=1e-5, end=1e-2):
    if schedule == "linear":
        betas = torch.linspace(start, end, num_timesteps)
    elif schedule == "const":
        betas = end * torch.ones(num_timesteps)
    elif schedule == "quad":
        betas = torch.linspace(start ** 0.5, end ** 0.5, num_timesteps) ** 2
    elif schedule == "jsd":
        betas = 1.0 / torch.linspace(num_timesteps, 1, num_timesteps)
    elif schedule == "sigmoid":
        betas = torch.linspace(-6, 6, num_timesteps)
        betas = torch.sigmoid(betas) * (end - start) + start
    elif schedule == "cosine" or schedule == "cosine_reverse":
        max_beta = 0.999
        cosine_s = 0.008
        betas = torch.tensor(
            [min(1 - (math.cos(((i + 1) / num_timesteps + cosine_s) / (1 + cosine_s) * math.pi / 2) ** 2) / (
                    math.cos((i / num_timesteps + cosine_s) / (1 + cosine_s) * math.pi / 2) ** 2), max_beta) for i in
             range(num_timesteps)])
        if schedule == "cosine_reverse":
            betas = betas.flip(0)  # starts at max_beta then decreases fast
    elif schedule == "cosine_anneal":
        betas = torch.tensor(
            [start + 0.5 * (end - start) * (1 - math.cos(t / (num_timesteps - 1) * math.pi)) for t in
             range(num_timesteps)])
    return betas


def extract(input, t, x):
    shape = x.shape
    out = torch.gather(input, 0, t.to(input.device))
    reshape = [t.shape[0]] + [1] * (len(shape) - 1)
    return out.reshape(*reshape)

def cal_sigma12(alphas,alphas_cumprod,alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled_m_1, betas_bar_m_1, gx, y_sigma, t):
    
    at = extract(alphas, t, gx)
    at_bar = extract(alphas_cumprod, t, gx)
    # at_bar_prev = extract(alpha_bar_prev, t, gx)
    at_tilde = extract(alphas_cumprod_sum, t, gx)
    b_tilde_m_1 = extract(betas_tiled_m_1, t, gx)
    b_bar_m_1 = extract(betas_bar_m_1, t, gx)
    # at_tilde_prev = extract(alphas_cumprod_sum_prev, t, gx)

    Sigma_1 = (1 - at)**2*gx + at*(1 - at)*y_sigma 
    Sigma_2 = (b_bar_m_1 - b_tilde_m_1)*gx + b_tilde_m_1*y_sigma
    # sigma_tilde = (Sigma_1*Sigma_2)/(at * Sigma_2 + Sigma_1)
    # # mu_tilde = (Sigma_1*Sigma_2)/(at * Sigma_2 + Sigma_1)
    # Sigma_1 = 1 - at
    # Sigma_2 = 1 - at_bar_prev
    return at, at_bar, at_tilde, Sigma_1, Sigma_2

def cal_forward_noise(betas_tiled, betas_bar, gx, y_sigma, t):
    b_bar_t =  extract(betas_bar, t, gx)
    b_tilded_t =  extract(betas_tiled, t, gx)
    
    noise = (b_bar_t - b_tilded_t)*gx + b_tilded_t*y_sigma
    assert (noise >= 0).all()
    return noise

def cal_forward_noise_full(betas_tiled, full_gt, gx, y_sigma, t):
    full_gt_t =  extract(full_gt, t, gx)
    b_tilded_t =  extract(betas_tiled, t, gx)
    
    noise = (full_gt_t)*gx + b_tilded_t*y_sigma
    assert (noise >= 0).all()
    return noise


def cal_sigma_tilde(alphas,alphas_cumprod,alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled_m_1, betas_bar_m_1, gx, y_sigma, t):
    at, at_bar, at_tilde, Sigma_1, Sigma_2 = cal_sigma12(alphas,alphas_cumprod,alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled_m_1, betas_bar_m_1, gx, y_sigma, t)
    sigma_tilde = (Sigma_1*Sigma_2)/(at * Sigma_2 + Sigma_1)
    return sigma_tilde

def calc_gammas(alphas,alphas_cumprod,alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled_m_1, betas_bar_m_1, gx, y_sigma, t):
    at, at_bar, at_tilde, Sigma_1, Sigma_2 = cal_sigma12(alphas,alphas_cumprod,alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled_m_1, betas_bar_m_1, gx, y_sigma, t)
    
    alpha_bar_t_m_1 = extract(alpha_bar_prev, t, gx)
    sqrt_alpha_t = at.sqrt()
    sqrt_alpha_bar_t_m_1 = alpha_bar_t_m_1.sqrt()
    
    at_s1_s2 = at*Sigma_2 + Sigma_1
    
    gamma_0 = sqrt_alpha_bar_t_m_1*Sigma_1/at_s1_s2
    gamma_1 = sqrt_alpha_t*Sigma_2/at_s1_s2
    gamma_2 = ((sqrt_alpha_t*(at - 1))*Sigma_2 + (1 - sqrt_alpha_bar_t_m_1)*Sigma_1)/at_s1_s2
    return gamma_0, gamma_1, gamma_2


# Forward functions
def q_sample(y, y_0_hat, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, t, noise=None):
    """
    y_0_hat: prediction of pre-trained guidance model; can be extended to represent
        any prior mean setting at timestep T.
    """
    if noise is None:
        noise = torch.randn_like(y).to(y.device)
    sqrt_alpha_bar_t = extract(alphas_bar_sqrt, t, y)
    sqrt_one_minus_alpha_bar_t = extract(one_minus_alphas_bar_sqrt, t, y)
    # q(y_t | y_0, x)
    y_t = sqrt_alpha_bar_t * y + (1 - sqrt_alpha_bar_t) * y_0_hat + noise
    return y_t


def adapt_terminal_start(
    y_T_mean,
    gx,
    terminal_adapter=None,
    terminal_start_scale=1.0,
    prior_terminal_bridge=None,
    x_context=None,
):
    z = torch.randn_like(y_T_mean)
    scale = float(terminal_start_scale)
    y_T_prior = y_T_mean + scale * torch.sqrt(gx.clamp_min(EPS)) * z
    if prior_terminal_bridge is not None:
        with torch.no_grad():
            bridge_variance = (scale * scale) * gx
            # New PRIDGE variants can consume historical context; older
            # checkpoints/classes keep their original three-argument API.
            if hasattr(prior_terminal_bridge, "context_channels"):
                bridge_context = (
                    x_context
                    if getattr(prior_terminal_bridge, "context_channels", None)
                    is not None
                    else None
                )
                return prior_terminal_bridge(
                    y_T_prior,
                    y_T_mean,
                    bridge_variance,
                    context=bridge_context,
                )
            return prior_terminal_bridge(y_T_prior, y_T_mean, bridge_variance)
    if terminal_adapter is None:
        return y_T_prior
    with torch.no_grad():
        delta_T = terminal_adapter(y_T_prior, y_T_mean, gx)
    return y_T_prior + delta_T


def _lowpass_time(y, kernel_size):
    kernel_size = int(kernel_size)
    if kernel_size <= 1:
        return y
    if kernel_size % 2 == 0:
        kernel_size += 1
    pad = kernel_size // 2
    y_ch_first = y.transpose(1, 2)
    y_pad = F.pad(y_ch_first, (pad, pad), mode="replicate")
    y_lp = F.avg_pool1d(y_pad, kernel_size=kernel_size, stride=1)
    return y_lp.transpose(1, 2)


def _linear_history_anchor(x_context, horizon):
    last = x_context[:, -1:, :]
    tail = x_context[:, -min(24, x_context.shape[1]):, :]
    if tail.shape[1] > 1:
        slope = (tail[:, -1:, :] - tail[:, :1, :]) / float(tail.shape[1] - 1)
    else:
        slope = torch.zeros_like(last)
    steps = torch.arange(1, horizon + 1, device=x_context.device, dtype=x_context.dtype)
    return last + steps.view(1, horizon, 1) * slope


def _history_trend_instability(x_context):
    tail_len = min(48, x_context.shape[1])
    tail = x_context[:, -tail_len:, :]
    if tail.shape[1] < 4:
        return torch.zeros_like(x_context[:, -1:, :])
    half = tail.shape[1] // 2
    prev = tail[:, :half, :]
    curr = tail[:, -half:, :]
    prev_slope = (prev[:, -1:, :] - prev[:, :1, :]) / float(max(prev.shape[1] - 1, 1))
    curr_slope = (curr[:, -1:, :] - curr[:, :1, :]) / float(max(curr.shape[1] - 1, 1))
    scale = tail.std(dim=1, keepdim=True, unbiased=False).clamp_min(EPS)
    return ((curr_slope - prev_slope).abs() / scale).clamp(0.0, 10.0)


def _history_highfreq_scale(x_context, kernel_size):
    tail = x_context[:, -min(96, x_context.shape[1]):, :]
    tail_lf = _lowpass_time(tail, min(int(kernel_size), max(1, tail.shape[1] // 2 * 2 - 1)))
    tail_hf = tail - tail_lf
    return tail_hf.std(dim=1, keepdim=True, unbiased=False).clamp_min(EPS)


def correct_epsilon_theta_temporal(
    eps_theta,
    y,
    x_context,
    y_T_mean,
    gx,
    sqrt_alpha_bar_t,
    noise_std,
    t,
    n_steps,
    temporal_eps_config=None,
):
    """Correct eps_theta through the clean estimate only.

    This targets the first mismatch term A_t * (x0_hat - x0). The correction is
    made in x0 space, then converted back to epsilon so the existing reverse
    sampler can be reused. The default path keeps the earlier effective
    late-stage low-frequency x0 correction, while optional high-frequency and
    noisy-state consistency terms only act as light constraints.
    """
    if temporal_eps_config is None:
        return eps_theta
    strength = float(temporal_eps_config.get("strength", 0.0))
    if strength <= 0.0:
        return eps_theta

    start_ratio = float(temporal_eps_config.get("start_ratio", 1.0))
    start_step = max(1, int(round(float(n_steps) * start_ratio)))
    if int(t) > start_step:
        return eps_theta

    time_power = float(temporal_eps_config.get("time_power", 1.0))
    time_mode = str(temporal_eps_config.get("time_mode", "late")).strip().lower()
    t_prev = max(int(t) - 1, 0)
    if time_mode in ("high", "startup", "early"):
        time_frac = float(max(int(t), 0)) / float(max(start_step - 1, 1))
    else:
        time_frac = 1.0 - (float(t_prev) / float(max(start_step, 1)))
    step_weight = strength * (min(1.0, max(0.0, time_frac)) ** time_power)
    if step_weight <= 0.0:
        return eps_theta

    lowpass_kernel = int(temporal_eps_config.get("lowpass_kernel", 25))
    boundary_weight = float(temporal_eps_config.get("boundary_weight", 0.5))
    prior_weight = float(temporal_eps_config.get("prior_weight", 0.5))
    raw_weight = float(temporal_eps_config.get("raw_weight", 1.0))
    highfreq_weight = float(temporal_eps_config.get("highfreq_weight", 0.25))
    smooth_weight = float(temporal_eps_config.get("smooth_weight", 0.0))
    hf_scale_min = float(temporal_eps_config.get("hf_scale_min", 0.5))
    hf_scale_max = float(temporal_eps_config.get("hf_scale_max", 1.5))
    correction_mode = str(temporal_eps_config.get("correction_mode", "legacy")).strip().lower()
    clip_ratio = float(temporal_eps_config.get("clip_ratio", 0.5))
    gate_tau = float(temporal_eps_config.get("gate_tau", 0.1))
    gate_k = float(temporal_eps_config.get("gate_k", 8.0))
    xt_tau = float(temporal_eps_config.get("xt_gate_tau", 1.0))
    xt_k = float(temporal_eps_config.get("xt_gate_k", 4.0))

    noise_std = noise_std.clamp_min(EPS)
    sqrt_alpha_bar_t = sqrt_alpha_bar_t.clamp_min(EPS)
    y0_raw = (
        y - (1.0 - sqrt_alpha_bar_t) * y_T_mean - eps_theta * noise_std
    ) / sqrt_alpha_bar_t

    horizon = y0_raw.shape[1]
    history_anchor = _linear_history_anchor(x_context, horizon)

    tail = x_context[:, -min(48, x_context.shape[1]):, :]
    hist_scale = tail.std(dim=1, keepdim=True, unbiased=False).clamp_min(EPS)

    if correction_mode in ("prior_shrinkage", "prior_shrink", "residual_shrinkage", "shrinkage"):
        y0_delta = y_T_mean - y0_raw
        if smooth_weight != 0.0:
            y0_delta = y0_delta + smooth_weight * (_lowpass_time(y0_raw, lowpass_kernel) - y0_raw)
        if clip_ratio > 0.0:
            max_delta = clip_ratio * hist_scale
            y0_delta = y0_delta.clamp(-max_delta, max_delta)
        y0_temporal = y0_raw + y0_delta
        eps_target = (
            y - (1.0 - sqrt_alpha_bar_t) * y_T_mean - sqrt_alpha_bar_t * y0_temporal
        ) / noise_std
        return eps_theta + step_weight * (eps_target - eps_theta)

    if correction_mode in ("legacy", "old", "baseline_delta"):
        boundary_profile = torch.linspace(
            1.0, 0.0, horizon, device=y0_raw.device, dtype=y0_raw.dtype
        ).view(1, horizon, 1)
        boundary_delta = (history_anchor[:, :1, :] - y0_raw[:, :1, :]) * boundary_profile
        boundary_delta = _lowpass_time(boundary_delta, lowpass_kernel)
        prior_delta = _lowpass_time(y_T_mean - y0_raw, lowpass_kernel)
        y0_delta = boundary_weight * boundary_delta + prior_weight * prior_delta
        mismatch = (y0_delta / hist_scale).square().mean(dim=(1, 2), keepdim=True).sqrt()
        if gate_tau < 0.0:
            gate = torch.ones_like(mismatch)
        else:
            gate = torch.sigmoid(gate_k * (mismatch - gate_tau))
        y0_temporal = y0_raw + y0_delta
        eps_target = (
            y - (1.0 - sqrt_alpha_bar_t) * y_T_mean - sqrt_alpha_bar_t * y0_temporal
        ) / noise_std
        eps_delta = eps_target - eps_theta
        if clip_ratio > 0.0:
            eps_rms = eps_theta.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(EPS)
            eps_delta = eps_delta.clamp(-clip_ratio * eps_rms, clip_ratio * eps_rms)
        return eps_theta + step_weight * gate * eps_delta

    raw_lf = _lowpass_time(y0_raw, lowpass_kernel)
    raw_hf = y0_raw - raw_lf

    hist_hf_scale = _history_highfreq_scale(x_context, lowpass_kernel)
    raw_hf_scale = raw_hf.std(dim=1, keepdim=True, unbiased=False).clamp_min(EPS)
    hf_scale = (hist_hf_scale / raw_hf_scale).clamp(hf_scale_min, hf_scale_max)
    hf_projected = raw_hf * (1.0 + highfreq_weight * (hf_scale - 1.0))

    if correction_mode in ("projection", "weighted", "fusion"):
        prior_lf = _lowpass_time(y_T_mean, lowpass_kernel)
        hist_lf = _lowpass_time(history_anchor, lowpass_kernel)
        trend_instability = _history_trend_instability(x_context)
        hist_rel = boundary_weight / (1.0 + trend_instability.square())
        if gx is None:
            prior_rel = torch.full_like(hist_rel, prior_weight)
        else:
            prior_uncertainty = gx.sqrt().clamp_min(EPS) / hist_scale
            prior_rel = prior_weight / (1.0 + prior_uncertainty.square())
        raw_rel = raw_weight / (1.0 + time_frac * (hist_scale / hist_scale.detach().mean().clamp_min(EPS)))
        raw_rel = raw_rel.expand_as(raw_lf)
        hist_rel = hist_rel.expand_as(raw_lf)
        prior_rel = prior_rel.expand_as(raw_lf)
        denom = (raw_rel + hist_rel + prior_rel).clamp_min(EPS)
        lf_projected = (raw_rel * raw_lf + hist_rel * hist_lf + prior_rel * prior_lf) / denom
        y0_temporal = lf_projected + hf_projected
    else:
        boundary_profile = torch.linspace(
            1.0, 0.0, horizon, device=y0_raw.device, dtype=y0_raw.dtype
        ).view(1, horizon, 1)
        boundary_delta = (history_anchor[:, :1, :] - y0_raw[:, :1, :]) * boundary_profile
        boundary_delta = _lowpass_time(boundary_delta, lowpass_kernel)
        prior_delta = _lowpass_time(y_T_mean - y0_raw, lowpass_kernel)
        lf_delta = boundary_weight * boundary_delta + prior_weight * prior_delta
        hf_delta = hf_projected - raw_hf
        y0_temporal = y0_raw + lf_delta + hf_delta
    y0_delta = y0_temporal - y0_raw

    if clip_ratio > 0.0:
        max_delta = clip_ratio * hist_scale
        y0_delta = y0_delta.clamp(-max_delta, max_delta)
        y0_temporal = y0_raw + y0_delta

    mismatch = (y0_delta / hist_scale).square().mean(dim=(1, 2), keepdim=True).sqrt()
    if gate_tau < 0.0:
        mismatch_gate = torch.ones_like(mismatch)
    else:
        mismatch_gate = torch.sigmoid(gate_k * (mismatch - gate_tau))

    eps_target = (
        y - (1.0 - sqrt_alpha_bar_t) * y_T_mean - sqrt_alpha_bar_t * y0_temporal
    ) / noise_std
    eps_delta = eps_target - eps_theta

    # Current noisy state consistency: if the projected x0 would require a very
    # large change in the implied noise code, reduce the correction rather than
    # forcing the chain off its current state.
    eps_delta_rms = eps_delta.square().mean(dim=(1, 2), keepdim=True).sqrt()
    if xt_tau < 0.0:
        xt_gate = torch.ones_like(eps_delta_rms)
    else:
        xt_gate = torch.sigmoid(xt_k * (xt_tau - eps_delta_rms))

    return eps_theta + step_weight * mismatch_gate * xt_gate * eps_delta


def lowfreq_posterior_correct(
    y_raw,
    y_anchor,
    x_context,
    t,
    n_steps,
    alphas_cumprod,
    weight=0.0,
    kernel_size=25,
    start_ratio=0.35,
    anchor_mode="prior",
):
    """Late-stage low-frequency posterior correction.

    Only the low-frequency component of (anchor - y_raw) is added back. This
    targets accumulated level/slope drift while leaving high-frequency sample
    details from the diffusion chain intact.
    """
    weight = float(weight)
    if weight <= 0.0:
        return y_raw

    start_step = max(1, int(round(float(n_steps) * float(start_ratio))))
    if int(t) > start_step:
        return y_raw

    t_prev = max(int(t) - 1, 0)
    t_idx = torch.full((y_raw.shape[0],), t_prev, device=y_raw.device, dtype=torch.long)
    alpha_conf = extract(alphas_cumprod, t_idx, y_raw).clamp(0.0, 1.0)
    late_frac = 1.0 - (float(t_prev) / float(start_step))
    step_weight = weight * (late_frac ** 2)

    anchor_mode = str(anchor_mode).strip().lower()
    if anchor_mode in ("history", "boundary", "continuity"):
        last_x = x_context[:, -1:, :]
        prev_x = x_context[:, -2:-1, :] if x_context.shape[1] > 1 else last_x
        slope = last_x - prev_x
        first_target = last_x + slope
        offset = first_target - y_raw[:, :1, :]
        horizon = y_raw.shape[1]
        profile = torch.linspace(1.0, 0.0, horizon, device=y_raw.device, dtype=y_raw.dtype)
        lowfreq_delta = offset * profile.view(1, horizon, 1)
        lowfreq_delta = _lowpass_time(lowfreq_delta, kernel_size)
    else:
        lowfreq_delta = _lowpass_time(y_anchor - y_raw, kernel_size)
    return y_raw + step_weight * alpha_conf.sqrt() * lowfreq_delta


# Reverse function -- sample y_{t-1} given y_t
def p_sample(model, x, x_mark, y, y_0_hat, gx, y_T_mean, t, alphas, one_minus_alphas_bar_sqrt, alphas_cumprod,alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled_all, betas_bar_all, betas_tiled_m_1_all, betas_bar_m_1_all, temporal_eps_config=None, n_steps=None):
    """
    Reverse diffusion process sampling -- one time step.

    y: sampled y at time step t, y_t.
    y_0_hat: prediction of pre-trained guidance model.
    y_T_mean: mean of prior distribution at timestep T.
    We replace y_0_hat with y_T_mean in the forward process posterior mean computation, emphasizing that 
        guidance model prediction y_0_hat = f_phi(x) is part of the input to eps_theta network, while 
        in paper we also choose to set the prior mean at timestep T y_T_mean = f_phi(x).
    """
    device = next(model.parameters()).device
    t = torch.tensor([t]).to(device)
    eps_theta, sigma_theta = model(x, x_mark, y, y_0_hat, gx, t)
    
    eps_theta = eps_theta.to(device).detach()
    sigma_theta = sigma_theta.to(device).detach()
    
    z =  torch.randn_like(y)  # if t > 1 else torch.zeros_like(y)
    alpha_t = extract(alphas, t, y)
    
    sqrt_one_minus_alpha_bar_t = extract(one_minus_alphas_bar_sqrt, t, y)
    sqrt_one_minus_alpha_bar_t_m_1 = extract(one_minus_alphas_bar_sqrt, t - 1, y)
    sqrt_alpha_bar_t = (1 - sqrt_one_minus_alpha_bar_t.square()).sqrt()
    sqrt_alpha_bar_t_m_1 = (1 - sqrt_one_minus_alpha_bar_t_m_1.square()).sqrt()
    
    betas_tiled_m_1 = extract(betas_tiled_m_1_all, t, y)
    betas_bar_m_1 = extract(betas_bar_m_1_all, t, y)
    betas_tiled = extract(betas_tiled_all, t, y)
    betas_bar = extract(betas_bar_all, t, y)
    # estimate Sigma Y0
    lambda_0 = alpha_t*(1 - alpha_t)*betas_tiled_m_1
    lambda_1 = ((1 - alpha_t)**2*betas_tiled_m_1 + alpha_t*(1 - alpha_t)*(betas_bar_m_1 - betas_tiled_m_1))*gx - sigma_theta*(alpha_t*betas_tiled_m_1 + alpha_t*(1 - alpha_t))
    lambda_2 = gx**2*(1 - alpha_t)**2*(betas_bar_m_1 - betas_tiled_m_1) - sigma_theta*gx*(alpha_t*betas_bar_m_1 - alpha_t*betas_tiled_m_1 + (1 - alpha_t)**2)
    sigma_y0_hat = (-lambda_1 + ((lambda_1)**2 - 4*lambda_0*lambda_2).sqrt()  )/(2*lambda_0)
    noise = (betas_bar - betas_tiled)*gx + betas_tiled*sigma_y0_hat
    eps_theta = correct_epsilon_theta_temporal(
        eps_theta, y, x, y_T_mean, gx, sqrt_alpha_bar_t,
        torch.sqrt(noise.clamp_min(EPS)), int(t.item()),
        int(n_steps or getattr(model, "num_timesteps", int(t.item()) + 1)),
        temporal_eps_config,
    )
    
    # y_t_m_1 posterior mean component coefficients, when inference, use gx to replace \Sigma_{Y_0}
    # y_0 reparameterization
    y_0_reparam = 1 / sqrt_alpha_bar_t * (
            y - (1 - sqrt_alpha_bar_t) * y_T_mean - eps_theta*torch.sqrt(noise))
    # posterior mean
    gamma_0, gamma_1, gamma_2 = calc_gammas(alphas, alphas_cumprod, alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled_m_1_all, betas_bar_m_1_all, gx, sigma_y0_hat, t)
    y_t_m_1_hat = gamma_0 * y_0_reparam + gamma_1 * y + gamma_2 * y_T_mean
    # posterior variance
    y_t_m_1 = y_t_m_1_hat.to(device) + torch.sqrt(sigma_theta) *z.to(device)
    return y_t_m_1



# Reverse function -- sample y_{t-1} given y_t
def p_sample_pe(model, x, x_mark, y, y_0_hat, gx, y_T_mean, t, alphas, one_minus_alphas_bar_sqrt, alphas_cumprod,alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled_all, betas_bar_all, betas_tiled_m_1_all, betas_bar_m_1_all, temporal_eps_config=None, n_steps=None):
    """
    Reverse diffusion process sampling -- one time step.

    y: sampled y at time step t, y_t.
    y_0_hat: prediction of pre-trained guidance model.
    y_T_mean: mean of prior distribution at timestep T.
    We replace y_0_hat with y_T_mean in the forward process posterior mean computation, emphasizing that 
        guidance model prediction y_0_hat = f_phi(x) is part of the input to eps_theta network, while 
        in paper we also choose to set the prior mean at timestep T y_T_mean = f_phi(x).
    """
    device = next(model.parameters()).device
    t = torch.tensor([t]).to(device)
    eps_theta, sigma_theta = model(x, x_mark, y, y_0_hat, gx, t)
    
    eps_theta = eps_theta.to(device).detach()
    sigma_theta = sigma_theta.to(device).detach()

    if str(getattr(model, "forward_process", "nsdiff")) == "history_decoupled":
        from src.layer.history_decoupled_bridge import (
            clean_from_noise_history_decoupled,
            posterior_history_decoupled,
        )
        y_0_reparam = clean_from_noise_history_decoupled(
            y, y_T_mean, gx, t, eps_theta, model
        )
        posterior_mean, posterior_variance = posterior_history_decoupled(
            y_0_reparam, y, y_T_mean, gx, t, model
        )
        z = torch.randn_like(y)
        if str(getattr(model, "bridge_reverse_variance_mode", "analytic")) == "analytic":
            sampling_variance = posterior_variance
        else:
            sampling_variance = sigma_theta
        return posterior_mean + sampling_variance.clamp_min(EPS).sqrt() * z
    
    z =  torch.randn_like(y)  # if t > 1 else torch.zeros_like(y)
    alpha_t = extract(alphas, t, y)
    
    sqrt_one_minus_alpha_bar_t = extract(one_minus_alphas_bar_sqrt, t, y)
    sqrt_one_minus_alpha_bar_t_m_1 = extract(one_minus_alphas_bar_sqrt, t - 1, y)
    sqrt_alpha_bar_t = (1 - sqrt_one_minus_alpha_bar_t.square()).sqrt()
    sqrt_alpha_bar_t_m_1 = (1 - sqrt_one_minus_alpha_bar_t_m_1.square()).sqrt()
    
    betas_tiled_m_1 = extract(betas_tiled_m_1_all, t, y)
    betas_bar_m_1 = extract(betas_bar_m_1_all, t, y)
    betas_tiled = extract(betas_tiled_all, t, y)
    betas_bar = extract(betas_bar_all, t, y)
    # estimate Sigma Y0
    sigma_y0_hat = gx #(-lambda_1 + ((lambda_1)**2 - 4*lambda_0*lambda_2).sqrt()  )/(2*lambda_0)
    noise = (betas_bar )*gx
    eps_theta = correct_epsilon_theta_temporal(
        eps_theta, y, x, y_T_mean, gx, sqrt_alpha_bar_t,
        torch.sqrt(noise.clamp_min(EPS)), int(t.item()),
        int(n_steps or getattr(model, "num_timesteps", int(t.item()) + 1)),
        temporal_eps_config,
    )
    
    # y_t_m_1 posterior mean component coefficients, when inference, use gx to replace \Sigma_{Y_0}
    # y_0 reparameterization
    y_0_reparam = 1 / sqrt_alpha_bar_t * (
            y - (1 - sqrt_alpha_bar_t) * y_T_mean - eps_theta*torch.sqrt(noise))
    # posterior mean
    gamma_0, gamma_1, gamma_2 = calc_gammas(alphas, alphas_cumprod, alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled_m_1_all, betas_bar_m_1_all, gx, gx, t)
    y_t_m_1_hat = gamma_0 * y_0_reparam + gamma_1 * y + gamma_2 * y_T_mean
    # posterior variance
    y_t_m_1 = y_t_m_1_hat.to(device) + torch.sqrt(sigma_theta) *z.to(device)
    return y_t_m_1

# Reverse function -- sample y_0 given y_1
def p_sample_t_1to0(model, x, x_mark, y, y_0_hat, gx, y_T_mean, one_minus_alphas_bar_sqrt,alphas,alphas_cumprod,alphas_cumprod_sum,alpha_bar_prev, alphas_cumprod_sum_prev,betas_tiled_all, betas_bar_all, betas_tiled_m_1_all, betas_bar_m_1_all, temporal_eps_config=None, n_steps=None):
    device = next(model.parameters()).device
    t = torch.tensor([0]).to(device)  # corresponding to timestep 1 (i.e., t=1 in diffusion models)
    sqrt_one_minus_alpha_bar_t = extract(one_minus_alphas_bar_sqrt, t, y)
    sqrt_alpha_bar_t = (1 - sqrt_one_minus_alpha_bar_t.square()).sqrt()
    eps_theta, sigma_theta = model(x, x_mark, y, y_0_hat, gx, t)
    
    # at_tilde = extract(alphas_cumprod_sum, t, gx)
    
    eps_theta = eps_theta.to(device).detach()
    sigma_theta = sigma_theta.to(device).detach()
    alpha_t = extract(alphas, t, y)
    
    betas_tiled_m_1 = extract(betas_tiled_m_1_all, t, y)
    betas_bar_m_1 = extract(betas_bar_m_1_all, t, y)
    betas_tiled = extract(betas_tiled_all, t, y)
    betas_bar = extract(betas_bar_all, t, y)

    # estimate Sigma Y0
    lambda_0 = alpha_t*(1 - alpha_t)*betas_tiled_m_1
    lambda_1 = ((1 - alpha_t)**2*betas_tiled_m_1 + alpha_t*(1 - alpha_t)*(betas_bar_m_1 - betas_tiled_m_1))*gx - sigma_theta*(alpha_t*betas_tiled_m_1 + alpha_t*(1 - alpha_t))
    lambda_2 = gx**2*(1 - alpha_t)**2*(betas_bar_m_1 - betas_tiled_m_1) - sigma_theta*gx*(alpha_t*betas_bar_m_1 - alpha_t*betas_tiled_m_1 + (1 - alpha_t)**2)
    sigma_y0_hat = (-lambda_1 + ((lambda_1)**2 - 4*lambda_0*lambda_2).sqrt()  )/(2*lambda_0)
    noise = (betas_bar - betas_tiled)*gx + betas_tiled*sigma_y0_hat
    eps_theta = correct_epsilon_theta_temporal(
        eps_theta, y, x, y_T_mean, gx, sqrt_alpha_bar_t,
        torch.sqrt(noise.clamp_min(EPS)), 1,
        int(n_steps or getattr(model, "num_timesteps", 1)),
        temporal_eps_config,
    )
    
    
    # y_0 reparameterization
    y_0_reparam = 1 / sqrt_alpha_bar_t * (
            y - (1 - sqrt_alpha_bar_t) * y_T_mean - eps_theta * torch.sqrt(noise))
    y_t_m_1 = y_0_reparam.to(device)
    return y_t_m_1


def p_sample_t_1to0_pe(model, x, x_mark, y, y_0_hat, gx, y_T_mean, one_minus_alphas_bar_sqrt,alphas,alphas_cumprod,alphas_cumprod_sum,alpha_bar_prev, alphas_cumprod_sum_prev,betas_tiled_all, betas_bar_all, betas_tiled_m_1_all, betas_bar_m_1_all, temporal_eps_config=None, n_steps=None):
    device = next(model.parameters()).device
    t = torch.tensor([0]).to(device)  # corresponding to timestep 1 (i.e., t=1 in diffusion models)
    sqrt_one_minus_alpha_bar_t = extract(one_minus_alphas_bar_sqrt, t, y)
    sqrt_alpha_bar_t = (1 - sqrt_one_minus_alpha_bar_t.square()).sqrt()
    eps_theta, sigma_theta = model(x, x_mark, y, y_0_hat, gx, t)
    
    # at_tilde = extract(alphas_cumprod_sum, t, gx)
    
    eps_theta = eps_theta.to(device).detach()
    sigma_theta = sigma_theta.to(device).detach()

    if str(getattr(model, "forward_process", "nsdiff")) == "history_decoupled":
        from src.layer.history_decoupled_bridge import (
            clean_from_noise_history_decoupled,
        )
        return clean_from_noise_history_decoupled(
            y, y_T_mean, gx, t, eps_theta, model
        ).to(device)
    alpha_t = extract(alphas, t, y)
    
    betas_tiled_m_1 = extract(betas_tiled_m_1_all, t, y)
    betas_bar_m_1 = extract(betas_bar_m_1_all, t, y)
    betas_tiled = extract(betas_tiled_all, t, y)
    betas_bar = extract(betas_bar_all, t, y)

    # estimate Sigma Y0
    sigma_y0_hat = gx #(-lambda_1 + ((lambda_1)**2 - 4*lambda_0*lambda_2).sqrt()  )/(2*lambda_0)
    noise = (betas_bar)*gx
    eps_theta = correct_epsilon_theta_temporal(
        eps_theta, y, x, y_T_mean, gx, sqrt_alpha_bar_t,
        torch.sqrt(noise.clamp_min(EPS)), 1,
        int(n_steps or getattr(model, "num_timesteps", 1)),
        temporal_eps_config,
    )
    
    
    # y_0 reparameterization
    y_0_reparam = 1 / sqrt_alpha_bar_t * (
            y - (1 - sqrt_alpha_bar_t) * y_T_mean - eps_theta * torch.sqrt(noise))
    y_t_m_1 = y_0_reparam.to(device)
    return y_t_m_1


@torch.no_grad()
def p_sample_prior_to_terminal(model, x, x_mark, y_prior, y_0_hat, gx, y_T_mean, n_steps, alphas_bar_sqrt, betas_bar_all, temporal_eps_config=None):
    device = next(model.parameters()).device
    t_virtual = torch.full((y_prior.shape[0],), n_steps, device=device, dtype=torch.long)
    t_terminal = torch.full((y_prior.shape[0],), n_steps - 1, device=device, dtype=torch.long)
    eps_theta, _sigma_theta = model(x, x_mark, y_prior, y_0_hat, gx, t_virtual)
    eps_theta = eps_theta.to(device).detach()

    sqrt_alpha_bar_T = extract(alphas_bar_sqrt, t_terminal, y_prior)
    betas_bar_T = extract(betas_bar_all, t_terminal, y_prior)
    forward_noise_T = betas_bar_T * gx
    eps_theta = correct_epsilon_theta_temporal(
        eps_theta, y_prior, x, y_T_mean, gx, sqrt_alpha_bar_T,
        torch.sqrt(forward_noise_T.clamp_min(EPS)), n_steps,
        n_steps, temporal_eps_config,
    )
    y_terminal = (
        y_prior
        - (1.0 - sqrt_alpha_bar_T) * y_T_mean
        - eps_theta * torch.sqrt(forward_noise_T)
    ) / sqrt_alpha_bar_T.clamp_min(EPS)
    return y_terminal.to(device)


def p_sample_loop(model, x, x_mark, y_0_hat, gx, y_T_mean, n_steps, alphas, one_minus_alphas_bar_sqrt, alphas_cumprod,alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1, terminal_adapter=None, terminal_start_scale=1.0, prior_terminal_bridge=None, virtual_prior_step=False, lowfreq_corrector_weight=0.0, lowfreq_corrector_kernel=25, lowfreq_corrector_start_ratio=0.35, lowfreq_corrector_anchor="prior", temporal_eps_config=None):
    device = next(model.parameters()).device
    cur_y = adapt_terminal_start(
        y_T_mean, gx, terminal_adapter, terminal_start_scale,
        prior_terminal_bridge, x_context=x,
    ).to(device)
    if virtual_prior_step:
        cur_y = p_sample_prior_to_terminal(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean,
            n_steps, torch.sqrt(alphas_cumprod), betas_bar, temporal_eps_config,
        )
    
    y_p_seq = [cur_y]
    for t in reversed(range(1, n_steps)):  # t from T to 2
        y_t = cur_y
        cur_y = p_sample(model, x, x_mark, y_t, y_0_hat, gx, y_T_mean, t, alphas, one_minus_alphas_bar_sqrt,alphas_cumprod,alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1, temporal_eps_config, n_steps)  # y_{t-1}
        cur_y = lowfreq_posterior_correct(
            cur_y, y_T_mean, x, t, n_steps, alphas_cumprod,
            lowfreq_corrector_weight, lowfreq_corrector_kernel,
            lowfreq_corrector_start_ratio, lowfreq_corrector_anchor,
        )
        y_p_seq.append(cur_y)
    assert len(y_p_seq) == n_steps
    y_0 = p_sample_t_1to0(model, x, x_mark, y_p_seq[-1], y_0_hat, gx, y_T_mean, one_minus_alphas_bar_sqrt,alphas,alphas_cumprod,alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1, temporal_eps_config, n_steps)
    y_0 = lowfreq_posterior_correct(
        y_0, y_T_mean, x, 1, n_steps, alphas_cumprod,
        lowfreq_corrector_weight, lowfreq_corrector_kernel,
        lowfreq_corrector_start_ratio, lowfreq_corrector_anchor,
    )
    y_p_seq.append(y_0)
    return y_p_seq


def p_sample_loop_pe(model, x, x_mark, y_0_hat, gx, y_T_mean, n_steps, alphas, one_minus_alphas_bar_sqrt, alphas_cumprod,alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1, terminal_adapter=None, terminal_start_scale=1.0, prior_terminal_bridge=None, virtual_prior_step=False, lowfreq_corrector_weight=0.0, lowfreq_corrector_kernel=25, lowfreq_corrector_start_ratio=0.35, lowfreq_corrector_anchor="prior", temporal_eps_config=None):
    device = next(model.parameters()).device
    cur_y = adapt_terminal_start(
        y_T_mean, gx, terminal_adapter, terminal_start_scale,
        prior_terminal_bridge, x_context=x,
    ).to(device)
    if virtual_prior_step:
        cur_y = p_sample_prior_to_terminal(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean,
            n_steps, torch.sqrt(alphas_cumprod), betas_bar, temporal_eps_config,
        )
    
    y_p_seq = [cur_y]
    for t in reversed(range(1, n_steps)):  # t from T to 2
        y_t = cur_y
        cur_y = p_sample_pe(model, x, x_mark, y_t, y_0_hat, gx, y_T_mean, t, alphas, one_minus_alphas_bar_sqrt,alphas_cumprod,alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1, temporal_eps_config, n_steps)  # y_{t-1}
        cur_y = lowfreq_posterior_correct(
            cur_y, y_T_mean, x, t, n_steps, alphas_cumprod,
            lowfreq_corrector_weight, lowfreq_corrector_kernel,
            lowfreq_corrector_start_ratio, lowfreq_corrector_anchor,
        )
        y_p_seq.append(cur_y)
    assert len(y_p_seq) == n_steps
    y_0 = p_sample_t_1to0_pe(model, x, x_mark, y_p_seq[-1], y_0_hat, gx, y_T_mean, one_minus_alphas_bar_sqrt,alphas,alphas_cumprod,alphas_cumprod_sum, alpha_bar_prev, alphas_cumprod_sum_prev, betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1, temporal_eps_config, n_steps)
    y_0 = lowfreq_posterior_correct(
        y_0, y_T_mean, x, 1, n_steps, alphas_cumprod,
        lowfreq_corrector_weight, lowfreq_corrector_kernel,
        lowfreq_corrector_start_ratio, lowfreq_corrector_anchor,
    )
    y_p_seq.append(y_0)
    return y_p_seq


# Evaluation with KLD
def kld(y1, y2, grid=(-20, 20), num_grid=400):
    y1, y2 = y1.numpy().flatten(), y2.numpy().flatten()
    p_y1, _ = np.histogram(y1, bins=num_grid, range=[grid[0], grid[1]], density=True)
    p_y1 += 1e-7
    p_y2, _ = np.histogram(y2, bins=num_grid, range=[grid[0], grid[1]], density=True)
    p_y2 += 1e-7
    return (p_y1 * np.log(p_y1 / p_y2)).sum()
