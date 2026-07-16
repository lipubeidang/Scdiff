"""
Noise-state-conditioned reverse sampling for NsDiff (gx-only path). DECOUPLED.
=============================================================================

What it does
------------
Replaces the FIXED nominal timestep t fed to the denoiser with an ESTIMATED
effective noise state t_hat = q(y_t), in the spirit of the Time-Shift Sampler,
to counter exposure bias (the inference iterate drifts off the forward manifold,
so its real noise level != nominal t).

  baseline : eps_theta(y_t, t,      f_x, g_x)
  this file: eps_theta(y_t, t_hat,  f_x, g_x),   t_hat = invert(noise_floor(y_t))

ONLY the network's timestep conditioning is changed. Every schedule coefficient
(alphas, betas, posterior gammas, the y0-reparam noise) stays indexed by the TRUE
step t, so the reverse recursion math is byte-for-byte the original -- this is a
pure conditioning correction, not a new sampler.

Decoupling contract
-------------------
* Lives in its own file. nsdiff_utils.p_sample_pe / p_sample_loop_pe are untouched.
* Used by NsDiff.py ONLY when --use_ns_correction=True. When False the experiment
  keeps calling the original p_sample_loop_pe -> bit-identical baseline.
* Mirrors p_sample_pe exactly except for the single model() timestep argument.

Calibration
-----------
The raw noise floor is contaminated by the signal's own high-frequency energy
S_hf(x), so its ABSOLUTE value does not equal the schedule's (1-abar_t). We map it
back through a 1-D calibration curve v_curve[t] = E[ noise_floor(y_t) ] measured on
the forward manifold (built once from a calibration batch with true y0, then
cached). Only the monotonicity of v_curve matters; the contamination offset is
absorbed. See probe_snr_mismatch.noise_state_formula for how this curve is
validated per dataset.
"""

import torch

from src.layer.nsdiff_utils import (
    extract, calc_gammas, p_sample_t_1to0_pe, adapt_terminal_start,
    p_sample_prior_to_terminal,
)
from src.layer.noise_state_estimator import (
    estimate_noise_floor, invert_to_t, invert_to_t_float,
)


@torch.no_grad()
def build_calibration_curve(model, f_phi, gx, y0, n_draws: int = 4):
    """v_curve[t] = mean gx-whitened noise floor of the forward state y_t built
    from the TRUE y0 (gx-only marginal, matching p_sample_pe). Cached and reused.

    f_phi, gx, y0 : (B, O, N) on model device. Returns (T,) monotone tensor.
    """
    T = int(model.num_timesteps)
    dev = gx.device
    sqrt_abar = torch.sqrt(model.alphas_cumprod.float().to(dev))
    betas_bar = model.betas_bar.float().to(dev)
    curve = torch.zeros(T, device=dev)
    for t in range(T):
        sa = sqrt_abar[t]
        mean_t = sa * y0 + (1.0 - sa) * f_phi
        var_t = betas_bar[t] * gx                       # gx-only forward noise
        acc = 0.0
        for _ in range(n_draws):
            y_t = mean_t + torch.sqrt(var_t) * torch.randn_like(y0)
            acc = acc + estimate_noise_floor(y_t, f_phi, gx).mean()
        curve[t] = acc / n_draws
    # enforce non-decreasing so the lookup is well-defined
    return torch.cummax(curve, dim=0).values


@torch.no_grad()
def estimate_t_cond(cur_y, f_phi, gx, calib_curve, t_true, n_steps, ns_clamp,
                    continuous: bool = False):
    """Estimate the per-sample conditioning noise state t_hat for the current iterate.

    continuous=False -> LongTensor (B,), discrete embedding index (original mode).
    continuous=True  -> FloatTensor (B,), real-valued noise state in [0, n_steps-1];
                        the denoiser interpolates between neighboring timestep
                        embeddings (see ConditionalLinear), so no rounding loss.
    """
    v_hat = estimate_noise_floor(cur_y, f_phi, gx)          # (B, N)
    if continuous:
        t_hat = invert_to_t_float(v_hat, calib_curve)       # (B, N) float
    else:
        t_hat = invert_to_t(v_hat, calib_curve).float()     # (B, N) snapped
    # one scalar noise state per sample (average the per-channel estimates)
    t_cond = t_hat.mean(dim=tuple(range(1, t_hat.ndim)))    # (B,)
    if ns_clamp is not None and ns_clamp >= 0:
        # safety: only allow a small shift away from the nominal step
        t_cond = t_cond.clamp(min=float(t_true) - ns_clamp, max=float(t_true) + ns_clamp)
    if continuous:
        return t_cond.clamp(0.0, float(n_steps - 1))        # float (B,)
    return t_cond.round().clamp_(0, n_steps - 1).long()


@torch.no_grad()
def p_sample_pe_ns(
    model, x, x_mark, y, y_0_hat, gx, y_T_mean, t, t_cond,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled_all, betas_bar_all, betas_tiled_m_1_all, betas_bar_m_1_all,
):
    """One gx-only reverse step. Identical to nsdiff_utils.p_sample_pe EXCEPT the
    denoiser is conditioned on t_cond (estimated) instead of t (nominal). All
    schedule lookups still use the true step t.
    """
    device = next(model.parameters()).device
    t = torch.tensor([t]).to(device)                       # TRUE schedule index

    # >>> the ONLY change vs p_sample_pe: feed t_cond to the network <<<
    eps_theta, sigma_theta = model(x, x_mark, y, y_0_hat, gx, t_cond)
    eps_theta = eps_theta.to(device).detach()
    sigma_theta = sigma_theta.to(device).detach()

    z = torch.randn_like(y)
    alpha_t = extract(alphas, t, y)

    sqrt_one_minus_alpha_bar_t = extract(one_minus_alphas_bar_sqrt, t, y)
    sqrt_alpha_bar_t = (1 - sqrt_one_minus_alpha_bar_t.square()).sqrt()

    betas_bar = extract(betas_bar_all, t, y)
    # gx-only: sigma_y0_hat := g(x), noise = betas_bar * gx  (matches p_sample_pe)
    noise = betas_bar * gx

    y_0_reparam = 1 / sqrt_alpha_bar_t * (
        y - (1 - sqrt_alpha_bar_t) * y_T_mean - eps_theta * torch.sqrt(noise)
    )
    gamma_0, gamma_1, gamma_2 = calc_gammas(
        alphas, alphas_cumprod, alphas_cumprod_sum, alpha_bar_prev,
        alphas_cumprod_sum_prev, betas_tiled_m_1_all, betas_bar_m_1_all,
        gx, gx, t,
    )
    y_t_m_1_hat = gamma_0 * y_0_reparam + gamma_1 * y + gamma_2 * y_T_mean
    y_t_m_1 = y_t_m_1_hat.to(device) + torch.sqrt(sigma_theta) * z.to(device)
    return y_t_m_1


@torch.no_grad()
def p_sample_loop_pe_ns(
    model, x, x_mark, y_0_hat, gx, y_T_mean, n_steps,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    calib_curve, ns_clamp: int = -1, ns_continuous: bool = False,
    terminal_adapter=None, terminal_start_scale=1.0, prior_terminal_bridge=None,
    virtual_prior_step: bool = False,
):
    """Drop-in replacement for nsdiff_utils.p_sample_loop_pe with noise-state
    timestep conditioning. Same positional schedule args; extras at the end:

      calib_curve  : (T,) monotone curve from build_calibration_curve (required).
      ns_clamp     : int. <0 -> unclamped t_hat. >=0 -> |t_hat - t| <= ns_clamp
                     (only allow a small shift; safer if the estimator is noisy).
      ns_continuous: feed the denoiser a real-valued noise state (embedding
                     interpolation) instead of a rounded discrete index.
    """
    device = next(model.parameters()).device
    calib_curve = calib_curve.to(device)
    cur_y = adapt_terminal_start(
        y_T_mean, gx, terminal_adapter, terminal_start_scale, prior_terminal_bridge
    ).to(device)
    if virtual_prior_step:
        cur_y = p_sample_prior_to_terminal(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean,
            n_steps, torch.sqrt(alphas_cumprod), betas_bar,
        )

    y_p_seq = [cur_y]
    for t in reversed(range(1, n_steps)):                  # t = T-1 .. 1
        t_cond = estimate_t_cond(cur_y, y_T_mean, gx, calib_curve, t, n_steps,
                                 ns_clamp, continuous=ns_continuous)
        cur_y = p_sample_pe_ns(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean, t, t_cond,
            alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
            alpha_bar_prev, alphas_cumprod_sum_prev,
            betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
        )
        y_p_seq.append(cur_y)
    assert len(y_p_seq) == n_steps

    # final t=1 -> 0 readout: unchanged (baseline gx-only readout)
    y_0 = p_sample_t_1to0_pe(
        model, x, x_mark, y_p_seq[-1], y_0_hat, gx, y_T_mean,
        one_minus_alphas_bar_sqrt, alphas, alphas_cumprod, alphas_cumprod_sum,
        alpha_bar_prev, alphas_cumprod_sum_prev,
        betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    )
    y_p_seq.append(y_0)
    return y_p_seq
