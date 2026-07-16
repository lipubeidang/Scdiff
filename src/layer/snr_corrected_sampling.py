"""
Training-free inference-time correction for NsDiff.

Idea
----
At every reverse step, after `p_sample` produces y_{t-1}, we rescale it so its
empirical distribution matches the *training* distribution q(y_{t-1} | y0, x)
that the denoiser was trained on. Per-sample moment matching:

    target_mean  = sqrt(ᾱ_{t-1}) * y0_proxy + (1 - sqrt(ᾱ_{t-1})) * y_0_hat
    target_var   ≈ (1 - ᾱ_{t-1}) * gx           # y_sigma proxy = gx at inference
    residual     = y_{t-1}^infer - target_mean
    scale        = sqrt( mean(target_var) / mean(residual^2) )      # per sample
    y_corrected  = target_mean + (alpha*scale + (1-alpha)) * residual

Notes
-----
- y0_proxy = y_0_reparam computed inside p_sample (model's own x0 estimate).
- alpha = correction_strength in [0,1]: 0 = baseline (no change), 1 = full match.
- We average over horizon × channel to get one scalar per sample. This is
  more robust than per-element rescaling (which is degenerate with one draw).
- No retraining. We only nudge the iterate toward the training manifold.

Caveats
-------
- y_0_reparam being wrong (early steps, hard horizons) means target_mean is
  wrong. Correction direction is then noisy. correction_strength<1 leaves a
  safety margin.
- target_var uses gx as y_sigma proxy. In training, loss2 forces g≈wv_sigma,
  so this proxy is reasonable, not exact.
"""

import torch
from src.layer.nsdiff_utils import extract, calc_gammas, p_sample_t_1to0


def p_sample_with_correction(
    model, x, x_mark, y, y_0_hat, gx, y_T_mean, t,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled_all, betas_bar_all, betas_tiled_m_1_all, betas_bar_m_1_all,
    correction_strength: float = 0.0,
    eps: float = 1e-8,
):
    """One reverse step + optional moment-matching correction at t-1.

    correction_strength=0.0 -> bit-identical to the original `p_sample`.
    """
    device = next(model.parameters()).device
    t = torch.tensor([t]).to(device)
    eps_theta, sigma_theta = model(x, x_mark, y, y_0_hat, gx, t)
    eps_theta = eps_theta.to(device).detach()
    sigma_theta = sigma_theta.to(device).detach()
    z = torch.randn_like(y)
    alpha_t = extract(alphas, t, y)

    sqrt_one_minus_alpha_bar_t = extract(one_minus_alphas_bar_sqrt, t, y)
    sqrt_one_minus_alpha_bar_t_m_1 = extract(one_minus_alphas_bar_sqrt, t - 1, y)
    sqrt_alpha_bar_t = (1 - sqrt_one_minus_alpha_bar_t.square()).sqrt()
    sqrt_alpha_bar_t_m_1 = (1 - sqrt_one_minus_alpha_bar_t_m_1.square()).sqrt()

    betas_tiled_m_1 = extract(betas_tiled_m_1_all, t, y)
    betas_bar_m_1 = extract(betas_bar_m_1_all, t, y)
    betas_tiled = extract(betas_tiled_all, t, y)
    betas_bar = extract(betas_bar_all, t, y)

    # estimate Sigma Y0 (verbatim from p_sample)
    lambda_0 = alpha_t * (1 - alpha_t) * betas_tiled_m_1
    lambda_1 = (
        ((1 - alpha_t) ** 2 * betas_tiled_m_1
         + alpha_t * (1 - alpha_t) * (betas_bar_m_1 - betas_tiled_m_1)) * gx
        - sigma_theta * (alpha_t * betas_tiled_m_1 + alpha_t * (1 - alpha_t))
    )
    lambda_2 = (
        gx ** 2 * (1 - alpha_t) ** 2 * (betas_bar_m_1 - betas_tiled_m_1)
        - sigma_theta * gx * (alpha_t * betas_bar_m_1 - alpha_t * betas_tiled_m_1
                               + (1 - alpha_t) ** 2)
    )
    sigma_y0_hat = (-lambda_1 + ((lambda_1) ** 2 - 4 * lambda_0 * lambda_2).sqrt()) / (2 * lambda_0)
    noise = (betas_bar - betas_tiled) * gx + betas_tiled * sigma_y0_hat

    # y_0 reparameterization (model's implicit x0 estimate; serves as y0 proxy)
    y_0_reparam = (1 / sqrt_alpha_bar_t) * (
        y - (1 - sqrt_alpha_bar_t) * y_T_mean - eps_theta * torch.sqrt(noise)
    )

    # posterior mean of q(y_{t-1} | y_t, y0)
    gamma_0, gamma_1, gamma_2 = calc_gammas(
        alphas, alphas_cumprod, alphas_cumprod_sum, alpha_bar_prev,
        alphas_cumprod_sum_prev, betas_tiled_m_1_all, betas_bar_m_1_all,
        gx, sigma_y0_hat, t,
    )
    y_t_m_1_hat = gamma_0 * y_0_reparam + gamma_1 * y + gamma_2 * y_T_mean
    y_t_m_1 = y_t_m_1_hat + torch.sqrt(sigma_theta) * z

    # ----- inference-time moment-matching correction toward q(y_{t-1}|y0_proxy, x) -----
    if correction_strength > 0:
        # target mean at t-1, using y_0_reparam as proxy for y0
        target_mean = sqrt_alpha_bar_t_m_1 * y_0_reparam + (1 - sqrt_alpha_bar_t_m_1) * y_T_mean
        # target variance: forward_noise_{t-1} with y_sigma proxy = gx
        # = (betas_bar_{t-1} - betas_tilde_{t-1})*gx + betas_tilde_{t-1}*gx = betas_bar_{t-1}*gx
        betas_bar_t_m_1 = extract(betas_bar_all, t - 1, y)
        target_var = betas_bar_t_m_1 * gx                              # (B,O,N) elementwise

        residual = y_t_m_1 - target_mean
        # per-sample scalar moment matching (average over horizon × channel)
        reduce_dims = tuple(range(1, residual.ndim))
        emp_var = residual.pow(2).mean(dim=reduce_dims, keepdim=True).clamp_min(eps)
        tgt_var_scalar = target_var.mean(dim=reduce_dims, keepdim=True).clamp_min(eps)
        scale = (tgt_var_scalar / emp_var).sqrt()
        effective_scale = correction_strength * scale + (1.0 - correction_strength)
        y_t_m_1 = target_mean + effective_scale * residual

    return y_t_m_1


def p_sample_loop_with_correction(
    model, x, x_mark, y_0_hat, gx, y_T_mean, n_steps,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    correction_strength: float = 0.0,
):
    """Drop-in replacement for p_sample_loop with optional per-step correction.

    correction_strength=0.0 -> bit-identical reverse trajectory to p_sample_loop.
    """
    device = next(model.parameters()).device
    z = torch.randn_like(y_T_mean).to(device)
    cur_y = torch.sqrt(gx) * z + y_T_mean        # y_T prior (same as p_sample_loop)

    y_p_seq = [cur_y]
    for t in reversed(range(1, n_steps)):
        cur_y = p_sample_with_correction(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean, t,
            alphas, one_minus_alphas_bar_sqrt,
            alphas_cumprod, alphas_cumprod_sum,
            alpha_bar_prev, alphas_cumprod_sum_prev,
            betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
            correction_strength=correction_strength,
        )
        y_p_seq.append(cur_y)
    assert len(y_p_seq) == n_steps
    y_0 = p_sample_t_1to0(
        model, x, x_mark, y_p_seq[-1], y_0_hat, gx, y_T_mean,
        one_minus_alphas_bar_sqrt, alphas, alphas_cumprod, alphas_cumprod_sum,
        alpha_bar_prev, alphas_cumprod_sum_prev,
        betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    )
    y_p_seq.append(y_0)
    return y_p_seq
