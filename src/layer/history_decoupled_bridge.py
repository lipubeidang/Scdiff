"""History-anchored signal/noise-decoupled Gaussian diffusion bridge.

NsDiff ties its retained signal and accumulated conditional variance through
``kappa_t=sqrt(alpha_bar_t)`` and ``nu_t=1-alpha_bar_t``.  This module instead
constructs two independent monotone schedules and a boundary-continuous prior
mean.  The process remains linear Gaussian, so its exact one-step posterior is
available and no approximate reverse coefficients are required.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.layer.nsdiff_utils import EPS, extract


@dataclass(frozen=True)
class DecoupledBridgeSchedule:
    kappa: torch.Tensor
    marginal_variance: torch.Tensor
    transition_coefficient: torch.Tensor
    transition_variance: torch.Tensor
    posterior_x0_coefficient: torch.Tensor
    posterior_xt_coefficient: torch.Tensor
    posterior_prior_coefficient: torch.Tensor
    posterior_variance: torch.Tensor


def build_decoupled_bridge_schedule(
    num_steps: int,
    *,
    kappa_terminal: float = 0.35,
    variance_terminal: float = 0.80,
    signal_power: float = 1.5,
    variance_power: float = 1.0,
    device=None,
    dtype=torch.float32,
) -> DecoupledBridgeSchedule:
    """Construct a valid finite-time linear Gaussian bridge schedule.

    Marginals are

    ``q(x_t|x_0,H) = N(kappa_t*x_0 + (1-kappa_t)*m_H, nu_t*g_H)``.

    The Markov transition variance is derived from the marginals and checked
    for positivity instead of being treated as a free inconsistent schedule.
    """
    steps = int(num_steps)
    if steps < 2:
        raise ValueError("decoupled bridge requires at least two diffusion steps")
    k_terminal = float(kappa_terminal)
    nu_terminal = float(variance_terminal)
    if not 0.0 < k_terminal < 1.0:
        raise ValueError("kappa_terminal must lie strictly between 0 and 1")
    if nu_terminal <= 0.0:
        raise ValueError("variance_terminal must be positive")
    if float(signal_power) <= 0.0 or float(variance_power) <= 0.0:
        raise ValueError("schedule powers must be positive")

    tau = torch.arange(1, steps + 1, device=device, dtype=dtype) / float(steps)
    # Smooth signal retention with exact finite terminal kappa.
    kappa = torch.exp(
        torch.log(torch.tensor(k_terminal, device=device, dtype=dtype))
        * tau.pow(float(signal_power))
    )
    # Noise accumulation is parameterized independently of kappa, normalized
    # to hit the requested finite terminal variance exactly.
    progress = (1.0 - kappa) / (1.0 - kappa[-1])
    marginal_variance = nu_terminal * progress.pow(float(variance_power))

    kappa_prev = torch.cat(
        [torch.ones(1, device=device, dtype=dtype), kappa[:-1]], dim=0
    )
    variance_prev = torch.cat(
        [torch.zeros(1, device=device, dtype=dtype), marginal_variance[:-1]],
        dim=0,
    )
    transition_coefficient = kappa / kappa_prev
    transition_variance = marginal_variance - transition_coefficient.square() * variance_prev
    if (transition_variance <= 0.0).any():
        smallest = float(transition_variance.min().detach().cpu())
        raise ValueError(
            "invalid decoupled schedule: transition variance is non-positive "
            f"(minimum={smallest:.6g}); adjust the schedule powers"
        )

    denominator = marginal_variance.clamp_min(EPS)
    posterior_x0 = kappa_prev * transition_variance / denominator
    posterior_xt = transition_coefficient * variance_prev / denominator
    posterior_prior = 1.0 - posterior_x0 - posterior_xt
    posterior_variance = transition_variance * variance_prev / denominator
    # At the first noisy state the exact posterior q(x_0|x_0,x_1) is a point
    # mass.  The learned variance target receives EPS later in the loss.
    posterior_variance[0] = 0.0

    return DecoupledBridgeSchedule(
        kappa=kappa,
        marginal_variance=marginal_variance,
        transition_coefficient=transition_coefficient,
        transition_variance=transition_variance,
        posterior_x0_coefficient=posterior_x0,
        posterior_xt_coefficient=posterior_xt,
        posterior_prior_coefficient=posterior_prior,
        posterior_variance=posterior_variance,
    )


def attach_decoupled_bridge_schedule(model, **kwargs) -> DecoupledBridgeSchedule:
    schedule = build_decoupled_bridge_schedule(
        int(model.num_timesteps),
        device=model.betas.device,
        dtype=model.betas.dtype,
        **kwargs,
    )
    model.forward_process = "history_decoupled"
    model.bridge_kappa = schedule.kappa
    model.bridge_marginal_variance = schedule.marginal_variance
    model.bridge_transition_coefficient = schedule.transition_coefficient
    model.bridge_transition_variance = schedule.transition_variance
    model.bridge_posterior_x0_coefficient = schedule.posterior_x0_coefficient
    model.bridge_posterior_xt_coefficient = schedule.posterior_xt_coefficient
    model.bridge_posterior_prior_coefficient = schedule.posterior_prior_coefficient
    model.bridge_posterior_variance = schedule.posterior_variance
    return schedule


def history_boundary_prior(
    base_prior: torch.Tensor,
    history: torch.Tensor,
    *,
    strength: float = 0.15,
    decay: float = 48.0,
    seasonal_strength: float = 0.0,
    seasonal_period: int = 24,
) -> torch.Tensor:
    """Tilt ``f_phi(H)`` toward a leak-free boundary-continuous prior.

    Only the discrepancy between the last observation and the first prior
    forecast is propagated, with an exponential horizon decay.  Long-horizon
    structure from the pretrained prior is therefore retained.
    """
    weight = float(strength)
    seasonal_weight = float(seasonal_strength)
    if weight == 0.0 and seasonal_weight == 0.0:
        return base_prior
    horizon = int(base_prior.shape[1])
    if history.shape[-1] != base_prior.shape[-1]:
        history = history[:, :, -base_prior.shape[-1]:]
    corrected = base_prior
    boundary_delta = history[:, -1:, :] - base_prior[:, :1, :]
    steps = torch.arange(
        horizon, device=base_prior.device, dtype=base_prior.dtype
    )
    profile = torch.exp(-steps / max(float(decay), 1.0)).view(1, horizon, 1)
    corrected = corrected + weight * profile * boundary_delta
    if seasonal_weight != 0.0:
        period = min(max(int(seasonal_period), 1), int(history.shape[1]))
        seasonal_pattern = history[:, -period:, :]
        seasonal_indices = torch.arange(
            horizon, device=history.device, dtype=torch.long
        ) % period
        seasonal_prior = seasonal_pattern.index_select(1, seasonal_indices)
        corrected = corrected + seasonal_weight * (seasonal_prior - base_prior)
    return corrected


def q_sample_history_decoupled(
    y0: torch.Tensor,
    prior_mean: torch.Tensor,
    gx: torch.Tensor,
    t: torch.Tensor,
    model,
    noise: torch.Tensor | None = None,
):
    if noise is None:
        noise = torch.randn_like(y0)
    kappa = extract(model.bridge_kappa, t, y0)
    variance = extract(model.bridge_marginal_variance, t, y0) * gx
    xt = kappa * y0 + (1.0 - kappa) * prior_mean + variance.clamp_min(EPS).sqrt() * noise
    return xt, variance


def clean_from_noise_history_decoupled(
    xt: torch.Tensor,
    prior_mean: torch.Tensor,
    gx: torch.Tensor,
    t: torch.Tensor,
    predicted_noise: torch.Tensor,
    model,
):
    kappa = extract(model.bridge_kappa, t, xt).clamp_min(EPS)
    variance = extract(model.bridge_marginal_variance, t, xt) * gx
    return (
        xt
        - (1.0 - kappa) * prior_mean
        - variance.clamp_min(EPS).sqrt() * predicted_noise
    ) / kappa


def posterior_history_decoupled(
    x0: torch.Tensor,
    xt: torch.Tensor,
    prior_mean: torch.Tensor,
    gx: torch.Tensor,
    t: torch.Tensor,
    model,
):
    coefficient_x0 = extract(model.bridge_posterior_x0_coefficient, t, xt)
    coefficient_xt = extract(model.bridge_posterior_xt_coefficient, t, xt)
    coefficient_prior = extract(model.bridge_posterior_prior_coefficient, t, xt)
    variance = extract(model.bridge_posterior_variance, t, xt) * gx
    mean = (
        coefficient_x0 * x0
        + coefficient_xt * xt
        + coefficient_prior * prior_mean
    )
    return mean, variance
