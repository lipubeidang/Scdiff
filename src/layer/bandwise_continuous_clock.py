"""Continuous log-SNR and bandwise projection clocks for NsDiff.

The clock is defined in NsDiff's whitened residual space
    z = (y - prior) / sqrt(gx),
where the gx-only forward marginal is exactly
    z_tau = alpha(tau) z_0 + sigma(tau) eps.

Only log(alpha^2 / sigma^2) is interpolated.  Alpha and sigma are derived
from that single curve, so conditioning and transition coefficients describe
the same VP process.
"""

from __future__ import annotations

import math

import torch


EPS = 1e-8


class ContinuousLogSNRSchedule:
    """Piecewise-linear log-SNR interpolation over a discrete VP schedule."""

    def __init__(self, alphas_cumprod: torch.Tensor):
        alpha2 = alphas_cumprod.detach().float().clamp(EPS, 1.0 - EPS)
        self.log_snr = torch.log(alpha2) - torch.log1p(-alpha2)

    @property
    def num_steps(self) -> int:
        return int(self.log_snr.numel())

    def lambda_at(self, tau: torch.Tensor) -> torch.Tensor:
        table = self.log_snr.to(device=tau.device, dtype=tau.dtype)
        tau = tau.clamp(0.0, float(self.num_steps - 1))
        lo = tau.floor().long()
        hi = (lo + 1).clamp(max=self.num_steps - 1)
        weight = tau - lo.to(tau.dtype)
        return table[lo] + weight * (table[hi] - table[lo])

    def alpha_sigma(self, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_snr = self.lambda_at(tau)
        alpha2 = torch.sigmoid(log_snr)
        sigma2 = torch.sigmoid(-log_snr)
        return alpha2.sqrt(), sigma2.sqrt()


def whiten_residual(y: torch.Tensor, prior: torch.Tensor, gx: torch.Tensor) -> torch.Tensor:
    return (y - prior) / gx.clamp_min(EPS).sqrt()


def unwhiten_residual(z: torch.Tensor, prior: torch.Tensor, gx: torch.Tensor) -> torch.Tensor:
    return prior + gx.clamp_min(EPS).sqrt() * z


class DCTBandProjector:
    """Complementary orthogonal low/high projections along forecast time."""

    def __init__(self, length: int, low_fraction: float = 0.25):
        self.length = int(length)
        self.cutoff = max(1, min(self.length - 1, round(self.length * low_fraction)))
        n = torch.arange(self.length, dtype=torch.float64)
        k = torch.arange(self.length, dtype=torch.float64).unsqueeze(1)
        basis = torch.cos(math.pi / self.length * (n + 0.5) * k)
        basis[0] *= math.sqrt(1.0 / self.length)
        basis[1:] *= math.sqrt(2.0 / self.length)
        self._basis = basis.float()

    def split(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if value.shape[-2] != self.length:
            raise ValueError(f"expected temporal length {self.length}, got {value.shape[-2]}")
        basis = self._basis.to(device=value.device, dtype=value.dtype)
        coeff = torch.einsum("kt,btc->bkc", basis, value)
        low_coeff = torch.zeros_like(coeff)
        low_coeff[:, : self.cutoff] = coeff[:, : self.cutoff]
        low = torch.einsum("kt,bkc->btc", basis, low_coeff)
        # Taking the complement this way preserves P_L + P_H = I numerically.
        return low, value - low


def _reshape_coeff(coeff: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return coeff.reshape(coeff.shape[0], *([1] * (reference.ndim - 1)))


@torch.no_grad()
def projection_time(
    state_band: torch.Tensor,
    clean_band: torch.Tensor,
    schedule: ContinuousLogSNRSchedule,
    candidates: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian marginal projection oracle for one (possibly full) band.

    Returns the per-example minimizing time and its normalized NLL.  The log
    variance term prevents the degenerate preference for the noisiest state.
    """
    tau = candidates.to(device=state_band.device, dtype=state_band.dtype)
    alpha, sigma = schedule.alpha_sigma(tau)
    alpha = _reshape_coeff(alpha, state_band)
    sigma = _reshape_coeff(sigma, state_band)
    residual = state_band.unsqueeze(0) - alpha.unsqueeze(1) * clean_band.unsqueeze(0)
    sigma2 = sigma.square().clamp_min(EPS)
    reduce_dims = tuple(range(2, residual.ndim))
    nll = 0.5 * (
        residual.square() / sigma2.unsqueeze(1)
        + torch.log(sigma2).unsqueeze(1)
    ).mean(dim=reduce_dims)
    best_index = nll.argmin(dim=0)
    batch_index = torch.arange(state_band.shape[0], device=state_band.device)
    return tau[best_index], nll[best_index, batch_index]


def recover_clean(
    state_band: torch.Tensor,
    eps_band: torch.Tensor,
    tau: torch.Tensor,
    schedule: ContinuousLogSNRSchedule,
) -> torch.Tensor:
    alpha, sigma = schedule.alpha_sigma(tau)
    alpha = _reshape_coeff(alpha, state_band)
    sigma = _reshape_coeff(sigma, state_band)
    return (state_band - sigma * eps_band) / alpha.clamp_min(EPS)


def project_to_time(
    clean_band: torch.Tensor,
    eps_band: torch.Tensor,
    target_tau: torch.Tensor,
    schedule: ContinuousLogSNRSchedule,
) -> torch.Tensor:
    alpha, sigma = schedule.alpha_sigma(target_tau)
    alpha = _reshape_coeff(alpha, clean_band)
    sigma = _reshape_coeff(sigma, clean_band)
    return alpha * clean_band + sigma * eps_band

