"""
Formula-based (training-free) noise-state estimator for the gx-only NsDiff.
=========================================================================

gx-only forward marginal (no local y_sigma; cf. p_sample_pe in nsdiff_utils.py):

    y_t = sqrt(abar_t) * y0 + (1 - sqrt(abar_t)) * f_phi + eps,
    eps ~ N(0, (1 - abar_t) * gx)

Because gx = g_psi(X) is a STATIC per-feature scale (it does NOT depend on t),
whitening the f_phi-centered residual by sqrt(gx) collapses the problem to
homoskedastic white-noise level estimation:

    u_t := (y_t - f_phi) / sqrt(gx)
         = sqrt(abar_t) * (y0 - f_phi)/sqrt(gx)  +  xi,   xi ~ N(0, (1 - abar_t) I)
           \_________ signal: low-freq / sparse _________/   \__ white noise floor __/

The noise floor v(t) = 1 - abar_t = betas_bar[t] is a scalar, strictly monotone
in t. We read it off the HIGH-FREQUENCY content of u_t (finest-scale Haar detail +
a robust MAD scale, i.e. Donoho's estimator), then invert the known schedule to a
timestep t_hat.

Properties
----------
* Needs NO y0 (uses only y_t, f_phi=y_0_hat, gx) -> deployable at inference.
* Deterministic, training-free.
* Valid OFF-MANIFOLD by construction: it measures the actual high-frequency noise
  floor of whatever state it is handed, instead of interpolating a learned map.
* Caveat (see chat): if a dataset's SIGNAL has real high-frequency energy, the
  finest band is contaminated -> v_hat is biased UP at small t. This shifts the
  calibration curve but preserves monotonicity, so it is absorbed by a per-dataset
  v_hat -> t_hat calibration. Use noise_state_formula() to measure it per dataset.
"""

import torch


def _mad_std(d: torch.Tensor, dim: int, eps: float = 1e-12) -> torch.Tensor:
    """Robust standard deviation via median-absolute-deviation: MAD / 0.6745.

    0.6745 = Phi^{-1}(0.75); for x ~ N(0, s^2), median(|x - median|) = 0.6745 * s.
    """
    med = d.median(dim=dim, keepdim=True).values
    mad = (d - med).abs().median(dim=dim, keepdim=True).values
    return mad / 0.6745 + eps


def estimate_noise_floor(
    y_t: torch.Tensor,
    f_phi: torch.Tensor,
    gx: torch.Tensor,
    time_dim: int = 1,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Robust white-noise floor v_hat of the gx-whitened, f_phi-centered residual.

    The finest-scale Haar detail along the time axis is the highest-frequency
    component; for white noise of variance v its coefficients have variance v, and
    the MAD scale ignores the few large coefficients produced by signal spikes.

    Args
    ----
    y_t, f_phi, gx : (B, O, N) tensors. gx = g_psi(X) is a VARIANCE (>0).
    time_dim       : axis along which to difference (default 1 = horizon O).

    Returns
    -------
    v_hat : (B, N) estimate of the noise floor v(t) = 1 - abar_t for each
            sample/channel (gx already divided out).
    """
    u = (y_t - f_phi) / torch.sqrt(gx.clamp_min(eps))          # whiten -> homoskedastic
    # finest Haar detail = consecutive difference / sqrt(2)  (Var = v for white noise)
    idx = torch.arange(u.size(time_dim), device=u.device)
    hi = u.index_select(time_dim, idx[1:])
    lo = u.index_select(time_dim, idx[:-1])
    detail = (hi - lo) / (2.0 ** 0.5)                          # (B, O-1, N)
    sigma = _mad_std(detail, dim=time_dim)                    # robust std of detail
    v_hat = sigma.squeeze(time_dim).pow(2)                     # (B, N)
    return v_hat


def invert_to_t(v_hat: torch.Tensor, betas_bar: torch.Tensor) -> torch.Tensor:
    """Map a noise floor v_hat to the nearest schedule index t_hat.

    betas_bar = 1 - abar_t is monotone increasing in t, so this is a 1-D nearest
    lookup (no per-tau search, no y0). v_hat may have any shape.

    Returns t_hat (long, same shape as v_hat).
    """
    bb = betas_bar.detach().to(v_hat.device).reshape(-1)      # (T,)
    diff = (v_hat.unsqueeze(-1) - bb).abs()                   # (..., T)
    return diff.argmin(dim=-1)


def invert_to_t_float(v_hat: torch.Tensor, curve: torch.Tensor) -> torch.Tensor:
    """CONTINUOUS inversion: map v_hat to a real-valued noise state in [0, T-1].

    Piecewise-linear interpolation of the monotone (non-decreasing) calibration
    curve: find the segment [curve[k], curve[k+1]] containing v_hat and return
    k + fractional position. No rounding -- preserves the estimator's resolution
    instead of snapping to one of T discrete steps.

    Returns t_hat (float, same shape as v_hat).
    """
    c = curve.detach().to(v_hat.device).reshape(-1)           # (T,) non-decreasing
    T = c.numel()
    flat = v_hat.reshape(-1)
    hi = torch.searchsorted(c.contiguous(), flat.contiguous()).clamp(1, T - 1)
    lo = hi - 1
    seg = (c[hi] - c[lo]).clamp_min(1e-12)
    w = ((flat - c[lo]) / seg).clamp(0.0, 1.0)
    t = lo.float() + w
    return t.reshape(v_hat.shape).clamp(0.0, float(T - 1))
