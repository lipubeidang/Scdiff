"""
MSM -- Marginal Score Matching for NsDiff (two selectable modes).
================================================================

Both modes attack the same train/inference state mismatch: at inference the
reverse chain starts from the conditional prior q_phi(Y_0|X)=N(f_phi, g_psi) and
travels through prior-induced noisy states the denoiser never saw in training
(it was only trained on states built from the TRUE Y_0). They differ in HOW they
expose the denoiser to those states. Select with `msm_mode`:

  msm_mode = "prior_sample"  (MSM-DP, dual-path auxiliary loss; default)
  msm_mode = "input_perturb" (MSM-IP, single-path input perturbation)

Everything is OFF by default (use_msm=False / msm_weight=0) -> bit-identical to
the original NsDiff. The reverse sampler is never touched (train-only).

------------------------------------------------------------------------------
Mode A: prior_sample  (MSM-DP)  -> uses compute_msm_loss(...)
------------------------------------------------------------------------------
Adds an auxiliary loss:  L_total = L_DSM + msm_weight * L_MSM.
  1. sample a pseudo future   Y0_tilde ~ N(f_phi(X), g_psi(X))
  2. build Y_t_MSM with NsDiff's OWN forward diffusion (same q_sample)
  3. train the denoiser to predict the injected standardized noise.
`msm_weight` is the loss coefficient (try 0.05 / 0.1 / 0.2 / 0.5).

------------------------------------------------------------------------------
Mode B: input_perturb  (MSM-IP)  -> uses perturb_x_t(...)
------------------------------------------------------------------------------
Keeps the standard DSM path but widens its input toward the marginal by adding a
closed-form, per-feature perturbation; the regression target is unchanged, so the
reverse sampler stays valid (this is the input-perturbation realization, cf.
Ning et al., ICML 2023, with the heteroskedastic magnitude abar_t * gx):
      extra_var_t = strength * ramp_t * abar_t * gx        (gx detached)
      Y_t        += sqrt(extra_var_t) * xi
      ramp_t      = t/(T-1)   (0 at the clean end, 1 at the noisy end)
Here `msm_weight` is reused as the perturbation `strength` (the run that scored
CRPS 0.383 used strength=1.0).

------------------------------------------------------------------------------
Repo conventions verified
------------------------------------------------------------------------------
* g_psi(X) (=`gx`) is a VARIANCE (prior sample uses sqrt(gx)*z; loss2 ties
  sqrt(gx)~sqrt(y_sigma); wv_sigma_trailing returns .var()). => sample pseudo
  future as mean + sqrt(gx)*z; no square/exp.
* DSM is epsilon-parameterized: target is the standardized noise.
* detach: both modes detach f_phi/g_psi by default so MSM only trains the
  denoiser, never corrupting the mean/variance estimators.
"""

from dataclasses import dataclass

import torch

from src.layer.nsdiff_utils import q_sample, cal_forward_noise, extract


# How the variance head g_psi(X) is parameterized in THIS repo. Verified to be a
# variance (see module docstring). Kept explicit so it is easy to audit/change.
_G_PSI_SEMANTICS = "variance"  # one of: "variance" | "std" | "log_variance"


@dataclass
class MSMConfig:
    """Toggle + knobs shared by both MSM modes.

    enabled      : master switch. False -> exact baseline NsDiff (MSM not run).
    weight       : msm_weight. Meaning depends on mode:
                     - prior_sample : coefficient of L_MSM in L_total.
                     - input_perturb: perturbation strength.
                   0 -> no-op in both modes.
    mode         : "prior_sample" (MSM-DP) | "input_perturb" (MSM-IP).
    detach_prior : detach f_phi(X)/g_psi(X) inside MSM (default True).
    min_var      : lower bound on the prior variance for numerical stability.
    """

    enabled: bool = False
    weight: float = 0.0
    mode: str = "prior_sample"
    detach_prior: bool = True
    min_var: float = 1e-5

    @classmethod
    def from_flags(cls, use_msm, msm_weight, msm_mode="prior_sample",
                   msm_detach_prior=True, msm_min_var=1e-5):
        return cls(
            enabled=bool(use_msm),
            weight=float(msm_weight),
            mode=str(msm_mode),
            detach_prior=bool(msm_detach_prior),
            min_var=float(msm_min_var),
        )


def _as_variance(g_psi_x: torch.Tensor) -> torch.Tensor:
    """Return g_psi(X) as a variance, honoring _G_PSI_SEMANTICS."""
    if _G_PSI_SEMANTICS == "variance":
        return g_psi_x
    if _G_PSI_SEMANTICS == "std":
        return g_psi_x ** 2
    if _G_PSI_SEMANTICS == "log_variance":
        return torch.exp(g_psi_x)
    raise ValueError(f"unknown _G_PSI_SEMANTICS={_G_PSI_SEMANTICS!r}")


# =====================================================================
# Mode A: prior_sample (MSM-DP) -- dual-path auxiliary loss
# =====================================================================
def compute_msm_loss(
    model,
    x,
    x_mark,
    y0,
    t,
    f_phi_x,
    g_psi_x,
    y_sigma,
    alphas_bar_sqrt,
    one_minus_alphas_bar_sqrt,
    betas_tilde,
    betas_bar,
    config: MSMConfig,
):
    """Marginal Score Matching auxiliary loss (prior_sample mode).

    Returns (loss_msm, msm_cache). See module docstring for the math. `y0` is used
    only for shape/device/dtype; its values are NOT used (the pseudo future is
    sampled from the prior).
    """
    if config.mode != "prior_sample":
        raise NotImplementedError(
            f"compute_msm_loss requires mode='prior_sample' (got '{config.mode}')."
        )

    # 1) conditional prior N(f_phi, g_psi)
    mean = f_phi_x
    var = _as_variance(g_psi_x)

    # 2) detach so MSM trains ONLY the denoiser, not the estimators
    if config.detach_prior:
        mean = mean.detach()
        var = var.detach()

    # 3) numerical stability
    var = torch.clamp(var, min=config.min_var)

    # 4) sample a pseudo future from the conditional prior
    z = torch.randn_like(y0)
    y0_tilde = mean + torch.sqrt(var) * z

    # 5) build Y_t_MSM with NsDiff's OWN forward diffusion (same as DSM)
    forward_noise = cal_forward_noise(betas_tilde, betas_bar, var, y_sigma, t)
    noise_msm = torch.randn_like(y0)                 # standardized noise (the target)
    scaled_noise = noise_msm * torch.sqrt(forward_noise)
    yt_msm = q_sample(
        y0_tilde, mean, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, t, noise=scaled_noise
    )

    # 6) denoiser prediction, SAME call signature as the DSM path
    eps_pred_msm, _sigma_msm = model(x, x_mark, yt_msm, mean, var, t)

    # 7) MSM loss: epsilon-parameterized, target is the standardized noise
    loss_msm = (eps_pred_msm - noise_msm).square().mean()

    msm_cache = {
        "Y0_tilde": y0_tilde.detach(),
        "Yt_msm": yt_msm.detach(),
        "noise_msm": noise_msm.detach(),
        "t": t.detach(),
    }
    return loss_msm, msm_cache


# =====================================================================
# Mode B: input_perturb (MSM-IP) -- single-path input perturbation
# =====================================================================
def _ramp_factor(t: torch.Tensor, num_timesteps: int) -> torch.Tensor:
    """Linear ramp t/(T-1) in [0,1], shape (n,). 0 at clean end, 1 at noisy end."""
    denom = max(int(num_timesteps) - 1, 1)
    return t.float() / denom


def msm_extra_variance(alphas_cumprod, t, gx, strength, num_timesteps, min_var=1e-5):
    """Closed-form per-feature extra variance: strength * ramp_t * abar_t * gx.

    gx is DETACHED here: the perturbation magnitude is a fixed input augmentation,
    not a differentiable path (otherwise the model could shrink gx to weaken its
    own perturbation, collapsing gx toward zero and breaking forward_noise>=0).
    """
    if strength <= 0.0:
        return torch.zeros_like(gx)
    gx_d = _as_variance(gx).detach()
    abar_t = extract(alphas_cumprod, t, gx_d)                  # (n,1,1)
    ramp_t = _ramp_factor(t, num_timesteps)                    # (n,)
    ramp_t = ramp_t.view(-1, *([1] * (gx_d.dim() - 1)))       # (n,1,1)
    extra = strength * ramp_t * abar_t * gx_d                   # (n,O,N)
    return extra.clamp(min=0.0)


def perturb_x_t(x_t, alphas_cumprod, t, gx, config: MSMConfig, num_timesteps):
    """Widen the DSM training input toward the marginal (input_perturb mode).

    No-op when disabled / wrong mode / weight<=0. The regression target is NOT
    changed by the caller, so the reverse sampler stays valid. `config.weight` is
    used as the perturbation strength.
    """
    if not config.enabled or config.mode != "input_perturb" or config.weight <= 0.0:
        return x_t
    extra_var = msm_extra_variance(
        alphas_cumprod, t, gx, config.weight, num_timesteps, config.min_var
    )
    xi = torch.randn_like(x_t)
    return x_t + torch.sqrt(extra_var) * xi
