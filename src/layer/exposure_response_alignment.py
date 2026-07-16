"""Per-step denoiser-response alignment for gx-only NsDiff sampling.

The adapter is trained offline on paired states:

* a free-running reverse state seen at inference; and
* a correctly distributed state at the same nominal diffusion time.

It predicts the difference between the frozen denoiser's clean-state responses
on those two inputs.  At inference the predicted response correction is used
inside every reverse mean.  This changes the next denoiser input directly,
instead of only rescaling the sampled residual around the current (possibly
biased) clean-state estimate.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.layer.nsdiff_utils import (
    EPS,
    adapt_terminal_start,
    calc_gammas,
    extract,
    p_sample_prior_to_terminal,
)
from src.layer.rclr_v1 import linear_history_anchor


class ExposureResponseAdapter(nn.Module):
    """Predict a trajectory-specific correction to the denoiser's x0 response."""

    def __init__(self, channels: int, hidden: int = 64, max_ratio: float = 2.0):
        super().__init__()
        self.channels = int(channels)
        self.hidden = int(hidden)
        self.max_ratio = float(max_ratio)
        # y_t, raw x0, bounded epsilon, x0 temporal inconsistency,
        # history anchor, log conditional scale, and a scalar time map.
        in_channels = self.channels * 6 + 1
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, self.hidden, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(
                self.hidden, self.hidden, kernel_size=3, padding=2, dilation=2
            ),
            nn.SiLU(),
            nn.Conv1d(
                self.hidden, self.hidden, kernel_size=3, padding=4, dilation=4
            ),
            nn.SiLU(),
            nn.Conv1d(self.hidden, self.channels, kernel_size=3, padding=1),
        )
        # Identity at initialization makes strength=0 and an untrained adapter
        # exactly equivalent to the baseline reverse sampler.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def normalized_delta(
        self,
        history: torch.Tensor,
        state: torch.Tensor,
        x0_raw: torch.Tensor,
        eps_raw: torch.Tensor,
        previous_x0: torch.Tensor | None,
        prior: torch.Tensor,
        gx: torch.Tensor,
        t: int,
        n_steps: int,
    ) -> torch.Tensor:
        scale = gx.clamp_min(EPS).sqrt()
        history_anchor = linear_history_anchor(history, x0_raw.shape[1])
        if previous_x0 is None:
            inconsistency = torch.zeros_like(x0_raw)
        else:
            inconsistency = (x0_raw - previous_x0) / scale
        time_value = float(t) / float(max(int(n_steps) - 1, 1))
        time_map = torch.full_like(x0_raw[:, :, :1], time_value)
        features = torch.cat(
            [
                (state - prior) / scale,
                (x0_raw - prior) / scale,
                torch.tanh(eps_raw / 4.0),
                inconsistency,
                (history_anchor - prior) / scale,
                torch.tanh(torch.log(scale.clamp_min(1e-4))),
                time_map,
            ],
            dim=2,
        )
        raw = self.net(features.transpose(1, 2)).transpose(1, 2)
        return self.max_ratio * torch.tanh(raw)

    def correction(self, *args, **kwargs) -> torch.Tensor:
        gx = args[6] if len(args) > 6 else kwargs["gx"]
        return self.normalized_delta(*args, **kwargs) * gx.clamp_min(EPS).sqrt()


def clean_estimate(
    model,
    x: torch.Tensor,
    x_mark: torch.Tensor,
    state: torch.Tensor,
    prior: torch.Tensor,
    gx: torch.Tensor,
    t: int,
    one_minus_alphas_bar_sqrt: torch.Tensor,
    betas_bar: torch.Tensor,
):
    """Frozen NsDiff clean response using the nominal schedule at ``t``."""
    device = state.device
    t_tensor = torch.tensor([int(t)], device=device)
    eps_theta, sigma_theta = model(x, x_mark, state, prior, gx, t_tensor)
    if str(getattr(model, "forward_process", "nsdiff")) == "history_decoupled":
        from src.layer.history_decoupled_bridge import (
            clean_from_noise_history_decoupled,
        )
        x0_raw = clean_from_noise_history_decoupled(
            state, prior, gx, t_tensor, eps_theta, model
        )
        return x0_raw, eps_theta, sigma_theta, t_tensor
    sqrt_one_minus = extract(one_minus_alphas_bar_sqrt, t_tensor, state)
    sqrt_alpha = (1.0 - sqrt_one_minus.square()).clamp_min(EPS).sqrt()
    beta_bar = extract(betas_bar, t_tensor, state)
    noise_std = (beta_bar * gx).clamp_min(EPS).sqrt()
    x0_raw = (
        state - (1.0 - sqrt_alpha) * prior - eps_theta * noise_std
    ) / sqrt_alpha.clamp_min(EPS)
    return x0_raw, eps_theta, sigma_theta, t_tensor


@torch.no_grad()
def p_sample_loop_pe_exposure_response(
    model,
    x,
    x_mark,
    y_0_hat,
    gx,
    y_T_mean,
    n_steps,
    alphas,
    one_minus_alphas_bar_sqrt,
    alphas_cumprod,
    alphas_cumprod_sum,
    alpha_bar_prev,
    alphas_cumprod_sum_prev,
    betas_tiled,
    betas_bar,
    betas_tiled_m_1,
    betas_bar_m_1,
    adapter: ExposureResponseAdapter,
    strength: float = 1.0,
    active_steps=None,
    group_size: int = 1,
    center_only: bool = False,
    center_blend: float = 0.0,
    context_anchor_steps=None,
    context_anchor_weight_last: float = 0.0,
    context_anchor_weight_prior: float = 0.0,
    context_anchor_strength: float = 0.0,
    terminal_adapter=None,
    terminal_start_scale: float = 1.0,
    prior_terminal_bridge=None,
    virtual_prior_step: bool = False,
):
    """Run NsDiff while aligning the denoiser response at every input state."""
    state = adapt_terminal_start(
        y_T_mean,
        gx,
        terminal_adapter,
        terminal_start_scale,
        prior_terminal_bridge,
    ).to(x.device)
    if virtual_prior_step:
        state = p_sample_prior_to_terminal(
            model,
            x,
            x_mark,
            state,
            y_0_hat,
            gx,
            y_T_mean,
            n_steps,
            torch.sqrt(alphas_cumprod),
            betas_bar,
        )

    history = x[:, :, -gx.shape[2]:]
    active = None if active_steps is None else {int(step) for step in active_steps}
    anchor_active = (
        None
        if context_anchor_steps is None
        else {int(step) for step in context_anchor_steps}
    )
    weight = float(strength)
    previous_x0 = None
    sequence = [state]

    def align_delta(delta):
        if not bool(center_only) or int(group_size) <= 1:
            return delta
        size = int(group_size)
        if delta.shape[0] % size != 0:
            raise ValueError(
                f"center-only response alignment requires batch "
                f"{delta.shape[0]} divisible by group_size={size}"
            )
        batch = delta.shape[0] // size
        grouped = delta.reshape(batch, size, *delta.shape[1:])
        shared = grouped.mean(dim=1, keepdim=True)
        blend = min(max(float(center_blend), 0.0), 1.0)
        aligned = shared + blend * (grouped - shared)
        return aligned.reshape_as(delta)

    def apply_context_anchor(x0_estimate, step):
        """Shift the ensemble center toward inference-visible history anchors.

        The same shift is applied to every member in a sampling group, so the
        centered ensemble residual is unchanged at the intervention itself.
        """
        anchor_strength = float(context_anchor_strength)
        if anchor_strength == 0.0:
            return x0_estimate
        if anchor_active is not None and int(step) not in anchor_active:
            return x0_estimate
        size = int(group_size)
        if size <= 0 or x0_estimate.shape[0] % size != 0:
            raise ValueError(
                "context-anchor correction requires the tiled batch to be "
                f"divisible by group_size={size}; got {x0_estimate.shape[0]}"
            )
        batch = x0_estimate.shape[0] // size
        grouped = x0_estimate.reshape(batch, size, *x0_estimate.shape[1:])
        center = grouped.mean(dim=1, keepdim=True)
        history_grouped = history.reshape(batch, size, *history.shape[1:])
        prior_grouped = y_T_mean.reshape(batch, size, *y_T_mean.shape[1:])
        last = history_grouped[:, :1, -1:, :].expand_as(center)
        prior = prior_grouped[:, :1]
        center_delta = (
            float(context_anchor_weight_last) * (last - center)
            + float(context_anchor_weight_prior) * (prior - center)
        )
        return (grouped + anchor_strength * center_delta).reshape_as(x0_estimate)

    for t in reversed(range(1, int(n_steps))):
        x0_raw, eps_raw, sigma_theta, t_tensor = clean_estimate(
            model,
            x,
            x_mark,
            state,
            y_T_mean,
            gx,
            t,
            one_minus_alphas_bar_sqrt,
            betas_bar,
        )
        if active is None or int(t) in active:
            delta = adapter.correction(
                history,
                state,
                x0_raw,
                eps_raw,
                previous_x0,
                y_T_mean,
                gx,
                t,
                n_steps,
            )
            delta = align_delta(delta)
            x0_used = x0_raw + weight * delta
        else:
            x0_used = x0_raw
        x0_used = apply_context_anchor(x0_used, t)

        if str(getattr(model, "forward_process", "nsdiff")) == "history_decoupled":
            from src.layer.history_decoupled_bridge import (
                posterior_history_decoupled,
            )
            mean, analytic_variance = posterior_history_decoupled(
                x0_used, state, y_T_mean, gx, t_tensor, model
            )
        else:
            gamma_0, gamma_1, gamma_2 = calc_gammas(
                alphas,
                alphas_cumprod,
                alphas_cumprod_sum,
                alpha_bar_prev,
                alphas_cumprod_sum_prev,
                betas_tiled_m_1,
                betas_bar_m_1,
                gx,
                gx,
                t_tensor,
            )
            mean = gamma_0 * x0_used + gamma_1 * state + gamma_2 * y_T_mean
        if (
            str(getattr(model, "forward_process", "nsdiff")) == "history_decoupled"
            and str(getattr(model, "bridge_reverse_variance_mode", "analytic"))
            == "analytic"
        ):
            sampling_variance = analytic_variance
        else:
            sampling_variance = sigma_theta
        state = mean + sampling_variance.clamp_min(EPS).sqrt() * torch.randn_like(state)
        previous_x0 = x0_used.detach()
        sequence.append(state)

    x0_raw, eps_raw, _sigma, _t_tensor = clean_estimate(
        model,
        x,
        x_mark,
        state,
        y_T_mean,
        gx,
        0,
        one_minus_alphas_bar_sqrt,
        betas_bar,
    )
    if active is None or 0 in active:
        delta = adapter.correction(
            history,
            state,
            x0_raw,
            eps_raw,
            previous_x0,
            y_T_mean,
            gx,
            0,
            n_steps,
        )
        delta = align_delta(delta)
        x0_raw = x0_raw + weight * delta
    x0_raw = apply_context_anchor(x0_raw, 0)
    sequence.append(x0_raw)
    return sequence
