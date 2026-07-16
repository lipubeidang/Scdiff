"""Small, bounded temporal refinement of NsDiff's conditional variance.

The module deliberately leaves NsDiff's signal schedule, conditional mean,
and reverse equations unchanged.  It only replaces ``g_x`` by a convex blend
with a short local temporal average and bounds the relative change.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def refine_local_variance(
    gx: torch.Tensor,
    *,
    strength: float = 0.10,
    kernel_size: int = 3,
    max_relative_change: float = 0.05,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Return a positive variance changed by at most ``max_relative_change``.

    ``gx`` has shape ``[batch, horizon, channel]``.  The smoothing uses only
    the conditional variance curve predicted from history; no future labels
    enter this operation.
    """
    if gx.ndim != 3:
        raise ValueError(f"gx must have shape [B,H,C], got {tuple(gx.shape)}")
    weight = float(strength)
    if not 0.0 <= weight <= 1.0:
        raise ValueError("strength must lie in [0, 1]")
    limit = float(max_relative_change)
    if not 0.0 <= limit < 1.0:
        raise ValueError("max_relative_change must lie in [0, 1)")
    kernel = int(kernel_size)
    if kernel < 1 or kernel % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")

    variance = gx.clamp_min(float(eps))
    if weight == 0.0 or kernel == 1 or variance.shape[1] == 1:
        return variance

    # Average along forecast horizon independently for every sample/channel.
    sequence = variance.transpose(1, 2)
    pad = kernel // 2
    sequence = F.pad(sequence, (pad, pad), mode="replicate")
    local_average = F.avg_pool1d(sequence, kernel_size=kernel, stride=1)
    local_average = local_average.transpose(1, 2)

    blended = (1.0 - weight) * variance + weight * local_average
    ratio = blended / variance
    ratio = ratio.clamp(min=1.0 - limit, max=1.0 + limit)
    return variance * ratio

