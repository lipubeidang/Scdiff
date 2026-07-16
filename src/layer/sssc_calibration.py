"""Label-free output calibration for SSSC forecast ensembles.

The calibration artifact is deliberately data-only.  It may be fitted on a
validation split, but applying it only consumes model predictions, the
conditional prior, and the observed context -- never forecast targets.
"""

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from src.layer.patch_stc import calibrate_output_spectrum


_SCHEMA_VERSION = 1
_SUPPORTED_ANCHORS = frozenset({"prior", "daily", "weekly", "last"})
_REQUIRED_ARTIFACT_FIELDS = frozenset(
    {
        "schema_version",
        "block_len",
        "anchor_names",
        "location_coefficients",
        "location_strength",
        "spread_rho",
    }
)
_OPTIONAL_ARTIFACT_FIELDS = frozenset(
    {
        "rank_offsets",
        "rank_strength",
        "spectral_target_shares",
        "spectral_patch_len",
        "spectral_strength",
        "spectral_factor_min",
        "spectral_factor_max",
    }
)
_CALIBRATION_ARTIFACT_FIELDS = (
    _REQUIRED_ARTIFACT_FIELDS | _OPTIONAL_ARTIFACT_FIELDS
)


def _is_positive_integer(value):
    return not isinstance(value, bool) and isinstance(value, int) and value > 0


def _finite_scalar(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite scalar, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def _validate_anchor_names(names):
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        raise ValueError("anchor_names must be a sequence of anchor names")
    normalized = []
    for name in names:
        if not isinstance(name, str):
            raise ValueError(f"anchor name must be a string, got {name!r}")
        name = name.strip().lower()
        if name not in _SUPPORTED_ANCHORS:
            choices = ", ".join(sorted(_SUPPORTED_ANCHORS))
            raise ValueError(f"unsupported anchor {name!r}; expected one of: {choices}")
        normalized.append(name)
    if len(set(normalized)) != len(normalized):
        raise ValueError("anchor_names must not contain duplicates")
    return normalized


def _as_finite_tensor(name, value, *, device=None, dtype=None):
    try:
        tensor = torch.as_tensor(value, device=device, dtype=dtype)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} must be a regular numeric array") from exc
    if not torch.is_floating_point(tensor):
        tensor = tensor.to(dtype=torch.get_default_dtype())
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def _has_coefficients(value):
    return value is not None and not (
        isinstance(value, (list, tuple)) and len(value) == 0
    )


def _resolve_calibration(document):
    if not isinstance(document, Mapping):
        raise ValueError("SSSC calibration must be a mapping")
    artifact_type = document.get("type")
    if artifact_type is not None and artifact_type != "sssc_output_calibration":
        raise ValueError(
            "type must be 'sssc_output_calibration' when provided, got "
            f"{artifact_type!r}"
        )
    if "calibration" not in document:
        return document

    nested = document["calibration"]
    if not isinstance(nested, Mapping):
        raise ValueError("calibration must be a mapping")
    duplicated = (_CALIBRATION_ARTIFACT_FIELDS - {"schema_version"}).intersection(
        document
    )
    if duplicated:
        raise ValueError(
            "calibration fields must be entirely top-level or inside calibration; "
            "duplicated outer fields: " + ", ".join(sorted(duplicated))
        )
    core = dict(nested)
    outer_version = document.get("schema_version")
    nested_version = core.get("schema_version")
    if (
        outer_version is not None
        and nested_version is not None
        and outer_version != nested_version
    ):
        raise ValueError("outer and nested schema_version values must agree")
    if nested_version is None and outer_version is not None:
        core["schema_version"] = outer_version
    return core


def _validate_artifact(document, *, require_all_fields):
    calibration = _resolve_calibration(document)
    if require_all_fields:
        missing = sorted(_REQUIRED_ARTIFACT_FIELDS.difference(calibration))
        if missing:
            raise ValueError(
                "SSSC calibration artifact is missing required fields: "
                + ", ".join(missing)
            )
    if not calibration:
        return calibration

    version = calibration.get("schema_version", _SCHEMA_VERSION)
    if isinstance(version, bool) or version != _SCHEMA_VERSION:
        raise ValueError(
            f"unsupported SSSC calibration schema_version {version!r}; "
            f"expected {_SCHEMA_VERSION}"
        )
    block_len = calibration.get("block_len", 1)
    if not _is_positive_integer(block_len):
        raise ValueError(f"block_len must be a positive integer, got {block_len!r}")

    names = _validate_anchor_names(calibration.get("anchor_names", []))
    strength = _finite_scalar(
        "location_strength", calibration.get("location_strength", 0.0)
    )
    del strength

    coefficients = calibration.get("location_coefficients")
    coefficient_tensor = None
    if _has_coefficients(coefficients):
        coefficient_tensor = _as_finite_tensor("location_coefficients", coefficients)
        if coefficient_tensor.ndim != 3:
            raise ValueError(
                "location_coefficients must have shape [P, C, F], got "
                f"{tuple(coefficient_tensor.shape)}"
            )
        if coefficient_tensor.shape[0] < 1 or coefficient_tensor.shape[1] < 1:
            raise ValueError("location_coefficients P and C dimensions must be non-empty")
        if coefficient_tensor.shape[2] != len(names):
            raise ValueError(
                "location_coefficients F dimension must equal len(anchor_names): "
                f"got F={coefficient_tensor.shape[2]} and {len(names)} names"
            )

    rho = calibration.get("spread_rho", 1.0)
    rho_tensor = _as_finite_tensor("spread_rho", rho)
    if rho_tensor.ndim not in (0, 2):
        raise ValueError(
            "spread_rho must be a scalar or have shape [P, C], got "
            f"{tuple(rho_tensor.shape)}"
        )
    if rho_tensor.ndim == 2 and (rho_tensor.shape[0] < 1 or rho_tensor.shape[1] < 1):
        raise ValueError("spread_rho P and C dimensions must be non-empty")
    if not bool((rho_tensor > 0).all()):
        raise ValueError("spread_rho must contain only positive values")
    if coefficient_tensor is not None and rho_tensor.ndim == 2:
        if rho_tensor.shape != coefficient_tensor.shape[:2]:
            raise ValueError(
                "spread_rho [P, C] shape must match location_coefficients: "
                f"got {tuple(rho_tensor.shape)} and "
                f"{tuple(coefficient_tensor.shape[:2])}"
            )

    rank_strength = _finite_scalar(
        "rank_strength", calibration.get("rank_strength", 0.0)
    )
    if rank_strength < 0.0:
        raise ValueError("rank_strength must be nonnegative")

    rank_tensor = None
    if "rank_offsets" in calibration:
        rank_tensor = _as_finite_tensor("rank_offsets", calibration["rank_offsets"])
        if rank_tensor.ndim != 3:
            raise ValueError(
                "rank_offsets must have shape [P, C, S], got "
                f"{tuple(rank_tensor.shape)}"
            )
        if any(size < 1 for size in rank_tensor.shape):
            raise ValueError("rank_offsets P, C, and S dimensions must be non-empty")
        if coefficient_tensor is not None:
            if rank_tensor.shape[:2] != coefficient_tensor.shape[:2]:
                raise ValueError(
                    "rank_offsets [P, C] shape must match location_coefficients: "
                    f"got {tuple(rank_tensor.shape[:2])} and "
                    f"{tuple(coefficient_tensor.shape[:2])}"
                )
        if rho_tensor.ndim == 2 and rank_tensor.shape[:2] != rho_tensor.shape:
            raise ValueError(
                "rank_offsets [P, C] shape must match spread_rho: "
                f"got {tuple(rank_tensor.shape[:2])} and "
                f"{tuple(rho_tensor.shape)}"
            )
    elif rank_strength > 0.0:
        raise ValueError("rank_offsets are required when rank_strength is positive")

    spectral_patch_len = calibration.get("spectral_patch_len", 24)
    if (
        not _is_positive_integer(spectral_patch_len)
        or spectral_patch_len < 2
    ):
        raise ValueError(
            "spectral_patch_len must be an integer at least 2, got "
            f"{spectral_patch_len!r}"
        )
    spectral_strength = _finite_scalar(
        "spectral_strength", calibration.get("spectral_strength", 0.0)
    )
    if spectral_strength < 0.0:
        raise ValueError("spectral_strength must be nonnegative")
    spectral_factor_min = _finite_scalar(
        "spectral_factor_min", calibration.get("spectral_factor_min", 0.5)
    )
    spectral_factor_max = _finite_scalar(
        "spectral_factor_max", calibration.get("spectral_factor_max", 2.0)
    )
    if spectral_factor_min <= 0.0 or spectral_factor_max < spectral_factor_min:
        raise ValueError(
            "spectral factor bounds must satisfy "
            "0 < spectral_factor_min <= spectral_factor_max"
        )

    spectral_tensor = None
    if "spectral_target_shares" in calibration:
        spectral_tensor = _as_finite_tensor(
            "spectral_target_shares", calibration["spectral_target_shares"]
        )
        if spectral_tensor.ndim != 3:
            raise ValueError(
                "spectral_target_shares must have shape [P, J, C], got "
                f"{tuple(spectral_tensor.shape)}"
            )
        if any(size < 1 for size in spectral_tensor.shape):
            raise ValueError(
                "spectral_target_shares P, J, and C dimensions must be non-empty"
            )
        if not bool((spectral_tensor > 0).all()):
            raise ValueError(
                "spectral_target_shares must contain only strictly positive values"
            )

        spectral_channels = spectral_tensor.shape[2]
        if (
            coefficient_tensor is not None
            and spectral_channels != coefficient_tensor.shape[1]
        ):
            raise ValueError(
                "spectral_target_shares C dimension must match "
                "location_coefficients: got "
                f"{spectral_channels} and {coefficient_tensor.shape[1]}"
            )
        if rho_tensor.ndim == 2 and spectral_channels != rho_tensor.shape[1]:
            raise ValueError(
                "spectral_target_shares C dimension must match spread_rho: got "
                f"{spectral_channels} and {rho_tensor.shape[1]}"
            )
        if rank_tensor is not None and spectral_channels != rank_tensor.shape[1]:
            raise ValueError(
                "spectral_target_shares C dimension must match rank_offsets: got "
                f"{spectral_channels} and {rank_tensor.shape[1]}"
            )
    elif spectral_strength > 0.0:
        raise ValueError(
            "spectral_target_shares are required when spectral_strength is positive"
        )
    return calibration


def load_sssc_calibration(path):
    """Load and structurally validate a version-1 JSON calibration artifact."""
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8") as handle:
            calibration = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not load SSSC calibration from {path}: {exc}") from exc
    _validate_artifact(calibration, require_all_fields=True)
    return calibration


def _validate_forecast_tensor(name, value, ndim):
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if value.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got {tuple(value.shape)}")
    if not torch.is_floating_point(value):
        raise ValueError(f"{name} must have a floating-point dtype")
    if any(size < 1 for size in value.shape):
        raise ValueError(f"{name} dimensions must be non-empty, got {tuple(value.shape)}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")


def _validate_periods(periods):
    if isinstance(periods, (str, bytes)) or not isinstance(periods, Sequence):
        raise ValueError("periods must be a two-element sequence [daily, weekly]")
    if len(periods) != 2 or not all(_is_positive_integer(value) for value in periods):
        raise ValueError("periods must contain two positive integers [daily, weekly]")
    return int(periods[0]), int(periods[1])


def _periodic_anchor(context, horizon, period, name):
    if context.shape[1] < period:
        raise ValueError(
            f"context length {context.shape[1]} is shorter than the {name} period {period}"
        )
    cycle = context[:, -period:, :]
    repeats = (horizon + period - 1) // period
    return cycle.repeat(1, repeats, 1)[:, :horizon, :]


def build_sssc_anchors(pred_mean, prior, context, names, periods=(24, 168)):
    """Build label-free SSSC location anchors in the requested feature order.

    ``daily`` and ``weekly`` repeat the final full period of the observed
    context.  Thus forecast step zero is aligned with the oldest observation
    in that final period, i.e. the observation exactly one period ago.
    """
    _validate_forecast_tensor("pred_mean", pred_mean, 3)
    _validate_forecast_tensor("prior", prior, 3)
    _validate_forecast_tensor("context", context, 3)
    batch, horizon, channels = pred_mean.shape
    if prior.shape != pred_mean.shape:
        raise ValueError(
            "prior must match pred_mean shape [B, H, C], got "
            f"{tuple(prior.shape)} and {tuple(pred_mean.shape)}"
        )
    if context.shape[0] != batch or context.shape[2] != channels:
        raise ValueError(
            "context batch/channel dimensions must match pred_mean, got "
            f"{tuple(context.shape)} and {tuple(pred_mean.shape)}"
        )

    names = _validate_anchor_names(names)
    daily_period, weekly_period = _validate_periods(periods)
    prior = prior.to(device=pred_mean.device, dtype=pred_mean.dtype)
    context = context.to(device=pred_mean.device, dtype=pred_mean.dtype)
    if not names:
        return pred_mean.new_empty(batch, horizon, channels, 0)

    anchors = []
    for name in names:
        if name == "prior":
            anchor = prior
        elif name == "last":
            anchor = context[:, -1:, :].expand(batch, horizon, channels)
        elif name == "daily":
            anchor = _periodic_anchor(context, horizon, daily_period, name)
        else:  # weekly
            anchor = _periodic_anchor(context, horizon, weekly_period, name)
        anchors.append(anchor)
    return torch.stack(anchors, dim=-1)


def _expand_blocks(values, block_len, horizon):
    return values.repeat_interleave(block_len, dim=0)[:horizon]


def _average_tied_ranks(values, sorted_reference):
    """Give equal input members equal outputs without breaking rank monotonicity."""
    group_ids = torch.zeros_like(sorted_reference, dtype=torch.long)
    if sorted_reference.shape[1] > 1:
        changes = sorted_reference[:, 1:] != sorted_reference[:, :-1]
        group_ids[:, 1:] = changes.to(dtype=torch.long).cumsum(dim=1)

    sums = torch.zeros_like(values)
    counts = torch.zeros_like(values)
    sums.scatter_add_(1, group_ids, values)
    counts.scatter_add_(1, group_ids, torch.ones_like(values))
    group_means = sums / counts.clamp_min(1)
    return group_means.gather(1, group_ids)


def _apply_rank_calibration(preds, rank_offsets_hcs, rank_strength):
    """Apply centered rank offsets while preserving sample identities and mean."""
    sorted_values, original_member_indices = torch.sort(preds, dim=1)
    # Compute the target in canonical rank order.  Besides being the same
    # mathematical ensemble mean, this makes the floating-point result exactly
    # invariant to a permutation of the incoming member axis.
    target_mean = sorted_values.mean(dim=1, keepdim=True)

    centered_offsets = rank_offsets_hcs - rank_offsets_hcs.mean(
        dim=-1, keepdim=True
    )
    rank_delta = centered_offsets.permute(2, 0, 1).unsqueeze(0)
    adjusted_ranks = sorted_values + rank_strength * rank_delta

    # Arbitrary offsets can cross.  Sorting again makes the rank map monotone.
    adjusted_ranks = torch.sort(adjusted_ranks, dim=1).values
    adjusted_ranks = _average_tied_ranks(adjusted_ranks, sorted_values)

    # A common translation preserves ordering.  Repeat once to remove the tiny
    # residual that can remain after a floating-point reduction/addition pair.
    adjusted_ranks = adjusted_ranks + (
        target_mean - adjusted_ranks.mean(dim=1, keepdim=True)
    )
    adjusted_ranks = adjusted_ranks + (
        target_mean - adjusted_ranks.mean(dim=1, keepdim=True)
    )

    calibrated = torch.empty_like(preds)
    calibrated.scatter_(1, original_member_indices, adjusted_ranks)
    return calibrated


def apply_sssc_calibration(preds, prior, context, calibration):
    """Apply a version-1 SSSC calibration to ``preds[B, S, H, C]``.

    Location is calibrated first using block/channel/anchor coefficients::

        mu' = mu + strength * sum_f beta_f * (anchor_f - mu)

    Ensemble deviations are then multiplied by ``spread_rho`` around the
    *original* mean and re-centered at ``mu'``.  Finally, optional centered
    ``rank_offsets[P, C, S]`` reshape the sorted ensemble without moving its
    post-location/spread mean.  Finally, optional validation-fitted
    ``spectral_target_shares[P, J, C]`` transport the residual spectrum while
    preserving that mean.  Targets are intentionally not accepted by this
    interface.
    """
    _validate_forecast_tensor("preds", preds, 4)
    calibration = _validate_artifact(calibration, require_all_fields=False)

    batch, _, horizon, channels = preds.shape
    pred_mean = preds.mean(dim=1)
    _validate_forecast_tensor("prior", prior, 3)
    _validate_forecast_tensor("context", context, 3)
    if prior.shape != (batch, horizon, channels):
        raise ValueError(
            "prior must have shape [B, H, C] matching preds, got "
            f"{tuple(prior.shape)}"
        )
    if context.shape[0] != batch or context.shape[2] != channels:
        raise ValueError(
            "context must have matching B and C dimensions, got "
            f"{tuple(context.shape)} for preds {tuple(preds.shape)}"
        )

    if not calibration:
        return preds
    block_len = int(calibration.get("block_len", 1))
    expected_patches = (horizon + block_len - 1) // block_len
    names = _validate_anchor_names(calibration.get("anchor_names", []))
    strength = _finite_scalar(
        "location_strength", calibration.get("location_strength", 0.0)
    )

    raw_coefficients = calibration.get("location_coefficients")
    coefficients = None
    if _has_coefficients(raw_coefficients):
        coefficients = _as_finite_tensor(
            "location_coefficients",
            raw_coefficients,
            device=preds.device,
            dtype=preds.dtype,
        )
        expected_shape = (expected_patches, channels, len(names))
        if coefficients.shape != expected_shape:
            raise ValueError(
                "location_coefficients must have shape [ceil(H/block_len), C, F] "
                f"={expected_shape}, got {tuple(coefficients.shape)}"
            )

    rho = _as_finite_tensor(
        "spread_rho",
        calibration.get("spread_rho", 1.0),
        device=preds.device,
        dtype=preds.dtype,
    )
    if rho.ndim == 2:
        expected_rho_shape = (expected_patches, channels)
        if rho.shape != expected_rho_shape:
            raise ValueError(
                f"spread_rho must have shape {expected_rho_shape}, got {tuple(rho.shape)}"
            )
        rho_hc = _expand_blocks(rho, block_len, horizon)
    else:
        rho_hc = rho

    rank_strength = _finite_scalar(
        "rank_strength", calibration.get("rank_strength", 0.0)
    )
    raw_rank_offsets = calibration.get("rank_offsets")
    rank_offsets_hcs = None
    if raw_rank_offsets is not None:
        rank_offsets = _as_finite_tensor(
            "rank_offsets",
            raw_rank_offsets,
            device=preds.device,
            dtype=preds.dtype,
        )
        expected_rank_shape = (expected_patches, channels, preds.shape[1])
        if rank_offsets.shape != expected_rank_shape:
            raise ValueError(
                "rank_offsets must have shape [ceil(H/block_len), C, S] "
                f"={expected_rank_shape}, got {tuple(rank_offsets.shape)}"
            )
        rank_offsets_hcs = _expand_blocks(rank_offsets, block_len, horizon)

    spectral_strength = _finite_scalar(
        "spectral_strength", calibration.get("spectral_strength", 0.0)
    )
    spectral_active = spectral_strength != 0.0

    location_active = (
        coefficients is not None
        and strength != 0.0
        and bool((coefficients != 0).any())
    )
    spread_active = not bool((rho == 1).all())
    rank_active = (
        rank_offsets_hcs is not None
        and rank_strength != 0.0
        and bool(
            (
                rank_offsets_hcs
                - rank_offsets_hcs.mean(dim=-1, keepdim=True)
            ).ne(0).any()
        )
    )
    if (
        not location_active
        and not spread_active
        and not rank_active
        and not spectral_active
    ):
        return preds

    if location_active or spread_active or rank_active:
        if rank_active:
            # Rank calibration promises sample-permutation equivariance.  A mean
            # reduced in canonical sorted order avoids order-dependent roundoff in
            # the preceding location/spread calculation as well.
            pred_mean = torch.sort(preds, dim=1).values.mean(dim=1)

        corrected_mean = pred_mean
        if location_active:
            anchors = build_sssc_anchors(pred_mean, prior, context, names)
            coefficients_hcf = _expand_blocks(coefficients, block_len, horizon)
            delta = (
                (anchors - pred_mean.unsqueeze(-1))
                * coefficients_hcf.unsqueeze(0)
            ).sum(dim=-1)
            corrected_mean = pred_mean + strength * delta

        residual = preds - pred_mean.unsqueeze(1)
        if rho_hc.ndim == 0:
            scaled_residual = rho_hc * residual
        else:
            scaled_residual = rho_hc.unsqueeze(0).unsqueeze(0) * residual
        calibrated = corrected_mean.unsqueeze(1) + scaled_residual
        if rank_active:
            calibrated = _apply_rank_calibration(
                calibrated, rank_offsets_hcs, rank_strength
            )
    else:
        # Preserve exact equivalence with a direct production-helper call for
        # spectrum-only artifacts; reconstructing around the mean can add
        # otherwise unnecessary floating-point roundoff.
        calibrated = preds

    if spectral_active:
        calibrated = calibrate_output_spectrum(
            calibrated,
            calibration["spectral_target_shares"],
            patch_len=calibration.get("spectral_patch_len", 24),
            strength=spectral_strength,
            factor_min=calibration.get("spectral_factor_min", 0.5),
            factor_max=calibration.get("spectral_factor_max", 2.0),
        )
    return calibrated


__all__ = [
    "apply_sssc_calibration",
    "build_sssc_anchors",
    "load_sssc_calibration",
]
