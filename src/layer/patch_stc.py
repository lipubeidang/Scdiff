import math

import torch
import torch.nn.functional as F

from src.layer.nsdiff_utils import (
    EPS,
    extract,
    calc_gammas,
    cal_sigma_tilde,
    adapt_terminal_start,
    p_sample_prior_to_terminal,
    p_sample_t_1to0_pe,
)


def calibrate_output_ensemble(preds, anchor=None, spread_rho=1.0, anchor_lambda=0.0):
    """Calibrate an SSSC sample ensemble without touching individual labels.

    ``preds`` follows the experiment's ``[B, S, H, C]`` convention.  The
    stochastic component is scaled around the original ensemble mean, while
    the mean can be shrunk toward the already-trained conditional prior
    ``f(x)``.  The two controls are algebraically orthogonal: ``spread_rho``
    cannot move the corrected mean and ``anchor_lambda`` cannot change spread.
    """
    if preds.ndim != 4:
        raise ValueError(f"preds must have shape [B, S, H, C], got {tuple(preds.shape)}")
    spread_rho = float(spread_rho)
    anchor_lambda = float(anchor_lambda)
    if not math.isfinite(spread_rho) or spread_rho <= 0.0:
        raise ValueError(f"spread_rho must be finite and positive, got {spread_rho}")
    if not math.isfinite(anchor_lambda):
        raise ValueError(f"anchor_lambda must be finite, got {anchor_lambda}")

    # Preserve a strict spectral-only identity bit for bit.  Reconstructing
    # mean + (preds - mean) introduces roundoff that can look like a tiny gain.
    if spread_rho == 1.0 and anchor_lambda == 0.0:
        return preds

    sample_mean = preds.mean(dim=1, keepdim=True)
    corrected_mean = sample_mean
    if anchor_lambda != 0.0:
        if anchor is None:
            raise ValueError("anchor is required when anchor_lambda is non-zero")
        if anchor.shape != (preds.shape[0], preds.shape[2], preds.shape[3]):
            raise ValueError(
                "anchor must have shape [B, H, C] matching preds, got "
                f"{tuple(anchor.shape)}"
            )
        anchor = anchor.to(device=preds.device, dtype=preds.dtype).unsqueeze(1)
        corrected_mean = sample_mean + anchor_lambda * (anchor - sample_mean)
    return corrected_mean + spread_rho * (preds - sample_mean)


def calibrate_output_spectrum(
    preds,
    target_band_shares,
    *,
    patch_len=24,
    strength=1.0,
    factor_min=0.5,
    factor_max=2.0,
):
    """Transport the *output-ensemble* residual spectrum to a fixed target.

    Parameters
    ----------
    preds:
        Forecast ensemble in ``[B, S, H, C]`` convention.
    target_band_shares:
        Positive normalized (or normalizable) energy shares with shape
        ``[P, J, C]`` or ``[B, P, J, C]``.  These values are expected to be
        fitted on a calibration split; no labels are accepted by this
        inference-time function.

    The same linear spectral operator is applied to every ensemble member for
    a given case/patch/channel.  Consequently the ensemble mean is preserved.
    Each member's patch DC is left untouched and a final common rescaling
    preserves total ensemble AC energy for every case/patch/channel.  Unlike
    the reverse-step branch, the current spectrum is estimated from all output
    members rather than from one short white-noise periodogram.
    """
    if preds.ndim != 4:
        raise ValueError(
            f"preds must have shape [B, S, H, C], got {tuple(preds.shape)}"
        )
    patch_len = int(patch_len)
    if patch_len < 2:
        raise ValueError(f"patch_len must be at least 2, got {patch_len}")
    strength = _check_finite("strength", strength)
    factor_min = _check_finite("factor_min", factor_min)
    factor_max = _check_finite("factor_max", factor_max)
    if strength < 0.0:
        raise ValueError(f"strength must be non-negative, got {strength}")
    if factor_min <= 0.0 or factor_max < factor_min:
        raise ValueError(
            "factor bounds must satisfy 0 < factor_min <= factor_max"
        )
    # This early return is intentionally before target validation: disabling
    # the branch is a strict, allocation-free identity contract.
    if strength == 0.0:
        return preds

    target = torch.as_tensor(
        target_band_shares, device=preds.device, dtype=preds.dtype
    )
    if target.ndim not in {3, 4}:
        raise ValueError(
            "target_band_shares must have shape [P,J,C] or [B,P,J,C], got "
            f"{tuple(target.shape)}"
        )
    batch, _, horizon, channels = preds.shape
    n_patches = _num_patches(horizon, patch_len)
    if target.ndim == 3:
        if target.shape[0] != n_patches or target.shape[2] != channels:
            raise ValueError(
                "target_band_shares [P,J,C] does not match forecast: "
                f"got {tuple(target.shape)}, expected P={n_patches}, C={channels}"
            )
        target = target.unsqueeze(0).expand(batch, -1, -1, -1)
    elif (
        target.shape[0] != batch
        or target.shape[1] != n_patches
        or target.shape[3] != channels
    ):
        raise ValueError(
            "target_band_shares [B,P,J,C] does not match forecast: "
            f"got {tuple(target.shape)}, expected B={batch}, P={n_patches}, "
            f"C={channels}"
        )
    if not bool(torch.isfinite(target).all()) or bool((target <= 0.0).any()):
        raise ValueError("target_band_shares must be finite and strictly positive")
    target = target / target.sum(dim=2, keepdim=True).clamp_min(EPS)

    ensemble_mean = preds.mean(dim=1, keepdim=True)
    deviations = preds - ensemble_mean
    corrected_parts = []
    n_bands = int(target.shape[2])
    for patch_idx in range(n_patches):
        start = patch_idx * patch_len
        end = min(horizon, start + patch_len)
        part = deviations[:, :, start:end, :]
        valid_len = end - start
        band_slices = _make_band_slices(valid_len, n_bands, preserve_dc=True)
        if len(band_slices) != n_bands:
            raise ValueError(
                f"patch {patch_idx} of length {valid_len} has fewer than "
                f"{n_bands} non-DC RFFT bins"
            )

        # Preserve each member's patch DC exactly (up to FFT roundoff).
        part_dc = part.mean(dim=2, keepdim=True)
        part_ac = part - part_dc
        part_fft = torch.fft.rfft(part_ac, dim=2)
        fft_weights = _rfft_weights(
            valid_len, device=preds.device, dtype=part_fft.real.dtype
        )
        energies = []
        for band_start, band_end in band_slices:
            weights = fft_weights[band_start:band_end].view(1, 1, -1, 1)
            energy = (
                part_fft[:, :, band_start:band_end, :].abs().square() * weights
            ).sum(dim=(1, 2))
            energies.append(energy)
        current_energy = torch.stack(energies, dim=1).clamp_min(EPS)
        current_share = current_energy / current_energy.sum(
            dim=1, keepdim=True
        ).clamp_min(EPS)
        target_share = target[:, patch_idx, :, :]
        log_factor = 0.5 * strength * (
            torch.log(target_share.clamp_min(EPS))
            - torch.log(current_share.clamp_min(EPS))
        )
        factors = torch.exp(log_factor).clamp(factor_min, factor_max)

        corrected_fft = part_fft.clone()
        for band_idx, (band_start, band_end) in enumerate(band_slices):
            corrected_fft[:, :, band_start:band_end, :] *= factors[
                :, band_idx, :
            ].unsqueeze(1).unsqueeze(2)
        corrected_ac = torch.fft.irfft(
            corrected_fft, n=valid_len, dim=2
        )
        corrected_ac = corrected_ac - corrected_ac.mean(dim=2, keepdim=True)

        energy_before = part_ac.square().sum(dim=(1, 2), keepdim=True)
        energy_after = corrected_ac.square().sum(dim=(1, 2), keepdim=True)
        safe_after = energy_after.clamp_min(EPS)
        common_scale = torch.sqrt(energy_before / safe_after)
        common_scale = torch.where(
            energy_before > EPS, common_scale, torch.ones_like(common_scale)
        )
        corrected_part = part_dc + corrected_ac * common_scale
        corrected_parts.append(corrected_part)

    corrected_deviations = torch.cat(corrected_parts, dim=2)
    # Shared spectral factors make this zero analytically.  Remove only the
    # tiny floating-point remainder so the output mean contract is exact.
    corrected_deviations = corrected_deviations - corrected_deviations.mean(
        dim=1, keepdim=True
    )
    return ensemble_mean + corrected_deviations


def resolve_output_anchor_lambda(
    mode,
    standalone_lambda,
    *,
    prior_bridge_enabled=False,
    prior_bridge_mode="none",
    distributional_lambda=None,
):
    """Resolve the output mean-debias coefficient at a module boundary.

    A distributional terminal bridge changes the empirical direction of the
    gap between the final ensemble mean and ``f(x)``.  SSSC therefore exposes
    one explicit composition coefficient instead of silently reusing the
    standalone coefficient with the wrong sign.  Spectral-only mode remains
    mean preserving regardless of upstream modules.
    """
    mode = str(mode).strip().lower()
    if mode not in {"mean", "both"}:
        return 0.0
    standalone_lambda = float(standalone_lambda)
    if not math.isfinite(standalone_lambda):
        raise ValueError(
            f"standalone_lambda must be finite, got {standalone_lambda}"
        )
    bridge_mode = str(prior_bridge_mode).strip().lower()
    if bool(prior_bridge_enabled) and bridge_mode in {"distributional", "dist"}:
        if distributional_lambda is None:
            return standalone_lambda
        distributional_lambda = float(distributional_lambda)
        if not math.isfinite(distributional_lambda):
            raise ValueError(
                "distributional_lambda must be finite when provided, got "
                f"{distributional_lambda}"
            )
        return distributional_lambda
    return standalone_lambda


def _num_patches(horizon, patch_len):
    return max(1, (int(horizon) + int(patch_len) - 1) // int(patch_len))


def _to_patches(y, patch_len):
    bsz, horizon, channels = y.shape
    patch_len = max(1, int(patch_len))
    n_patches = _num_patches(horizon, patch_len)
    pad_len = n_patches * patch_len - horizon
    if pad_len > 0:
        y = F.pad(y.transpose(1, 2), (0, pad_len), mode="replicate").transpose(1, 2)
    return y.reshape(bsz, n_patches, patch_len, channels), horizon


def _from_patches(patches, horizon):
    bsz, n_patches, patch_len, channels = patches.shape
    return patches.reshape(bsz, n_patches * patch_len, channels)[:, :horizon, :]


def _expand_patch_values(values, horizon, patch_len):
    expanded = values.repeat_interleave(max(1, int(patch_len)), dim=1)
    return expanded[:, :horizon, :]


def _smooth_patch_values(values):
    if values.shape[1] <= 2:
        return values
    values_cf = values.transpose(1, 2)
    values_cf = F.avg_pool1d(F.pad(values_cf, (1, 1), mode="replicate"), kernel_size=3, stride=1)
    return values_cf.transpose(1, 2)


def _center_by_group(y, group_size):
    group_size = int(group_size)
    if group_size <= 1 or y.shape[0] % group_size != 0:
        return y, None
    grouped = y.reshape(y.shape[0] // group_size, group_size, *y.shape[1:])
    center = grouped.mean(dim=1, keepdim=True)
    return (grouped - center).reshape_as(y), center


def _restore_group_center(y, center, group_size):
    if center is None:
        return y
    group_size = int(group_size)
    grouped = y.reshape(y.shape[0] // group_size, group_size, *y.shape[1:])
    return (grouped + center).reshape_as(y)


def _linear_history_anchor(x_context, horizon):
    last = x_context[:, -1:, :]
    tail = x_context[:, -min(24, x_context.shape[1]):, :]
    if tail.shape[1] > 1:
        slope = (tail[:, -1:, :] - tail[:, :1, :]) / float(tail.shape[1] - 1)
    else:
        slope = torch.zeros_like(last)
    steps = torch.arange(1, horizon + 1, device=x_context.device, dtype=x_context.dtype).view(1, horizon, 1)
    return last + steps * slope


def _time_gate(t, n_steps, min_strength, max_strength, power):
    if n_steps <= 1:
        return float(max_strength)
    rho = 1.0 - float(t) / float(n_steps - 1)
    rho = min(1.0, max(0.0, rho))
    bell = math.sin(rho * math.pi)
    return float(min_strength) + (float(max_strength) - float(min_strength)) * (bell ** float(power))


def _variance_gate_from_history(x_context, horizon, patch_len, beta=0.5, min_gate=0.2):
    """Return a patch-specific forecast uncertainty gate for the mean branch.

    The previous implementation measured the within-patch variance of a linear
    extrapolation.  Equal-length patches of a line have identical variance, so
    this gate was identically one for common configurations such as H=192 and
    L=24.  Here uncertainty grows with normalized displacement from the last
    observation.  This retains the original ``[B, P, C]`` contract while making
    later forecast patches more conservative whenever the recent history has a
    non-zero innovation/trend.
    """
    anchor = _linear_history_anchor(x_context, horizon)
    hist_scale = x_context[:, -min(48, x_context.shape[1]):, :]
    scale = hist_scale.std(dim=1, keepdim=True, unbiased=False).clamp_min(EPS)
    displacement = (anchor - x_context[:, -1:, :]).abs() / scale
    displacement_patches, _ = _to_patches(displacement, patch_len)
    patch_uncertainty = displacement_patches.mean(dim=2)
    gate = (1.0 + patch_uncertainty).pow(-float(beta))
    return gate.clamp(float(min_gate), 1.0)


def _rfft_weights(patch_len, device, dtype):
    """Parseval multiplicities for a real FFT of length ``patch_len``."""
    freq_count = int(patch_len) // 2 + 1
    weights = torch.ones(freq_count, device=device, dtype=dtype)
    if int(patch_len) > 1:
        if int(patch_len) % 2 == 0:
            weights[1:-1] = 2.0
        else:
            weights[1:] = 2.0
    return weights


def _make_band_slices(patch_len, n_bands, preserve_dc=True):
    """Build non-empty, near-equal RFFT bands.

    DC is deliberately excluded by default so the spectral and patch-mean
    branches remain orthogonal ablations.
    """
    freq_count = int(patch_len) // 2 + 1
    first_bin = 1 if bool(preserve_dc) else 0
    usable_bins = freq_count - first_bin
    if usable_bins <= 0:
        return []
    band_count = min(int(n_bands), usable_bins)
    return [
        (
            first_bin + (usable_bins * band_idx) // band_count,
            first_bin + (usable_bins * (band_idx + 1)) // band_count,
        )
        for band_idx in range(band_count)
    ]


def _make_temporal_band_slices(length, n_bands, layout="log", preserve_dc=False):
    """Build 1-D frequency bands suited to time-series structure.

    ``linear`` keeps the legacy equal-bin partition.  ``log`` allocates more
    resolution to low frequencies, so a horizon such as 192 separates trend,
    daily/medium-period structure, and short-period detail instead of placing
    almost every seasonal bin in the first equal-width band.

    When ``preserve_dc`` is false, DC belongs to the lowest band.  This mirrors
    differential correction in the paper, whose low-frequency wavelet branch
    is allowed to correct the sample level.  Setting it true is an explicit
    mean-preserving ablation.
    """

    if isinstance(length, bool) or int(length) != length or int(length) < 2:
        raise ValueError(f"length must be an integer of at least 2, got {length}")
    if isinstance(n_bands, bool) or int(n_bands) != n_bands or int(n_bands) < 1:
        raise ValueError(f"n_bands must be a positive integer, got {n_bands}")
    layout = str(layout).strip().lower()
    if layout not in {"linear", "log"}:
        raise ValueError("temporal band layout must be 'linear' or 'log'")

    frequency_count = int(length) // 2 + 1
    first_bin = 1 if bool(preserve_dc) else 0
    usable_bins = frequency_count - first_bin
    band_count = min(int(n_bands), usable_bins)
    if band_count < 1:
        return []
    if layout == "linear" or band_count == 1:
        return [
            (
                first_bin + (usable_bins * band_idx) // band_count,
                first_bin + (usable_bins * (band_idx + 1)) // band_count,
            )
            for band_idx in range(band_count)
        ]

    # Split the positive-frequency bins geometrically.  DC, when active, is
    # folded into the first band without consuming an otherwise useful band.
    positive_bins = frequency_count - 1
    if positive_bins < band_count:
        return _make_temporal_band_slices(
            length, n_bands, layout="linear", preserve_dc=preserve_dc
        )
    edges = [1]
    for index in range(1, band_count):
        raw = math.exp(math.log(float(frequency_count)) * index / band_count)
        edge = int(round(raw))
        minimum = edges[-1] + 1
        maximum = frequency_count - (band_count - index)
        edges.append(min(max(edge, minimum), maximum))
    edges.append(frequency_count)
    starts = list(edges[:-1])
    if not bool(preserve_dc):
        starts[0] = 0
    return list(zip(starts, edges[1:]))


def _band_variance_gate_from_history(
    x_context,
    target_var_patch,
    patch_len,
    band_slices,
    fft_weights,
    beta=0.5,
    min_gate=0.2,
    preserve_dc=True,
):
    """Estimate a genuine per-band uncertainty gate.

    ``history_band_var`` is the Parseval variance contribution of each band in
    recent context.  ``noise_band_var`` is the same contribution expected from
    the target diffusion variance.  Their ratio is a band-specific noise share:

        target noise / (target noise + historical signal)

    Noise-dominated bands can therefore be calibrated strongly, while bands
    carrying stable historical signal are protected.  The result has shape
    ``[B, forecast_patches, bands, C]`` and, unlike the legacy patch gate, does
    not collapse to one merely because all forecast patches have equal length.
    """
    batch, n_patches, channels = target_var_patch.shape
    n_bands = len(band_slices)
    if n_bands == 0:
        return target_var_patch.new_empty(batch, n_patches, 0, channels)
    if x_context is None or float(beta) == 0.0:
        return target_var_patch.new_ones(batch, n_patches, n_bands, channels)
    if x_context.ndim != 3:
        raise ValueError(f"x_context must have shape [B, H, C], got {tuple(x_context.shape)}")
    if x_context.shape[0] != batch or x_context.shape[2] != channels:
        raise ValueError(
            "x_context batch/channel dimensions must match residual: "
            f"got {tuple(x_context.shape)}, expected B={batch}, C={channels}"
        )

    history = x_context.to(device=target_var_patch.device, dtype=target_var_patch.dtype)
    history_patches, _ = _to_patches(history, patch_len)
    if bool(preserve_dc):
        history_patches = history_patches - history_patches.mean(dim=2, keepdim=True)
    history_fft = torch.fft.rfft(history_patches, dim=2)

    history_band_vars = []
    noise_band_vars = []
    patch_len_float = float(patch_len)
    for start, end in band_slices:
        weights = fft_weights[start:end].view(1, 1, -1, 1)
        # Parseval: band contribution to time-domain mean-square is
        # sum_k w_k |X_k|^2 / L^2.
        history_band_var = (
            history_fft[:, :, start:end, :].abs().square() * weights
        ).sum(dim=2) / (patch_len_float ** 2)
        history_band_vars.append(history_band_var.mean(dim=1, keepdim=True))

        band_dof = fft_weights[start:end].sum() / patch_len_float
        noise_band_vars.append(target_var_patch * band_dof)

    history_band_var = torch.stack(history_band_vars, dim=2)
    noise_band_var = torch.stack(noise_band_vars, dim=2)
    noise_share = noise_band_var / (noise_band_var + history_band_var + EPS)
    gate = noise_share.clamp_min(EPS).pow(float(beta))
    return gate.clamp(float(min_gate), 1.0)


def _coarse_to_fine_time_weights(
    t,
    n_steps,
    n_bands,
    min_strength=0.0,
    max_strength=1.0,
    power=1.0,
    adaptive=True,
    normalize=True,
    *,
    device=None,
    dtype=None,
):
    """Return low-early/high-late weights for 1-D frequency bands.

    The reverse loop counts from ``T-1`` down to ``1``.  Consequently
    ``t/(T-1)`` is large at the noisy/coarse beginning and small near the clean
    endpoint.  Low-frequency bands follow that progress, while high-frequency
    bands use its complement; middle bands interpolate between the two.
    """

    if isinstance(n_bands, bool) or int(n_bands) != n_bands or int(n_bands) < 1:
        raise ValueError(f"n_bands must be a positive integer, got {n_bands}")
    min_strength = _check_finite("time_min", min_strength)
    max_strength = _check_finite("time_max", max_strength)
    power = _check_finite("time_power", power)
    if not 0.0 <= min_strength <= max_strength:
        raise ValueError("time strengths must satisfy 0 <= time_min <= time_max")
    if power < 0.0:
        raise ValueError("time_power must be non-negative")
    if not bool(adaptive):
        return torch.ones(int(n_bands), device=device, dtype=dtype)

    if int(n_steps) <= 1:
        early = 0.0
    else:
        early = min(1.0, max(0.0, float(t) / float(int(n_steps) - 1)))
    low_weight = early ** power
    high_weight = (1.0 - early) ** power
    if int(n_bands) == 1:
        positions = torch.full((1,), 0.5, device=device, dtype=dtype)
    else:
        positions = torch.linspace(
            0.0, 1.0, int(n_bands), device=device, dtype=dtype
        )
    schedule = (1.0 - positions) * low_weight + positions * high_weight
    schedule = min_strength + (max_strength - min_strength) * schedule
    # Keep the average correction budget fixed.  The adaptive gate should
    # redistribute effort from high to low bands (and later back), not win or
    # lose merely by changing the overall scalar strength.
    if bool(normalize):
        schedule = schedule / schedule.mean().clamp_min(EPS)
    return schedule


def _validate_snr_trigger_config(
    trigger_mode,
    bias_threshold,
    variance_adaptive,
    trigger_sidedness="two_sided",
):
    """Validate the sparse, inference-only SNR-bias trigger."""

    trigger_mode = str(trigger_mode).strip().lower()
    if trigger_mode not in {"always", "snr_once"}:
        raise ValueError("snr_trigger_mode must be 'always' or 'snr_once'")
    bias_threshold = _check_finite("snr_bias_threshold", bias_threshold)
    if bias_threshold < 0.0:
        raise ValueError("snr_bias_threshold must be non-negative")
    trigger_sidedness = str(trigger_sidedness).strip().lower()
    if trigger_sidedness not in {"low_snr", "two_sided"}:
        raise ValueError(
            "snr_trigger_sidedness must be 'low_snr' or 'two_sided'"
        )
    # The threshold is the common event detector.  ``variance_adaptive`` only
    # controls whether the event magnitude is continuously scaled by the bias;
    # keeping it false yields the F/FT ablations with a fixed event amplitude.
    del variance_adaptive
    return trigger_mode, bias_threshold, trigger_sidedness


def _validate_snr_pool_config(snr_pool, group_size, batch_size):
    snr_pool = str(snr_pool).strip().lower()
    if snr_pool not in {"trajectory", "case"}:
        raise ValueError("snr_pool must be 'trajectory' or 'case'")
    if isinstance(group_size, bool) or int(group_size) != group_size or int(group_size) < 1:
        raise ValueError("group_size must be a positive integer")
    group_size = int(group_size)
    if snr_pool == "case" and int(batch_size) % group_size != 0:
        raise ValueError(
            "case-pooled SNR requires a batch divisible by group_size; "
            f"got batch={batch_size}, group_size={group_size}"
        )
    return snr_pool, group_size


def _validate_snr_route_config(
    route_mode,
    max_gain,
    min_coherence=0.0,
    coherence_power=0.0,
    *,
    trigger_mode,
    snr_pool,
    group_size,
):
    """Validate the case-level differential router used by sparse SSSC."""

    route_mode = str(route_mode).strip().lower()
    if route_mode not in {
        "legacy",
        "case_mean",
        "case_centered",
        "case_closed_loop",
        "case_budgeted",
        "case_kernel",
    }:
        raise ValueError(
            "snr_route_mode must be 'legacy', 'case_mean', "
            "'case_centered', 'case_closed_loop', 'case_budgeted', or "
            "'case_kernel'"
        )
    max_gain = _check_finite("snr_route_max_gain", max_gain)
    if max_gain <= 0.0:
        raise ValueError("snr_route_max_gain must be positive")
    min_coherence = _check_finite(
        "snr_route_min_coherence", min_coherence
    )
    coherence_power = _check_finite(
        "snr_route_coherence_power", coherence_power
    )
    if not 0.0 <= min_coherence <= 1.0:
        raise ValueError("snr_route_min_coherence must be between 0 and 1")
    if coherence_power < 0.0:
        raise ValueError("snr_route_coherence_power must be non-negative")
    if route_mode != "legacy":
        if str(trigger_mode).strip().lower() != "snr_once":
            raise ValueError("case SNR routing requires snr_trigger_mode='snr_once'")
        if str(snr_pool).strip().lower() != "case" or int(group_size) <= 1:
            raise ValueError(
                "case SNR routing requires snr_pool='case' and group_size > 1"
            )
    return route_mode, max_gain, min_coherence, coherence_power


def _case_band_route_coherence(
    posterior_mean_delta_fft,
    reverse_var_patch,
    *,
    patch_len,
    band_slices,
    group_size,
):
    """Return label-free ensemble agreement for each case and frequency band.

    The posterior-mean differential is split into its case-shared component
    ``M`` and member-centred component ``C``.  Coherence is the fraction of
    total expected band energy carried by ``M`` after also accounting for the
    learned reverse variance.  The case value is broadcast back to every
    ensemble member, yielding ``[B, bands]`` values in ``[0, 1]``.
    """

    if posterior_mean_delta_fft.ndim != 4:
        raise ValueError(
            "posterior_mean_delta_fft must have shape [B,P,F,C], got "
            f"{tuple(posterior_mean_delta_fft.shape)}"
        )
    if reverse_var_patch.ndim != 3:
        raise ValueError(
            "reverse_var_patch must have shape [B,P,C], got "
            f"{tuple(reverse_var_patch.shape)}"
        )
    batch, patch_count, _, channels = posterior_mean_delta_fft.shape
    if reverse_var_patch.shape != (batch, patch_count, channels):
        raise ValueError(
            "reverse_var_patch must match posterior mean patches, got "
            f"{tuple(reverse_var_patch.shape)}"
        )
    if batch % int(group_size) != 0:
        raise ValueError("coherence batch must be divisible by group_size")

    case_count = batch // int(group_size)
    grouped = posterior_mean_delta_fft.reshape(
        case_count,
        int(group_size),
        patch_count,
        posterior_mean_delta_fft.shape[2],
        channels,
    )
    shared = grouped.mean(dim=1, keepdim=True)
    centered = grouped - shared
    grouped_reverse_var = reverse_var_patch.reshape(
        case_count, int(group_size), patch_count, channels
    )
    fft_weights = _rfft_weights(
        int(patch_len),
        device=posterior_mean_delta_fft.device,
        dtype=posterior_mean_delta_fft.real.dtype,
    )
    patch_len_float = float(patch_len)
    coherence_per_band = []
    for start, end in band_slices:
        weights = fft_weights[start:end].view(1, 1, 1, -1, 1)
        shared_energy = (
            shared[:, :, :, start:end, :].abs().square() * weights
        ).sum(dim=3) / (patch_len_float ** 2)
        shared_energy = shared_energy.mean(dim=(1, 2, 3))
        centered_energy = (
            centered[:, :, :, start:end, :].abs().square() * weights
        ).sum(dim=3) / (patch_len_float ** 2)
        centered_energy = centered_energy.mean(dim=(1, 2, 3))
        band_dof = fft_weights[start:end].sum() / patch_len_float
        noise_energy = (grouped_reverse_var * band_dof).mean(dim=(1, 2, 3))
        denominator = (
            shared_energy + centered_energy + noise_energy + float(EPS)
        )
        case_coherence = (shared_energy / denominator).clamp(0.0, 1.0)
        coherence_per_band.append(
            case_coherence.repeat_interleave(int(group_size), dim=0)
        )
    if not coherence_per_band:
        return posterior_mean_delta_fft.real.new_empty(batch, 0)
    return torch.stack(coherence_per_band, dim=1)


def _case_band_energy_budget(
    posterior_mean_delta_fft,
    reverse_var_patch,
    forward_var_patch,
    target_reverse_var_patch,
    *,
    patch_len,
    band_slices,
    group_size,
):
    """Decompose the label-free residual-energy budget by case and band.

    ``shared`` is the energy of the ensemble-mean posterior displacement,
    ``centered`` is the member-specific posterior-mean energy, ``reverse`` is
    the model-predicted fresh-innovation energy, and ``forward`` is the known
    schedule target.  ``target_reverse`` is the analytic reverse-kernel
    variance target.  Values are pooled per forecast case and broadcast back
    to its ensemble members so every member receives the same decision.

    Keeping these terms separate is important: F may alter only ``shared``;
    V may alter only the centred fresh innovation.  Neither module can silently
    borrow the other's gate or correction budget.
    """

    if posterior_mean_delta_fft.ndim != 4:
        raise ValueError(
            "posterior_mean_delta_fft must have shape [B,P,F,C], got "
            f"{tuple(posterior_mean_delta_fft.shape)}"
        )
    if reverse_var_patch.ndim != 3 or forward_var_patch.ndim != 3:
        raise ValueError("reverse/forward variance patches must have shape [B,P,C]")
    if target_reverse_var_patch is not None and target_reverse_var_patch.ndim != 3:
        raise ValueError("target reverse variance patches must have shape [B,P,C]")

    batch, patch_count, _, channels = posterior_mean_delta_fft.shape
    expected_shape = (batch, patch_count, channels)
    if reverse_var_patch.shape != expected_shape or forward_var_patch.shape != expected_shape:
        raise ValueError("variance patches must match posterior-mean patches")
    if target_reverse_var_patch is not None and target_reverse_var_patch.shape != expected_shape:
        raise ValueError("target reverse variance patches must match posterior-mean patches")
    if batch % int(group_size) != 0:
        raise ValueError("energy-budget batch must be divisible by group_size")

    case_count = batch // int(group_size)
    grouped = posterior_mean_delta_fft.reshape(
        case_count,
        int(group_size),
        patch_count,
        posterior_mean_delta_fft.shape[2],
        channels,
    )
    shared = grouped.mean(dim=1, keepdim=True)
    centered = grouped - shared
    grouped_reverse = reverse_var_patch.reshape(
        case_count, int(group_size), patch_count, channels
    )
    grouped_forward = forward_var_patch.reshape(
        case_count, int(group_size), patch_count, channels
    )
    grouped_target = None
    if target_reverse_var_patch is not None:
        grouped_target = target_reverse_var_patch.reshape(
            case_count, int(group_size), patch_count, channels
        )

    fft_weights = _rfft_weights(
        int(patch_len),
        device=posterior_mean_delta_fft.device,
        dtype=posterior_mean_delta_fft.real.dtype,
    )
    patch_len_float = float(patch_len)
    terms = {
        "shared": [],
        "centered": [],
        "reverse": [],
        "forward": [],
        "target_reverse": [],
    }
    for start, end in band_slices:
        weights = fft_weights[start:end].view(1, 1, 1, -1, 1)
        shared_energy = (
            shared[:, :, :, start:end, :].abs().square() * weights
        ).sum(dim=3) / (patch_len_float ** 2)
        centered_energy = (
            centered[:, :, :, start:end, :].abs().square() * weights
        ).sum(dim=3) / (patch_len_float ** 2)
        band_dof = fft_weights[start:end].sum() / patch_len_float

        case_values = {
            "shared": shared_energy.mean(dim=(1, 2, 3)),
            "centered": centered_energy.mean(dim=(1, 2, 3)),
            "reverse": (grouped_reverse * band_dof).mean(dim=(1, 2, 3)),
            "forward": (grouped_forward * band_dof).mean(dim=(1, 2, 3)),
        }
        if grouped_target is None:
            case_values["target_reverse"] = case_values["reverse"]
        else:
            case_values["target_reverse"] = (
                grouped_target * band_dof
            ).mean(dim=(1, 2, 3))
        for name, value in case_values.items():
            terms[name].append(value.repeat_interleave(int(group_size), dim=0))

    if not band_slices:
        return {
            name: posterior_mean_delta_fft.real.new_empty(batch, 0)
            for name in terms
        }
    return {
        name: torch.stack(values, dim=1).clamp_min(EPS)
        for name, values in terms.items()
    }


def _pool_case_energy(observed, expected, *, snr_pool, group_size):
    """Aggregate energy before taking a log ratio, then broadcast to members."""

    snr_pool, group_size = _validate_snr_pool_config(
        snr_pool, group_size, observed.shape[0]
    )
    if snr_pool == "trajectory":
        return observed, expected, 1
    case_count = observed.shape[0] // group_size
    observed_case = observed.reshape(case_count, group_size).mean(dim=1)
    expected_case = expected.reshape(case_count, group_size).mean(dim=1)
    return observed_case, expected_case, group_size


def _broadcast_case_values(values, *, snr_pool, group_size):
    if snr_pool == "trajectory":
        return values
    return values.repeat_interleave(int(group_size), dim=0)


def _band_snr_bias_scores(
    reverse_mean,
    reconstruction,
    reverse_var,
    forward_var,
    patch_len,
    band_slices,
    snr_pool="trajectory",
    group_size=1,
):
    """Estimate ``log(SNR_forward / SNR_reverse)`` without labels.

    The same reconstructed signal is used in both SNRs, so its energy cancels.
    The reverse residual energy is evaluated in expectation: the structured
    posterior-mean offset plus the learned reverse variance.  This avoids
    triggering on a chance high-energy Gaussian draw.  Positive values mean
    that the reverse state has lower SNR than the schedule-consistent forward
    state, matching the bias studied by DCW.

    Returns one score per trajectory and frequency band, ``[B, K]``.
    """

    if reverse_mean.shape != reconstruction.shape or reverse_mean.ndim != 3:
        raise ValueError(
            "reverse_mean and reconstruction must share shape [B,H,C], got "
            f"{tuple(reverse_mean.shape)} and {tuple(reconstruction.shape)}"
        )
    reverse_var = torch.as_tensor(
        reverse_var, device=reverse_mean.device, dtype=reverse_mean.dtype
    )
    forward_var = torch.as_tensor(
        forward_var, device=reverse_mean.device, dtype=reverse_mean.dtype
    )
    try:
        reverse_var = torch.broadcast_to(reverse_var, reverse_mean.shape)
        forward_var = torch.broadcast_to(forward_var, reverse_mean.shape)
    except RuntimeError as exc:
        raise ValueError(
            "reverse_var and forward_var must be broadcastable to "
            f"{tuple(reverse_mean.shape)}"
        ) from exc
    if (
        bool((reverse_var < 0).any())
        or bool((forward_var < 0).any())
        or not bool(torch.isfinite(reverse_var).all())
        or not bool(torch.isfinite(forward_var).all())
    ):
        raise ValueError("reverse_var and forward_var must be finite and non-negative")

    mean_delta_patches, _ = _to_patches(
        reverse_mean - reconstruction, int(patch_len)
    )
    reverse_var_patches, _ = _to_patches(reverse_var, int(patch_len))
    forward_var_patches, _ = _to_patches(forward_var, int(patch_len))
    reverse_var_patch = reverse_var_patches.mean(dim=2)
    forward_var_patch = forward_var_patches.mean(dim=2)
    mean_delta_fft = torch.fft.rfft(mean_delta_patches, dim=2)
    fft_weights = _rfft_weights(
        int(patch_len), device=reverse_mean.device, dtype=reverse_mean.dtype
    )
    patch_len_float = float(patch_len)

    scores = []
    for start, end in band_slices:
        weights = fft_weights[start:end].view(1, 1, -1, 1)
        structured_energy = (
            mean_delta_fft[:, :, start:end, :].abs().square() * weights
        ).sum(dim=2) / (patch_len_float ** 2)
        band_dof = fft_weights[start:end].sum() / patch_len_float
        reverse_energy = structured_energy + reverse_var_patch * band_dof
        forward_energy = forward_var_patch * band_dof
        reverse_energy = reverse_energy.mean(dim=(1, 2)).clamp_min(EPS)
        forward_energy = forward_energy.mean(dim=(1, 2)).clamp_min(EPS)
        reverse_energy, forward_energy, pooled_group_size = _pool_case_energy(
            reverse_energy,
            forward_energy,
            snr_pool=snr_pool,
            group_size=group_size,
        )
        score = torch.log(reverse_energy / forward_energy)
        scores.append(
            _broadcast_case_values(
                score,
                snr_pool=str(snr_pool).strip().lower(),
                group_size=pooled_group_size,
            )
        )
    if not scores:
        return reverse_mean.new_empty(reverse_mean.shape[0], 0)
    return torch.stack(scores, dim=1)


def _state_band_snr_bias_scores(
    state,
    forward_mean,
    forward_var,
    patch_len,
    band_slices,
    confidence_z=1.0,
    confidence_prior=32.0,
    snr_pool="trajectory",
    group_size=1,
):
    """Measure model-implied inference-state noise mismatch per band.

    In the sampler, ``state - forward_mean`` algebraically equals the model's
    predicted noise component ``eps_theta * sqrt(schedule_variance)``.  The
    prediction still depends on the current reverse state, but the score does
    not observe ground-truth SNR, the next step's sampled ``z``, or
    ``sigma_theta``.  It is a label-free frequency-band SNR proxy whose target
    energy comes from the known forward schedule.

    A chi-square log-energy margin and a finite-sample shrink prevent a single
    random trajectory from triggering merely because its periodogram is high.
    """

    if state.shape != forward_mean.shape or state.ndim != 3:
        raise ValueError(
            "state and forward_mean must share shape [B,H,C], got "
            f"{tuple(state.shape)} and {tuple(forward_mean.shape)}"
        )
    confidence_z = _check_finite("snr_confidence_z", confidence_z)
    confidence_prior = _check_finite(
        "snr_confidence_prior", confidence_prior
    )
    if confidence_z < 0.0 or confidence_prior < 0.0:
        raise ValueError("SNR confidence parameters must be non-negative")
    forward_var = torch.as_tensor(
        forward_var, device=state.device, dtype=state.dtype
    )
    try:
        forward_var = torch.broadcast_to(forward_var, state.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"forward_var must be broadcastable to {tuple(state.shape)}"
        ) from exc
    if bool((forward_var < 0).any()) or not bool(torch.isfinite(forward_var).all()):
        raise ValueError("forward_var must be finite and non-negative")

    residual_patches, _ = _to_patches(state - forward_mean, int(patch_len))
    forward_var_patches, _ = _to_patches(forward_var, int(patch_len))
    forward_var_patch = forward_var_patches.mean(dim=2)
    residual_fft = torch.fft.rfft(residual_patches, dim=2)
    fft_weights = _rfft_weights(
        int(patch_len), device=state.device, dtype=state.dtype
    )
    patch_len_float = float(patch_len)
    patch_count = residual_patches.shape[1]
    channel_count = residual_patches.shape[3]

    scores = []
    for start, end in band_slices:
        weights = fft_weights[start:end].view(1, 1, -1, 1)
        observed = (
            residual_fft[:, :, start:end, :].abs().square() * weights
        ).sum(dim=2) / (patch_len_float ** 2)
        band_dof = fft_weights[start:end].sum() / patch_len_float
        expected = forward_var_patch * band_dof
        observed = observed.mean(dim=(1, 2)).clamp_min(EPS)
        expected = expected.mean(dim=(1, 2)).clamp_min(EPS)
        observed, expected, pooled_group_size = _pool_case_energy(
            observed,
            expected,
            snr_pool=snr_pool,
            group_size=group_size,
        )
        raw_log_ratio = torch.log(observed / expected)

        effective_count = max(
            float(fft_weights[start:end].sum().item())
            * float(patch_count)
            * float(channel_count)
            * float(pooled_group_size),
            1.0,
        )
        statistical_margin = float(confidence_z) * math.sqrt(
            2.0 / effective_count
        )
        confidence = effective_count / (
            effective_count + float(confidence_prior)
        )
        # A two-sided detector needs a confidence deadband centred on zero.
        # Subtracting the margin only from the positive side would turn a
        # schedule-matched state (raw_log_ratio == 0) into a spurious negative
        # bias and make ``abs(score)`` fire the high-SNR branch.
        bias_excess = torch.relu(
            raw_log_ratio.abs() - float(statistical_margin)
        )
        scores.append(
            _broadcast_case_values(
                confidence * raw_log_ratio.sign() * bias_excess,
                snr_pool=str(snr_pool).strip().lower(),
                group_size=pooled_group_size,
            )
        )
    if not scores:
        return state.new_empty(state.shape[0], 0)
    return torch.stack(scores, dim=1)


def _snr_trigger_time_window(t, n_steps, band_index, n_bands):
    """Return whether a band is in its coarse-to-fine trigger window.

    Low frequencies are eligible early in reverse denoising and high
    frequencies late.  Windows overlap slightly so a large measured bias is
    not missed at an arbitrary hard boundary.
    """

    if int(n_steps) <= 1:
        progress = 1.0
    else:
        progress = 1.0 - float(t) / float(int(n_steps) - 1)
    progress = min(1.0, max(0.0, progress))
    if int(n_bands) <= 1:
        position = 0.5
    else:
        position = float(band_index) / float(int(n_bands) - 1)
    start = 0.05 + 0.55 * position
    end = 0.40 + 0.55 * position
    return start <= progress <= end, progress


def _spectral_differential_correct(
    sample,
    reconstruction,
    reverse_var,
    x_context,
    t,
    n_steps,
    patch_len,
    n_bands,
    base_strength,
    time_min=0.0,
    time_max=1.0,
    time_power=1.0,
    var_beta=0.5,
    var_min=0.2,
    band_layout="log",
    time_adaptive=True,
    time_normalize=True,
    variance_adaptive=True,
    variance_normalize=True,
    high_frequency_ratio=1.0,
    preserve_dc=False,
    return_diagnostics=False,
    reverse_mean=None,
    forward_var=None,
    snr_reference=None,
    snr_bias_scores=None,
    snr_trigger_mode="always",
    snr_bias_threshold=0.0,
    snr_trigger_sidedness="two_sided",
    target_reverse_var=None,
    var_ratio_cap=0.0,
    snr_bias_scale=5.0,
    trigger_state=None,
    snr_pool="trajectory",
    group_size=1,
    snr_route_mode="legacy",
    snr_route_max_gain=1.0,
    snr_route_min_coherence=0.0,
    snr_route_coherence_power=0.0,
):
    """Time-series differential frequency correction inspired by DCW.

    The paper corrects the newly predicted reverse state ``x_next`` along the
    differential direction ``x_next - denoised``.  Here ``reconstruction`` is
    NsDiff's clean estimate ``y_0_reparam``.  A 1-D rFFT replaces the image DWT,
    and logarithmic bands retain useful resolution around trend and seasonal
    frequencies.  Unlike the legacy energy-matching path, this method does not
    restore the old AC energy: changing SNR is the intended operation.
    """

    if sample.ndim != 3 or reconstruction.shape != sample.shape:
        raise ValueError(
            "sample and reconstruction must share shape [B,H,C], got "
            f"{tuple(sample.shape)} and {tuple(reconstruction.shape)}"
        )
    base_strength = _check_finite("base_strength", base_strength)
    high_frequency_ratio = _check_finite(
        "high_frequency_ratio", high_frequency_ratio
    )
    if base_strength < 0.0:
        raise ValueError("base_strength must be non-negative")
    if high_frequency_ratio < 0.0:
        raise ValueError("high_frequency_ratio must be non-negative")
    if isinstance(patch_len, bool) or int(patch_len) != patch_len or int(patch_len) < 2:
        raise ValueError(f"patch_len must be an integer of at least 2, got {patch_len}")
    if not 0.0 <= float(var_min) <= 1.0 or float(var_beta) < 0.0:
        raise ValueError("variance gate parameters require var_beta >= 0 and 0 <= var_min <= 1")
    var_ratio_cap = _check_finite("var_ratio_cap", var_ratio_cap)
    if var_ratio_cap < 0.0 or 0.0 < var_ratio_cap < 1.0:
        raise ValueError("var_ratio_cap must be 0 (disabled) or at least 1")
    snr_bias_scale = _check_finite("snr_bias_scale", snr_bias_scale)
    if snr_bias_scale <= 0.0:
        raise ValueError("snr_bias_scale must be positive")
    (
        snr_trigger_mode,
        snr_bias_threshold,
        snr_trigger_sidedness,
    ) = _validate_snr_trigger_config(
        snr_trigger_mode,
        snr_bias_threshold,
        variance_adaptive,
        snr_trigger_sidedness,
    )
    snr_pool, group_size = _validate_snr_pool_config(
        snr_pool, group_size, sample.shape[0]
    )
    (
        snr_route_mode,
        snr_route_max_gain,
        snr_route_min_coherence,
        snr_route_coherence_power,
    ) = _validate_snr_route_config(
        snr_route_mode,
        snr_route_max_gain,
        snr_route_min_coherence,
        snr_route_coherence_power,
        trigger_mode=snr_trigger_mode,
        snr_pool=snr_pool,
        group_size=group_size,
    )
    uses_closed_loop = snr_route_mode in {
        "case_closed_loop",
        "case_budgeted",
        "case_kernel",
    }
    uses_budgeted_route = snr_route_mode == "case_budgeted"
    uses_kernel_route = snr_route_mode == "case_kernel"
    uses_energy_route = uses_budgeted_route or uses_kernel_route

    energy_route_variance_enabled = (
        uses_energy_route
        and bool(variance_adaptive)
        and float(var_ratio_cap) > 0.0
    )
    if base_strength == 0.0 and not energy_route_variance_enabled:
        if not return_diagnostics:
            return sample
        return sample, {
            "applied": torch.tensor(False, device=sample.device),
            "time_weights": sample.new_empty(0),
            "variance_gate_mean_per_band": sample.new_empty(0),
            "correction_rms": sample.new_zeros(()),
            "differential_rms": sample.new_zeros(()),
            "band_edges": torch.empty(0, device=sample.device, dtype=torch.long),
            "band_layout": str(band_layout),
            "snr_route_min_coherence": float(snr_route_min_coherence),
            "snr_route_coherence_power": float(snr_route_coherence_power),
            "snr_route_coherence": sample.new_empty(sample.shape[0], 0),
        }

    reverse_var = torch.as_tensor(
        reverse_var, device=sample.device, dtype=sample.dtype
    )
    try:
        reverse_var = torch.broadcast_to(reverse_var, sample.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"reverse_var with shape {tuple(reverse_var.shape)} is not broadcastable "
            f"to sample shape {tuple(sample.shape)}"
        ) from exc
    if bool((reverse_var < 0).any()) or not bool(torch.isfinite(reverse_var).all()):
        raise ValueError("reverse_var must be finite and non-negative")

    target_reverse_var_tensor = None
    if target_reverse_var is not None:
        target_reverse_var_tensor = torch.as_tensor(
            target_reverse_var, device=sample.device, dtype=sample.dtype
        )
        try:
            target_reverse_var_tensor = torch.broadcast_to(
                target_reverse_var_tensor, sample.shape
            )
        except RuntimeError as exc:
            raise ValueError(
                "target_reverse_var must be broadcastable to sample shape "
                f"{tuple(sample.shape)}"
            ) from exc
        if (
            bool((target_reverse_var_tensor < 0).any())
            or not bool(torch.isfinite(target_reverse_var_tensor).all())
        ):
            raise ValueError(
                "target_reverse_var must be finite and non-negative"
            )

    if snr_trigger_mode == "snr_once":
        if reverse_mean is None or forward_var is None:
            raise ValueError(
                "snr_once requires reverse_mean and schedule-consistent forward_var"
            )
        reverse_mean = torch.as_tensor(
            reverse_mean, device=sample.device, dtype=sample.dtype
        )
        if reverse_mean.shape != sample.shape:
            raise ValueError(
                "reverse_mean must match sample shape for snr_once; got "
                f"{tuple(reverse_mean.shape)} and {tuple(sample.shape)}"
            )
        if snr_reference is None:
            snr_reference = reconstruction
        else:
            snr_reference = torch.as_tensor(
                snr_reference, device=sample.device, dtype=sample.dtype
            )
            if snr_reference.shape != sample.shape:
                raise ValueError(
                    "snr_reference must match sample shape for snr_once; got "
                    f"{tuple(snr_reference.shape)} and {tuple(sample.shape)}"
                )
        if (
            snr_route_mode
            in {"case_closed_loop", "case_budgeted", "case_kernel"}
            and snr_bias_scores is None
        ):
            raise ValueError(
                f"{snr_route_mode} requires provided state snr_bias_scores"
            )

    sample_patches, horizon = _to_patches(sample, int(patch_len))
    reconstruction_patches, _ = _to_patches(reconstruction, int(patch_len))
    differential_patches = sample_patches - reconstruction_patches
    sample_fft = torch.fft.rfft(sample_patches, dim=2)
    differential_fft = torch.fft.rfft(differential_patches, dim=2)
    case_mean_differential_fft = None
    case_centered_differential_fft = None
    posterior_mean_delta_fft = None
    if snr_route_mode in {"case_mean", "case_centered"}:
        grouped_differential_fft = differential_fft.reshape(
            -1,
            group_size,
            differential_fft.shape[1],
            differential_fft.shape[2],
            differential_fft.shape[3],
        )
        grouped_case_mean_fft = grouped_differential_fft.mean(
            dim=1, keepdim=True
        )
        case_mean_differential_fft = grouped_case_mean_fft.expand_as(
            grouped_differential_fft
        ).reshape_as(differential_fft)
        case_centered_differential_fft = (
            grouped_differential_fft - grouped_case_mean_fft
        ).reshape_as(differential_fft)
    elif snr_route_mode in {
        "case_closed_loop",
        "case_budgeted",
        "case_kernel",
    }:
        # The shared correction direction is inferred from the posterior mean,
        # not from ``sample``.  It therefore contains no contribution from the
        # freshly drawn reverse-step Gaussian ``z``.  A separate zero-mean
        # sample component is retained solely for the optional V branch.
        reverse_mean_patches_for_route, _ = _to_patches(
            reverse_mean, int(patch_len)
        )
        snr_reference_patches_for_route, _ = _to_patches(
            snr_reference, int(patch_len)
        )
        posterior_mean_delta_fft = torch.fft.rfft(
            reverse_mean_patches_for_route - snr_reference_patches_for_route,
            dim=2,
        )
        grouped_posterior_mean_delta_fft = posterior_mean_delta_fft.reshape(
            -1,
            group_size,
            posterior_mean_delta_fft.shape[1],
            posterior_mean_delta_fft.shape[2],
            posterior_mean_delta_fft.shape[3],
        )
        grouped_case_mean_fft = grouped_posterior_mean_delta_fft.mean(
            dim=1, keepdim=True
        )
        case_mean_differential_fft = grouped_case_mean_fft.expand_as(
            grouped_posterior_mean_delta_fft
        ).reshape_as(posterior_mean_delta_fft)

        if snr_route_mode == "case_closed_loop":
            grouped_sample_fft = sample_fft.reshape(
                -1,
                group_size,
                sample_fft.shape[1],
                sample_fft.shape[2],
                sample_fft.shape[3],
            )
            grouped_sample_mean_fft = grouped_sample_fft.mean(dim=1, keepdim=True)
            case_centered_differential_fft = (
                grouped_sample_fft - grouped_sample_mean_fft
            ).reshape_as(sample_fft)
    mean_differential_fft = None
    innovation_fft = None
    if reverse_mean is not None:
        reverse_mean_patches, _ = _to_patches(reverse_mean, int(patch_len))
        mean_differential_fft = torch.fft.rfft(
            reverse_mean_patches - reconstruction_patches, dim=2
        )
        innovation_fft = torch.fft.rfft(
            sample_patches - reverse_mean_patches, dim=2
        )
        if snr_route_mode in {"case_budgeted", "case_kernel"}:
            grouped_innovation_fft = innovation_fft.reshape(
                -1,
                group_size,
                innovation_fft.shape[1],
                innovation_fft.shape[2],
                innovation_fft.shape[3],
            )
            grouped_innovation_mean_fft = grouped_innovation_fft.mean(
                dim=1, keepdim=True
            )
            case_centered_differential_fft = (
                grouped_innovation_fft - grouped_innovation_mean_fft
            ).reshape_as(innovation_fft)
    corrected_fft = sample_fft.clone()
    band_slices = _make_temporal_band_slices(
        sample_patches.shape[2],
        n_bands,
        layout=band_layout,
        preserve_dc=preserve_dc,
    )
    if not band_slices:
        if not return_diagnostics:
            return sample
        return sample, {
            "applied": torch.tensor(False, device=sample.device),
            "time_weights": sample.new_empty(0),
            "variance_gate_mean_per_band": sample.new_empty(0),
            "correction_rms": sample.new_zeros(()),
            "differential_rms": differential_patches.square().mean().sqrt(),
            "band_edges": torch.empty(0, device=sample.device, dtype=torch.long),
            "band_layout": str(band_layout),
            "snr_route_min_coherence": float(snr_route_min_coherence),
            "snr_route_coherence_power": float(snr_route_coherence_power),
            "snr_route_coherence": sample.new_empty(sample.shape[0], 0),
        }

    time_weights = _coarse_to_fine_time_weights(
        t,
        n_steps,
        len(band_slices),
        min_strength=time_min,
        max_strength=time_max,
        power=time_power,
        adaptive=time_adaptive,
        normalize=time_normalize,
        device=sample.device,
        dtype=sample.dtype,
    )
    reverse_var_patches, _ = _to_patches(reverse_var, int(patch_len))
    reverse_var_patch = reverse_var_patches.mean(dim=2).clamp_min(EPS)
    snr_route_coherence = None
    if snr_route_mode in {
        "case_closed_loop",
        "case_budgeted",
        "case_kernel",
    }:
        snr_route_coherence = _case_band_route_coherence(
            posterior_mean_delta_fft,
            reverse_var_patch,
            patch_len=int(patch_len),
            band_slices=band_slices,
            group_size=group_size,
        )
    target_reverse_var_patch = None
    if target_reverse_var_tensor is not None:
        target_reverse_var_patches, _ = _to_patches(
            target_reverse_var_tensor, int(patch_len)
        )
        target_reverse_var_patch = target_reverse_var_patches.mean(
            dim=2
        ).clamp_min(EPS)
    snr_energy_budget = None
    snr_bias_scores_after = None
    snr_variance_log_ratio = None
    snr_variance_log_ratio_after = None
    if uses_energy_route:
        if (
            bool(variance_adaptive)
            and float(var_ratio_cap) > 0.0
            and target_reverse_var_patch is None
        ):
            raise ValueError(
                f"{snr_route_mode} variance adaptation requires "
                "target_reverse_var"
            )
        forward_var_tensor = torch.as_tensor(
            forward_var, device=sample.device, dtype=sample.dtype
        )
        try:
            forward_var_tensor = torch.broadcast_to(forward_var_tensor, sample.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"forward_var must be broadcastable to sample for {snr_route_mode}"
            ) from exc
        forward_var_patches, _ = _to_patches(
            forward_var_tensor, int(patch_len)
        )
        forward_var_patch = forward_var_patches.mean(dim=2).clamp_min(EPS)
        snr_energy_budget = _case_band_energy_budget(
            posterior_mean_delta_fft,
            reverse_var_patch,
            forward_var_patch,
            target_reverse_var_patch,
            patch_len=int(patch_len),
            band_slices=band_slices,
            group_size=group_size,
        )
        snr_variance_log_ratio = torch.log(
            snr_energy_budget["reverse"]
            / snr_energy_budget["target_reverse"]
        )
        snr_variance_log_ratio_after = snr_variance_log_ratio.clone()
    if snr_trigger_mode == "snr_once":
        variance_gate = sample.new_ones(
            sample_patches.shape[0],
            sample_patches.shape[1],
            len(band_slices),
            sample_patches.shape[3],
        )
    elif bool(variance_adaptive):
        variance_gate = _band_variance_gate_from_history(
            x_context,
            reverse_var_patch,
            sample_patches.shape[2],
            band_slices,
            _rfft_weights(
                sample_patches.shape[2],
                device=sample.device,
                dtype=sample_fft.real.dtype,
            ),
            beta=var_beta,
            min_gate=var_min,
            preserve_dc=preserve_dc,
        )
        if bool(variance_normalize):
            variance_gate = variance_gate / variance_gate.mean(
                dim=2, keepdim=True
            ).clamp_min(EPS)
            variance_gate = variance_gate.clamp(
                float(var_min), 1.0 / max(float(var_min), 0.2)
            )
    else:
        variance_gate = sample.new_ones(
            sample_patches.shape[0],
            sample_patches.shape[1],
            len(band_slices),
            sample_patches.shape[3],
        )

    provided_snr_bias_scores = snr_bias_scores
    snr_bias_scores = sample.new_empty(sample.shape[0], 0)
    # Keep the legacy/case_mean/case_centered execution paths allocation-for-
    # allocation identical; the second view exists only for closed-loop mode.
    snr_bias_scores_post = None
    snr_closed_loop_agreement = None
    triggered_this_step = torch.zeros(
        sample.shape[0], len(band_slices), device=sample.device, dtype=torch.bool
    )
    triggered_total = triggered_this_step.clone()
    triggered_step_total = torch.full(
        triggered_this_step.shape,
        -1,
        device=sample.device,
        dtype=torch.long,
    )
    triggered_score_total = sample.new_zeros(triggered_this_step.shape)
    triggered_post_score_total = (
        sample.new_zeros(triggered_this_step.shape)
        if uses_closed_loop
        else None
    )
    triggered_coherence_total = (
        sample.new_zeros(triggered_this_step.shape)
        if uses_closed_loop
        else None
    )
    triggered_after_score_total = (
        sample.new_zeros(triggered_this_step.shape)
        if uses_energy_route
        else None
    )
    triggered_variance_score_total = (
        sample.new_zeros(triggered_this_step.shape)
        if uses_energy_route
        else None
    )
    triggered_variance_after_score_total = (
        sample.new_zeros(triggered_this_step.shape)
        if uses_energy_route
        else None
    )
    triggered_direction_total = sample.new_zeros(triggered_this_step.shape)
    triggered_gate_total = sample.new_zeros(triggered_this_step.shape)
    denoise_progress = 1.0 - float(t) / float(max(int(n_steps) - 1, 1))
    if snr_trigger_mode == "snr_once":
        if provided_snr_bias_scores is None:
            snr_bias_scores = _band_snr_bias_scores(
                reverse_mean,
                snr_reference,
                reverse_var,
                forward_var,
                int(patch_len),
                band_slices,
                snr_pool=snr_pool,
                group_size=group_size,
            )
        else:
            snr_bias_scores = torch.as_tensor(
                provided_snr_bias_scores,
                device=sample.device,
                dtype=sample.dtype,
            )
            expected_shape = (sample.shape[0], len(band_slices))
            if snr_bias_scores.shape != expected_shape:
                raise ValueError(
                    "snr_bias_scores must have shape [B,bands], got "
                    f"{tuple(snr_bias_scores.shape)} and expected {expected_shape}"
                )
            if not bool(torch.isfinite(snr_bias_scores).all()):
                raise ValueError("snr_bias_scores must be finite")
            if snr_pool == "case":
                grouped_scores = snr_bias_scores.reshape(
                    -1, group_size, len(band_slices)
                )
                if not torch.equal(
                    grouped_scores,
                    grouped_scores[:, :1, :].expand_as(grouped_scores),
                ):
                    raise ValueError(
                        "case-pooled provided snr_bias_scores must be identical "
                        "within each ensemble group"
                    )
        if uses_closed_loop:
            snr_bias_scores_post = _band_snr_bias_scores(
                reverse_mean,
                snr_reference,
                reverse_var,
                forward_var,
                int(patch_len),
                band_slices,
                snr_pool=snr_pool,
                group_size=group_size,
            )
            same_sign = torch.sign(snr_bias_scores) == torch.sign(
                snr_bias_scores_post
            )
            above_threshold = torch.minimum(
                snr_bias_scores.abs(), snr_bias_scores_post.abs()
            ) > float(snr_bias_threshold)
            snr_closed_loop_agreement = same_sign & above_threshold
            if uses_energy_route:
                snr_bias_scores_after = snr_bias_scores_post.clone()
        if trigger_state is not None and "used" in trigger_state:
            used = trigger_state["used"]
            if (
                used.shape != triggered_this_step.shape
                or used.device != sample.device
                or used.dtype != torch.bool
            ):
                raise ValueError(
                    "trigger_state['used'] must be a boolean [B,bands] tensor "
                    "matching the current sample"
                )
            triggered_total = used.clone()
            for key, target, dtype in (
                ("step", triggered_step_total, torch.long),
                ("score", triggered_score_total, sample.dtype),
                ("direction", triggered_direction_total, sample.dtype),
                ("gate", triggered_gate_total, sample.dtype),
            ):
                if key not in trigger_state:
                    continue
                value = trigger_state[key]
                if value.shape != triggered_this_step.shape or value.device != sample.device:
                    raise ValueError(
                        f"trigger_state[{key!r}] must match [B,bands] on the current device"
                    )
                if value.dtype != dtype:
                    raise ValueError(
                        f"trigger_state[{key!r}] has dtype {value.dtype}, expected {dtype}"
                    )
                target.copy_(value)
            if uses_closed_loop and "post_score" in trigger_state:
                value = trigger_state["post_score"]
                if value.shape != triggered_this_step.shape or value.device != sample.device:
                    raise ValueError(
                        "trigger_state['post_score'] must match [B,bands] on "
                        "the current device"
                    )
                if value.dtype != sample.dtype:
                    raise ValueError(
                        "trigger_state['post_score'] has dtype "
                        f"{value.dtype}, expected {sample.dtype}"
                    )
                triggered_post_score_total.copy_(value)
            if uses_closed_loop and "coherence" in trigger_state:
                value = trigger_state["coherence"]
                if value.shape != triggered_this_step.shape or value.device != sample.device:
                    raise ValueError(
                        "trigger_state['coherence'] must match [B,bands] on "
                        "the current device"
                    )
                if value.dtype != sample.dtype:
                    raise ValueError(
                        "trigger_state['coherence'] has dtype "
                        f"{value.dtype}, expected {sample.dtype}"
                    )
                triggered_coherence_total.copy_(value)
            if uses_energy_route:
                for key, target in (
                    ("after_score", triggered_after_score_total),
                    ("variance_score", triggered_variance_score_total),
                    (
                        "variance_after_score",
                        triggered_variance_after_score_total,
                    ),
                ):
                    if key not in trigger_state:
                        continue
                    value = trigger_state[key]
                    if (
                        value.shape != triggered_this_step.shape
                        or value.device != sample.device
                        or value.dtype != sample.dtype
                    ):
                        raise ValueError(
                            f"trigger_state[{key!r}] must match [B,bands] "
                            "on the current device and dtype"
                        )
                    target.copy_(value)
            if snr_pool == "case":
                loaded_state = {
                    "used": triggered_total,
                    "step": triggered_step_total,
                    "score": triggered_score_total,
                    "direction": triggered_direction_total,
                    "gate": triggered_gate_total,
                }
                if uses_closed_loop:
                    loaded_state["post_score"] = triggered_post_score_total
                    loaded_state["coherence"] = triggered_coherence_total
                if uses_energy_route:
                    loaded_state["after_score"] = triggered_after_score_total
                    loaded_state["variance_score"] = (
                        triggered_variance_score_total
                    )
                    loaded_state["variance_after_score"] = (
                        triggered_variance_after_score_total
                    )
                for key, value in loaded_state.items():
                    if key != "used" and key not in trigger_state:
                        continue
                    grouped = value.reshape(
                        -1, group_size, len(band_slices)
                    )
                    if not torch.equal(
                        grouped,
                        grouped[:, :1, :].expand_as(grouped),
                    ):
                        raise ValueError(
                            "case-pooled trigger_state must be identical within "
                            f"each ensemble group for key {key!r}"
                        )

    if len(band_slices) == 1:
        band_profile = sample.new_ones(1)
    else:
        band_profile = torch.linspace(
            1.0,
            float(high_frequency_ratio),
            len(band_slices),
            device=sample.device,
            dtype=sample.dtype,
        )

    mean_route_weight_means = []
    innovation_weight_means = []
    for band_index, (start, end) in enumerate(band_slices):
        trigger_gate = sample.new_ones(sample.shape[0], 1, 1)
        if snr_trigger_mode == "snr_once":
            in_window, denoise_progress = _snr_trigger_time_window(
                t, n_steps, band_index, len(band_slices)
            )
            if not bool(time_adaptive):
                in_window = True
            signed_bias = snr_bias_scores[:, band_index]
            if snr_trigger_sidedness == "two_sided":
                bias_magnitude = signed_bias.abs()
                # A positive log residual-energy ratio means reverse SNR is
                # too low, so contract toward the reference.  A negative ratio
                # means reverse SNR is too high, so expand along the
                # differential direction.
                correction_direction = -torch.sign(signed_bias)
            else:
                bias_magnitude = signed_bias
                # The one-sided branch only accepts positive scores, which
                # mean excess residual energy / low reverse SNR.  Because the
                # differential is ``sample - reference``, a negative weight
                # is required to contract the sample toward the reference.
                correction_direction = -torch.ones_like(signed_bias)
            excess = (
                bias_magnitude - float(snr_bias_threshold)
            ).clamp_min(0.0)
            active = (excess > 0.0) & (~triggered_total[:, band_index])
            if uses_closed_loop:
                active &= snr_closed_loop_agreement[:, band_index]
                if float(snr_route_min_coherence) > 0.0:
                    active &= (
                        snr_route_coherence[:, band_index]
                        >= float(snr_route_min_coherence)
                    )
            if not in_window:
                active = torch.zeros_like(active)
            trigger_gate = (
                active.to(sample.dtype) * correction_direction
            ).view(-1, 1, 1)
            event_gate = torch.ones_like(excess)
            if bool(variance_adaptive) and not uses_energy_route:
                if float(var_beta) != 0.0:
                    normalized_bias = (
                        excess / float(snr_bias_scale)
                    ).clamp(0.0, 1.0)
                    event_gate = float(var_min) + (1.0 - float(var_min)) * (
                        normalized_bias.pow(float(var_beta))
                    )
                variance_gate[:, :, band_index, :] = event_gate.view(-1, 1, 1)
        weight = (
            float(base_strength)
            * band_profile[band_index]
            * time_weights[band_index]
            * variance_gate[:, :, band_index, :]
            * trigger_gate
        )
        if snr_trigger_mode == "snr_once":
            # Keep ``1 + weight`` positive for the contraction branch.
            weight = weight.clamp_min(-0.95)
        use_variance_cap = (
            snr_trigger_mode == "snr_once"
            and bool(variance_adaptive)
            and float(var_ratio_cap) > 0.0
            and not uses_closed_loop
            and target_reverse_var_patch is not None
            and (
                snr_route_mode != "legacy"
                or (
                    mean_differential_fft is not None
                    and innovation_fft is not None
                )
            )
        )
        mean_route_weight = weight
        innovation_weight = weight
        if snr_route_mode == "case_mean":
            expanding = weight > 0.0
            mean_route_weight = torch.where(
                expanding,
                weight.clamp_max(float(snr_route_max_gain)),
                weight,
            )
            innovation_weight = torch.where(
                expanding, torch.zeros_like(weight), weight
            )
        elif snr_route_mode == "case_centered":
            expanding = weight > 0.0
            mean_route_weight = torch.where(
                expanding, torch.zeros_like(weight), weight
            )
            innovation_weight = torch.where(
                expanding,
                weight.clamp_max(float(snr_route_max_gain)),
                weight,
            )
        elif snr_route_mode == "case_closed_loop":
            # F/T correct only the case-shared posterior-mean direction.  The
            # optional V branch geometrically interpolates predicted residual
            # energy toward the schedule: scaling amplitude by
            # exp(-rho*q_post/2) scales energy by exp(-rho*q_post).  Bounding
            # the amplitude ratio in both directions keeps the operation
            # finite even for extreme but valid log-energy scores.
            expanding = weight > 0.0
            mean_route_weight = torch.where(
                expanding,
                weight.clamp_max(float(snr_route_max_gain)),
                weight,
            )
            if float(snr_route_coherence_power) > 0.0:
                coherence_scale = snr_route_coherence[
                    :, band_index
                ].pow(float(snr_route_coherence_power)).view(-1, 1, 1)
                mean_route_weight = mean_route_weight * coherence_scale
            innovation_weight = torch.zeros_like(weight)
            if bool(variance_adaptive) and float(var_ratio_cap) > 0.0:
                rho = event_gate.view(-1, 1, 1)
                q_post = snr_bias_scores_post[:, band_index].view(-1, 1, 1)
                log_amplitude_cap = 0.5 * math.log(float(var_ratio_cap))
                log_amplitude = (-0.5 * rho * q_post).clamp(
                    min=-log_amplitude_cap,
                    max=log_amplitude_cap,
                )
                closed_loop_weight = torch.exp(log_amplitude) - 1.0
                innovation_weight = torch.where(
                    active.view(-1, 1, 1),
                    closed_loop_weight,
                    torch.zeros_like(closed_loop_weight),
                )
        elif snr_route_mode == "case_kernel":
            # Keep the empirically strong F/T shared-mean route, while giving
            # V an independent analytic reverse-kernel target.  V touches only
            # centred fresh innovation and is admitted only when it improves
            # its own reverse-kernel variance mismatch.  F and V therefore do
            # not veto or rescale one another.  This avoids the old all-band
            # spread multiplier while preserving true module independence.
            expanding = weight > 0.0
            mean_route_weight = torch.where(
                expanding,
                weight.clamp_max(float(snr_route_max_gain)),
                weight,
            )
            if float(snr_route_coherence_power) > 0.0:
                coherence_scale = snr_route_coherence[
                    :, band_index
                ].pow(float(snr_route_coherence_power)).view(-1, 1, 1)
                mean_route_weight = mean_route_weight * coherence_scale

            shared_energy = snr_energy_budget["shared"][:, band_index]
            centered_energy = snr_energy_budget["centered"][:, band_index]
            reverse_energy = snr_energy_budget["reverse"][:, band_index]
            forward_energy = snr_energy_budget["forward"][:, band_index]
            variance_log_ratio = snr_variance_log_ratio[:, band_index]
            variance_rho = torch.zeros_like(variance_log_ratio)
            log_variance_amplitude = torch.zeros_like(variance_log_ratio)
            if bool(variance_adaptive) and float(var_ratio_cap) > 0.0:
                if float(var_beta) == 0.0:
                    variance_rho = torch.ones_like(variance_log_ratio)
                else:
                    normalized_variance_bias = (
                        variance_log_ratio.abs() / float(snr_bias_scale)
                    ).clamp(0.0, 1.0)
                    variance_rho = float(var_min) + (
                        1.0 - float(var_min)
                    ) * normalized_variance_bias.pow(float(var_beta))
                if bool(time_adaptive):
                    variance_rho = variance_rho * time_weights[
                        band_index
                    ].clamp(0.0, 1.0)
                log_variance_cap = 0.5 * math.log(float(var_ratio_cap))
                log_variance_amplitude = (
                    -0.5 * variance_rho * variance_log_ratio
                ).clamp(
                    min=-log_variance_cap,
                    max=log_variance_cap,
                )
            variance_amplitude_candidate = torch.exp(log_variance_amplitude)
            variance_score_candidate = (
                variance_log_ratio + 2.0 * log_variance_amplitude
            )

            mean_amplitude = 1.0 + mean_route_weight.mean(dim=(1, 2))
            f_energy = (
                mean_amplitude.square() * shared_energy
                + centered_energy
                + reverse_energy
            ).clamp_min(EPS)
            fv_energy = (
                mean_amplitude.square() * shared_energy
                + centered_energy
                + variance_amplitude_candidate.square() * reverse_energy
            ).clamp_min(EPS)
            f_score = torch.log(f_energy / forward_energy)
            fv_score = torch.log(fv_energy / forward_energy)
            comparison_margin = (
                32.0
                * torch.finfo(sample.dtype).eps
                * (1.0 + f_score.abs())
            )
            variance_improves = (
                variance_score_candidate.abs() + comparison_margin
                < variance_log_ratio.abs()
            )
            variance_accepted = active & variance_improves
            variance_amplitude = torch.where(
                variance_accepted,
                variance_amplitude_candidate,
                torch.ones_like(variance_amplitude_candidate),
            )
            innovation_weight = torch.where(
                variance_accepted.view(-1, 1, 1),
                variance_amplitude.view(-1, 1, 1) - 1.0,
                torch.zeros_like(weight),
            )
            candidate_score = torch.where(variance_accepted, fv_score, f_score)
            snr_bias_scores_after[:, band_index] = torch.where(
                active,
                candidate_score,
                snr_bias_scores_post[:, band_index],
            )
            snr_variance_log_ratio_after[:, band_index] = torch.where(
                variance_accepted,
                variance_score_candidate,
                variance_log_ratio,
            )
            variance_gate[:, :, band_index, :] = variance_rho.view(-1, 1, 1)
        elif snr_route_mode == "case_budgeted":
            # F and V receive disjoint, label-free budgets.  F changes only the
            # case-shared posterior-mean displacement; V changes only the
            # case-centred fresh innovation.  The analytic controller predicts
            # the post-correction residual energy before consuming the event.
            shared_energy = snr_energy_budget["shared"][:, band_index]
            centered_energy = snr_energy_budget["centered"][:, band_index]
            reverse_energy = snr_energy_budget["reverse"][:, band_index]
            forward_energy = snr_energy_budget["forward"][:, band_index]

            variance_log_ratio = snr_variance_log_ratio[:, band_index]
            variance_rho = torch.zeros_like(variance_log_ratio)
            log_variance_amplitude = torch.zeros_like(variance_log_ratio)
            if bool(variance_adaptive) and float(var_ratio_cap) > 0.0:
                if float(var_beta) == 0.0:
                    variance_rho = torch.ones_like(variance_log_ratio)
                else:
                    normalized_variance_bias = (
                        variance_log_ratio.abs() / float(snr_bias_scale)
                    ).clamp(0.0, 1.0)
                    variance_rho = float(var_min) + (
                        1.0 - float(var_min)
                    ) * normalized_variance_bias.pow(float(var_beta))
                if bool(time_adaptive):
                    variance_rho = variance_rho * time_weights[
                        band_index
                    ].clamp(0.0, 1.0)
                log_variance_cap = 0.5 * math.log(float(var_ratio_cap))
                log_variance_amplitude = (
                    -0.5 * variance_rho * variance_log_ratio
                ).clamp(
                    min=-log_variance_cap,
                    max=log_variance_cap,
                )
            variance_amplitude = torch.exp(log_variance_amplitude)
            variance_log_ratio_candidate = (
                variance_log_ratio + 2.0 * log_variance_amplitude
            )

            # After V has reserved the reverse-kernel variance, F fills only
            # the remaining schedule-consistent band budget.  Interpolation in
            # log-amplitude space is monotone and cannot cross the analytic
            # target; max_gain remains a hard safety bound.
            remaining_for_shared = (
                forward_energy
                - centered_energy
                - variance_amplitude.square() * reverse_energy
            ).clamp_min(EPS)
            raw_log_mean_amplitude = 0.5 * torch.log(
                remaining_for_shared / shared_energy.clamp_min(EPS)
            )
            mean_rho = (
                float(base_strength)
                * band_profile[band_index]
                * time_weights[band_index]
            )
            mean_rho = torch.as_tensor(
                mean_rho, device=sample.device, dtype=sample.dtype
            ).clamp(0.0, 1.95)
            mean_rho = mean_rho.expand_as(raw_log_mean_amplitude)
            if float(snr_route_coherence_power) > 0.0:
                mean_rho = mean_rho * snr_route_coherence[
                    :, band_index
                ].pow(float(snr_route_coherence_power))
            log_mean_amplitude = mean_rho * raw_log_mean_amplitude
            log_mean_amplitude = log_mean_amplitude.clamp(
                min=math.log(0.05),
                max=math.log1p(float(snr_route_max_gain)),
            )
            mean_amplitude = torch.exp(log_mean_amplitude)

            candidate_energy = (
                mean_amplitude.square() * shared_energy
                + centered_energy
                + variance_amplitude.square() * reverse_energy
            ).clamp_min(EPS)
            candidate_score = torch.log(candidate_energy / forward_energy)
            post_score = snr_bias_scores_post[:, band_index]
            improvement_margin = (
                32.0
                * torch.finfo(sample.dtype).eps
                * (1.0 + post_score.abs())
            )
            candidate_improves = (
                candidate_score.abs() + improvement_margin < post_score.abs()
            )
            accepted = active & candidate_improves

            mean_route_weight = torch.where(
                accepted.view(-1, 1, 1),
                mean_amplitude.view(-1, 1, 1) - 1.0,
                torch.zeros_like(weight),
            )
            innovation_weight = torch.where(
                accepted.view(-1, 1, 1),
                variance_amplitude.view(-1, 1, 1) - 1.0,
                torch.zeros_like(weight),
            )
            active = accepted
            snr_bias_scores_after[:, band_index] = torch.where(
                accepted, candidate_score, post_score
            )
            snr_variance_log_ratio_after[:, band_index] = torch.where(
                accepted,
                variance_log_ratio_candidate,
                variance_log_ratio,
            )
            event_gate = torch.maximum(mean_rho, variance_rho)
            variance_gate[:, :, band_index, :] = variance_rho.view(-1, 1, 1)

        if use_variance_cap:
            if snr_route_mode == "legacy":
                max_innovation_expand = (
                    float(var_ratio_cap)
                    * target_reverse_var_patch
                    / reverse_var_patch
                ).sqrt().sub(1.0).clamp_min(0.0)
            else:
                case_count = sample.shape[0] // group_size
                target_case = target_reverse_var_patch.reshape(
                    case_count, group_size, *target_reverse_var_patch.shape[1:]
                ).mean(dim=1)
                reverse_case = reverse_var_patch.reshape(
                    case_count, group_size, *reverse_var_patch.shape[1:]
                ).mean(dim=1)
                max_innovation_expand = (
                    float(var_ratio_cap) * target_case / reverse_case.clamp_min(EPS)
                ).sqrt().sub(1.0).clamp_min(0.0)
                max_innovation_expand = max_innovation_expand.repeat_interleave(
                    group_size, dim=0
                )
            innovation_weight = torch.where(
                innovation_weight > 0.0,
                torch.minimum(innovation_weight, max_innovation_expand),
                innovation_weight,
            )

        if snr_trigger_mode == "snr_once":
            # Spend the one-shot event only when this band can actually alter
            # at least one Fourier coefficient after all gates and the
            # optional variance cap.  Otherwise a zero-effect event would
            # incorrectly block a later useful step.
            if snr_route_mode != "legacy":
                proposed_delta_fft = (
                    mean_route_weight.unsqueeze(2)
                    * case_mean_differential_fft[:, :, start:end, :]
                    + innovation_weight.unsqueeze(2)
                    * case_centered_differential_fft[:, :, start:end, :]
                )
            elif use_variance_cap:
                proposed_delta_fft = (
                    mean_route_weight.unsqueeze(2)
                    * mean_differential_fft[:, :, start:end, :]
                    + innovation_weight.unsqueeze(2)
                    * innovation_fft[:, :, start:end, :]
                )
            else:
                proposed_delta_fft = (
                    weight.unsqueeze(2)
                    * differential_fft[:, :, start:end, :]
                )
            proposed_peak = proposed_delta_fft.abs().reshape(
                sample.shape[0], -1
            ).amax(dim=1)
            if snr_route_mode == "legacy":
                effective_active = active & (proposed_peak > 0.0)
            else:
                differential_peak = differential_fft[
                    :, :, start:end, :
                ].abs().reshape(sample.shape[0], -1).amax(dim=1)
                numerical_floor = (
                    8.0
                    * torch.finfo(sample.dtype).eps
                    * differential_peak.clamp_min(1.0)
                )
                effective_active = active & (proposed_peak > numerical_floor)
            if snr_pool == "case":
                effective_by_case = effective_active.reshape(
                    -1, group_size
                ).any(dim=1, keepdim=True)
                effective_active = effective_by_case.expand(
                    -1, group_size
                ).reshape(-1)
            effective_mask = effective_active.to(sample.dtype).view(-1, 1, 1)
            weight = weight * effective_mask
            mean_route_weight = mean_route_weight * effective_mask
            innovation_weight = innovation_weight * effective_mask
            triggered_this_step[:, band_index] = effective_active
            triggered_total[:, band_index] |= effective_active
            triggered_step_total[:, band_index] = torch.where(
                effective_active,
                torch.full_like(triggered_step_total[:, band_index], int(t)),
                triggered_step_total[:, band_index],
            )
            triggered_score_total[:, band_index] = torch.where(
                effective_active,
                signed_bias,
                triggered_score_total[:, band_index],
            )
            if uses_closed_loop:
                triggered_post_score_total[:, band_index] = torch.where(
                    effective_active,
                    snr_bias_scores_post[:, band_index],
                    triggered_post_score_total[:, band_index],
                )
                triggered_coherence_total[:, band_index] = torch.where(
                    effective_active,
                    snr_route_coherence[:, band_index],
                    triggered_coherence_total[:, band_index],
                )
            if uses_energy_route:
                snr_bias_scores_after[:, band_index] = torch.where(
                    effective_active,
                    snr_bias_scores_after[:, band_index],
                    snr_bias_scores_post[:, band_index],
                )
                snr_variance_log_ratio_after[:, band_index] = torch.where(
                    effective_active,
                    snr_variance_log_ratio_after[:, band_index],
                    snr_variance_log_ratio[:, band_index],
                )
                triggered_after_score_total[:, band_index] = torch.where(
                    effective_active,
                    snr_bias_scores_after[:, band_index],
                    triggered_after_score_total[:, band_index],
                )
                triggered_variance_score_total[:, band_index] = torch.where(
                    effective_active,
                    snr_variance_log_ratio[:, band_index],
                    triggered_variance_score_total[:, band_index],
                )
                triggered_variance_after_score_total[:, band_index] = torch.where(
                    effective_active,
                    snr_variance_log_ratio_after[:, band_index],
                    triggered_variance_after_score_total[:, band_index],
                )
            triggered_direction_total[:, band_index] = torch.where(
                effective_active,
                correction_direction,
                triggered_direction_total[:, band_index],
            )
            triggered_gate_total[:, band_index] = torch.where(
                effective_active,
                event_gate,
                triggered_gate_total[:, band_index],
            )
        if snr_route_mode != "legacy":
            corrected_fft[:, :, start:end, :] = (
                sample_fft[:, :, start:end, :]
                + mean_route_weight.unsqueeze(2)
                * case_mean_differential_fft[:, :, start:end, :]
                + innovation_weight.unsqueeze(2)
                * case_centered_differential_fft[:, :, start:end, :]
            )
            mean_route_weight_means.append(mean_route_weight.mean())
            innovation_weight_means.append(innovation_weight.mean())
        elif use_variance_cap:
            corrected_fft[:, :, start:end, :] = (
                sample_fft[:, :, start:end, :]
                + mean_route_weight.unsqueeze(2)
                * mean_differential_fft[:, :, start:end, :]
                + innovation_weight.unsqueeze(2)
                * innovation_fft[:, :, start:end, :]
            )
            mean_route_weight_means.append(mean_route_weight.mean())
            innovation_weight_means.append(innovation_weight.mean())
        else:
            corrected_fft[:, :, start:end, :] = (
                sample_fft[:, :, start:end, :]
                + weight.unsqueeze(2) * differential_fft[:, :, start:end, :]
            )
            mean_route_weight_means.append(weight.mean())
            innovation_weight_means.append(weight.mean())

    if snr_trigger_mode == "snr_once" and trigger_state is not None:
        trigger_state["used"] = triggered_total
        trigger_state["step"] = triggered_step_total
        trigger_state["score"] = triggered_score_total
        if uses_closed_loop:
            trigger_state["post_score"] = triggered_post_score_total
            trigger_state["coherence"] = triggered_coherence_total
        if uses_energy_route:
            trigger_state["after_score"] = triggered_after_score_total
            trigger_state["variance_score"] = triggered_variance_score_total
            trigger_state["variance_after_score"] = (
                triggered_variance_after_score_total
            )
        trigger_state["direction"] = triggered_direction_total
        trigger_state["gate"] = triggered_gate_total

    applied_by_trajectory = triggered_this_step.any(dim=1)
    if snr_trigger_mode == "snr_once" and not bool(applied_by_trajectory.any()):
        if not return_diagnostics:
            return sample
        diagnostics = {
            "applied": torch.tensor(False, device=sample.device),
            "time_weights": time_weights,
            "band_profile": band_profile,
            "variance_gate_mean_per_band": variance_gate.mean(dim=(0, 1, 3)),
            "correction_rms": sample.new_zeros(()),
            "differential_rms": differential_patches.square().mean().sqrt(),
            "variance_before": sample.var(unbiased=False),
            "variance_after": sample.var(unbiased=False),
            "band_edges": torch.tensor(
                [band_slices[0][0]] + [end for _, end in band_slices],
                device=sample.device,
                dtype=torch.long,
            ),
            "band_layout": str(band_layout),
            "snr_trigger_mode": snr_trigger_mode,
            "snr_trigger_sidedness": snr_trigger_sidedness,
            "snr_bias_log_ratio": snr_bias_scores,
            "triggered_this_step": triggered_this_step,
            "triggered_total": triggered_total,
            "triggered_step": triggered_step_total,
            "triggered_score": triggered_score_total,
            "triggered_direction": triggered_direction_total,
            "triggered_gate": triggered_gate_total,
            "denoise_progress": sample.new_tensor(denoise_progress),
            "innovation_weight_mean_per_band": torch.stack(
                innovation_weight_means
            ),
            "mean_route_weight_mean_per_band": torch.stack(
                mean_route_weight_means
            ),
            "snr_route_mode": snr_route_mode,
            "snr_route_max_gain": float(snr_route_max_gain),
            "snr_route_min_coherence": float(snr_route_min_coherence),
            "snr_route_coherence_power": float(snr_route_coherence_power),
            "snr_pool": snr_pool,
            "snr_group_size": int(group_size),
        }
        if uses_closed_loop:
            diagnostics.update(
                {
                    "snr_bias_log_ratio_post": snr_bias_scores_post,
                    "snr_closed_loop_agreement": snr_closed_loop_agreement,
                    "triggered_post_score": triggered_post_score_total,
                    "triggered_coherence": triggered_coherence_total,
                    "snr_route_coherence": snr_route_coherence,
                }
            )
        if uses_energy_route:
            diagnostics.update(
                {
                    "snr_bias_log_ratio_after": snr_bias_scores_after,
                    "snr_variance_log_ratio": snr_variance_log_ratio,
                    "snr_variance_log_ratio_after": (
                        snr_variance_log_ratio_after
                    ),
                    "triggered_after_score": triggered_after_score_total,
                    "triggered_variance_score": (
                        triggered_variance_score_total
                    ),
                    "triggered_variance_after_score": (
                        triggered_variance_after_score_total
                    ),
                }
            )
        return sample, diagnostics

    corrected_patches = torch.fft.irfft(
        corrected_fft, n=sample_patches.shape[2], dim=2
    )
    corrected = _from_patches(corrected_patches, horizon)
    if snr_trigger_mode == "snr_once":
        corrected = torch.where(
            applied_by_trajectory.view(-1, 1, 1), corrected, sample
        )
    if not return_diagnostics:
        return corrected

    edges = [band_slices[0][0]] + [end for _, end in band_slices]
    correction = corrected - sample
    diagnostics = {
        "applied": torch.tensor(True, device=sample.device),
        "time_weights": time_weights,
        "band_profile": band_profile,
        "variance_gate_mean_per_band": variance_gate.mean(dim=(0, 1, 3)),
        "correction_rms": correction.square().mean().sqrt(),
        "differential_rms": (sample - reconstruction).square().mean().sqrt(),
        "variance_before": sample.var(unbiased=False),
        "variance_after": corrected.var(unbiased=False),
        "band_edges": torch.tensor(edges, device=sample.device, dtype=torch.long),
        "band_layout": str(band_layout),
        "snr_trigger_mode": snr_trigger_mode,
        "snr_trigger_sidedness": snr_trigger_sidedness,
        "snr_bias_log_ratio": snr_bias_scores,
        "triggered_this_step": triggered_this_step,
        "triggered_total": triggered_total,
        "triggered_step": triggered_step_total,
        "triggered_score": triggered_score_total,
        "triggered_direction": triggered_direction_total,
        "triggered_gate": triggered_gate_total,
        "denoise_progress": sample.new_tensor(denoise_progress),
        "innovation_weight_mean_per_band": torch.stack(
            innovation_weight_means
        ),
        "mean_route_weight_mean_per_band": torch.stack(
            mean_route_weight_means
        ),
        "snr_route_mode": snr_route_mode,
        "snr_route_max_gain": float(snr_route_max_gain),
        "snr_route_min_coherence": float(snr_route_min_coherence),
        "snr_route_coherence_power": float(snr_route_coherence_power),
        "snr_pool": snr_pool,
        "snr_group_size": int(group_size),
    }
    if uses_closed_loop:
        diagnostics.update(
            {
                "snr_bias_log_ratio_post": snr_bias_scores_post,
                "snr_closed_loop_agreement": snr_closed_loop_agreement,
                "triggered_post_score": triggered_post_score_total,
                "triggered_coherence": triggered_coherence_total,
                "snr_route_coherence": snr_route_coherence,
            }
        )
    if uses_energy_route:
        diagnostics.update(
            {
                "snr_bias_log_ratio_after": snr_bias_scores_after,
                "snr_variance_log_ratio": snr_variance_log_ratio,
                "snr_variance_log_ratio_after": snr_variance_log_ratio_after,
                "triggered_after_score": triggered_after_score_total,
                "triggered_variance_score": triggered_variance_score_total,
                "triggered_variance_after_score": (
                    triggered_variance_after_score_total
                ),
            }
        )
    return corrected, diagnostics


def _restore_exact_patch_means(corrected, reference, patch_len):
    """Restore means over the *valid* portion of every output patch."""
    patch_len = int(patch_len)
    batch, horizon, channels = reference.shape
    n_patches = _num_patches(horizon, patch_len)
    padded_horizon = n_patches * patch_len
    pad_len = padded_horizon - horizon

    def zero_pad_and_reshape(value):
        if pad_len:
            value = F.pad(value.transpose(1, 2), (0, pad_len)).transpose(1, 2)
        return value.reshape(batch, n_patches, patch_len, channels)

    corrected_patches = zero_pad_and_reshape(corrected)
    reference_patches = zero_pad_and_reshape(reference)
    valid = (
        torch.arange(padded_horizon, device=reference.device)
        .lt(horizon)
        .reshape(1, n_patches, patch_len, 1)
        .to(reference.dtype)
    )
    counts = valid.sum(dim=2).clamp_min(1.0)
    delta = ((reference_patches - corrected_patches) * valid).sum(dim=2) / counts
    corrected_patches = corrected_patches + delta.unsqueeze(2)
    return corrected_patches.reshape(batch, padded_horizon, channels)[:, :horizon, :]


def _patch_mean_max_abs_delta(left, right, patch_len):
    restored = _restore_exact_patch_means(left, right, patch_len)
    return (restored - left).abs().amax()


def _preserve_patch_ac_energy(corrected, reference, patch_len, return_scale=False):
    """Match reference AC energy for every valid patch and channel.

    AC energy is measured after subtracting each patch's own valid-sample mean.
    Consequently this operation cannot change the corrected patch mean.  Zero
    padding is masked out, so a final short patch is normalized using only its
    real forecast samples rather than the replicated FFT padding.
    """
    if corrected.shape != reference.shape or corrected.ndim != 3:
        raise ValueError(
            "corrected and reference must have the same [B, H, C] shape, got "
            f"{tuple(corrected.shape)} and {tuple(reference.shape)}"
        )
    patch_len = int(patch_len)
    batch, horizon, channels = reference.shape
    n_patches = _num_patches(horizon, patch_len)
    padded_horizon = n_patches * patch_len
    pad_len = padded_horizon - horizon

    def zero_pad_and_reshape(value):
        if pad_len:
            value = F.pad(value.transpose(1, 2), (0, pad_len)).transpose(1, 2)
        return value.reshape(batch, n_patches, patch_len, channels)

    corrected_patches = zero_pad_and_reshape(corrected)
    reference_patches = zero_pad_and_reshape(reference)
    valid = (
        torch.arange(padded_horizon, device=reference.device)
        .lt(horizon)
        .reshape(1, n_patches, patch_len, 1)
        .to(reference.dtype)
    )
    counts = valid.sum(dim=2, keepdim=True).clamp_min(1.0)
    corrected_mean = (corrected_patches * valid).sum(dim=2, keepdim=True) / counts
    reference_mean = (reference_patches * valid).sum(dim=2, keepdim=True) / counts
    corrected_ac = (corrected_patches - corrected_mean) * valid
    reference_ac = (reference_patches - reference_mean) * valid
    corrected_energy = corrected_ac.square().sum(dim=2, keepdim=True)
    reference_energy = reference_ac.square().sum(dim=2, keepdim=True)

    safe_energy = torch.where(
        corrected_energy > 0.0, corrected_energy, torch.ones_like(corrected_energy)
    )
    scale = torch.sqrt(reference_energy / safe_energy)
    can_rescale = (corrected_energy > 0.0) & torch.isfinite(scale)
    applied_scale = torch.where(can_rescale, scale, torch.ones_like(scale))
    scaled_ac = corrected_ac * applied_scale
    # A positive gamma cannot normally erase an AC component, but this fallback
    # keeps the invariant exact for degenerate/underflowed patches.
    scaled_ac = torch.where(can_rescale, scaled_ac, reference_ac)
    normalized = (corrected_mean + scaled_ac) * valid
    normalized = normalized.reshape(batch, padded_horizon, channels)[:, :horizon, :]
    if not return_scale:
        return normalized
    return normalized, applied_scale.squeeze(2)


def _patch_ac_energy(value, patch_len):
    """Return valid-sample AC energies with shape [B, patches, C]."""
    patch_len = int(patch_len)
    batch, horizon, channels = value.shape
    n_patches = _num_patches(horizon, patch_len)
    padded_horizon = n_patches * patch_len
    pad_len = padded_horizon - horizon
    if pad_len:
        value = F.pad(value.transpose(1, 2), (0, pad_len)).transpose(1, 2)
    patches = value.reshape(batch, n_patches, patch_len, channels)
    valid = (
        torch.arange(padded_horizon, device=value.device)
        .lt(horizon)
        .reshape(1, n_patches, patch_len, 1)
        .to(value.dtype)
    )
    counts = valid.sum(dim=2).clamp_min(1.0)
    means = (patches * valid).sum(dim=2) / counts
    return ((patches - means.unsqueeze(2)).square() * valid).sum(dim=2)


def _check_finite(name, value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def _validate_patch_stc_config(
    mode,
    patch_len,
    n_bands,
    spectral_strength,
    mean_strength,
    gamma_min,
    gamma_max,
    time_min,
    time_max,
    time_power,
    var_beta,
    var_min,
    mean_max_ratio,
    energy_norm,
    center_mode,
    group_size,
    gamma_pool="group_patch",
    gamma_log_deadband=0.1,
    gamma_confidence_prior=32.0,
    gamma_confidence_z=1.0,
    spectral_strategy="energy",
    band_layout="linear",
    time_adaptive=True,
    variance_adaptive=True,
    time_normalize=True,
    differential_reference="forward",
    high_frequency_ratio=1.0,
    variance_normalize=True,
):
    mode = str(mode).strip().lower()
    if mode not in {"none", "off", "spectral", "mean", "both"}:
        raise ValueError("mode must be one of: none, off, spectral, mean, both")
    if isinstance(patch_len, bool) or int(patch_len) != patch_len or int(patch_len) < 1:
        raise ValueError(f"patch_len must be a positive integer, got {patch_len}")
    if isinstance(n_bands, bool) or int(n_bands) != n_bands or int(n_bands) < 1:
        raise ValueError(f"n_bands must be a positive integer, got {n_bands}")
    if isinstance(group_size, bool) or int(group_size) != group_size or int(group_size) < 1:
        raise ValueError(f"group_size must be a positive integer, got {group_size}")

    spectral_strength = _check_finite("spectral_strength", spectral_strength)
    mean_strength = _check_finite("mean_strength", mean_strength)
    gamma_min = _check_finite("gamma_min", gamma_min)
    gamma_max = _check_finite("gamma_max", gamma_max)
    time_min = _check_finite("time_min", time_min)
    time_max = _check_finite("time_max", time_max)
    time_power = _check_finite("time_power", time_power)
    var_beta = _check_finite("var_beta", var_beta)
    var_min = _check_finite("var_min", var_min)
    mean_max_ratio = _check_finite("mean_max_ratio", mean_max_ratio)
    gamma_log_deadband = _check_finite("gamma_log_deadband", gamma_log_deadband)
    gamma_confidence_prior = _check_finite(
        "gamma_confidence_prior", gamma_confidence_prior
    )
    gamma_confidence_z = _check_finite("gamma_confidence_z", gamma_confidence_z)
    high_frequency_ratio = _check_finite(
        "high_frequency_ratio", high_frequency_ratio
    )
    if spectral_strength < 0.0 or mean_strength < 0.0:
        raise ValueError("spectral_strength and mean_strength must be non-negative")
    if gamma_min <= 0.0 or gamma_max < gamma_min:
        raise ValueError("gamma bounds must satisfy 0 < gamma_min <= gamma_max")
    if time_min < 0.0 or time_max < time_min:
        raise ValueError("time strengths must satisfy 0 <= time_min <= time_max")
    if time_power < 0.0:
        raise ValueError("time_power must be non-negative")
    if var_beta < 0.0 or not 0.0 <= var_min <= 1.0:
        raise ValueError("variance gate parameters require var_beta >= 0 and 0 <= var_min <= 1")
    if mean_max_ratio < 0.0:
        raise ValueError("mean_max_ratio must be non-negative")
    if gamma_log_deadband < 0.0:
        raise ValueError("gamma_log_deadband must be non-negative")
    if gamma_confidence_prior < 0.0 or gamma_confidence_z < 0.0:
        raise ValueError("gamma confidence parameters must be non-negative")
    if high_frequency_ratio < 0.0:
        raise ValueError("high_frequency_ratio must be non-negative")

    energy_norm = str(energy_norm).strip().lower()
    if energy_norm not in {"legacy", "weighted_bin"}:
        raise ValueError("energy_norm must be 'legacy' or 'weighted_bin'")
    center_mode = str(center_mode).strip().lower()
    if center_mode not in {"none", "ensemble", "group", "sample"}:
        raise ValueError("center_mode must be one of: none, ensemble, group, sample")
    gamma_pool = str(gamma_pool).strip().lower()
    if gamma_pool not in {"local", "legacy", "patch", "group_patch", "batch_patch"}:
        raise ValueError(
            "gamma_pool must be one of: local, legacy, patch, group_patch, batch_patch"
        )
    spectral_strategy = str(spectral_strategy).strip().lower()
    if spectral_strategy not in {"energy", "differential"}:
        raise ValueError("spectral_strategy must be 'energy' or 'differential'")
    band_layout = str(band_layout).strip().lower()
    if band_layout not in {"linear", "log"}:
        raise ValueError("band_layout must be 'linear' or 'log'")
    if not isinstance(time_adaptive, (bool, int)):
        raise ValueError("time_adaptive must be boolean")
    if not isinstance(time_normalize, (bool, int)):
        raise ValueError("time_normalize must be boolean")
    if not isinstance(variance_adaptive, (bool, int)):
        raise ValueError("variance_adaptive must be boolean")
    if not isinstance(variance_normalize, (bool, int)):
        raise ValueError("variance_normalize must be boolean")
    differential_reference = str(differential_reference).strip().lower()
    if differential_reference not in {"forward", "x0"}:
        raise ValueError("differential_reference must be 'forward' or 'x0'")
    return (
        mode,
        energy_norm,
        center_mode,
        gamma_pool,
        spectral_strategy,
        band_layout,
        bool(time_adaptive),
        bool(variance_adaptive),
        bool(time_normalize),
        differential_reference,
        high_frequency_ratio,
        bool(variance_normalize),
    )


def _estimate_band_gamma(
    cur_energy,
    target_energy,
    band_weights,
    gamma_min,
    gamma_max,
    gamma_pool="group_patch",
    group_size=1,
    log_deadband=0.1,
    confidence_prior=32.0,
    confidence_z=1.0,
):
    """Estimate a statistically shrunk band gain.

    A local short-patch periodogram is extremely noisy.  The robust modes first
    normalize by target energy and pool ratios across forecast patches and,
    when available, the contiguous ensemble group belonging to one forecast
    case.  Correction happens in log-energy space only beyond a sampling-noise
    deadband, then receives an empirical-count confidence shrinkage.

    ``local``/``legacy`` exactly retain the former per-patch gamma semantics.
    """
    if cur_energy.shape != target_energy.shape or cur_energy.ndim != 3:
        raise ValueError("cur_energy and target_energy must share shape [B, P, C]")
    gamma_pool = str(gamma_pool).strip().lower()
    ratio = (cur_energy / target_energy.clamp_min(EPS)).clamp(EPS, 1.0 / EPS)
    batch, n_patches, channels = ratio.shape

    if gamma_pool in {"local", "legacy"}:
        raw_log_ratio = -torch.log(ratio)
        effective_log_ratio = raw_log_ratio
        deadband = 0.0
        confidence = 1.0
        effective_count = 1.0
    else:
        if gamma_pool == "batch_patch":
            pooled_ratio = ratio.mean(dim=(0, 1), keepdim=True).expand_as(ratio)
            pool_observations = batch * n_patches
        elif gamma_pool == "group_patch" and int(group_size) > 1 and batch % int(group_size) == 0:
            group_size = int(group_size)
            n_groups = batch // group_size
            grouped = ratio.reshape(n_groups, group_size, n_patches, channels)
            pooled = grouped.mean(dim=(1, 2), keepdim=True)
            pooled_ratio = pooled.expand_as(grouped).reshape_as(ratio)
            pool_observations = group_size * n_patches
        else:
            pooled_ratio = ratio.mean(dim=1, keepdim=True).expand_as(ratio)
            pool_observations = n_patches

        weights = band_weights.to(device=ratio.device, dtype=ratio.dtype)
        effective_bins = weights.sum().square() / weights.square().sum().clamp_min(EPS)
        effective_count_tensor = effective_bins * float(pool_observations)
        sampling_deadband = float(confidence_z) / torch.sqrt(
            effective_count_tensor.clamp_min(1.0)
        )
        deadband_tensor = torch.maximum(
            ratio.new_tensor(float(log_deadband)), sampling_deadband
        )
        confidence_tensor = effective_count_tensor / (
            effective_count_tensor + float(confidence_prior)
        )

        raw_log_ratio = -torch.log(pooled_ratio.clamp_min(EPS))
        excess = torch.relu(raw_log_ratio.abs() - deadband_tensor)
        effective_log_ratio = raw_log_ratio.sign() * excess * confidence_tensor
        deadband = deadband_tensor
        confidence = confidence_tensor
        effective_count = effective_count_tensor

    log_gamma = 0.5 * effective_log_ratio
    log_gamma = log_gamma.clamp(math.log(float(gamma_min)), math.log(float(gamma_max)))
    gamma = torch.exp(log_gamma)
    return gamma, {
        "raw_log_ratio": raw_log_ratio,
        "effective_log_ratio": effective_log_ratio,
        "deadband": torch.as_tensor(deadband, device=ratio.device, dtype=ratio.dtype),
        "confidence": torch.as_tensor(confidence, device=ratio.device, dtype=ratio.dtype),
        "effective_count": torch.as_tensor(
            effective_count, device=ratio.device, dtype=ratio.dtype
        ),
    }


def _patch_mean_drift(y0_hat, x_context, t, n_steps, patch_len, base_strength,
                      time_min, time_max, time_power, var_beta, var_min,
                      max_ratio):
    if float(base_strength) == 0.0:
        return torch.zeros_like(y0_hat)
    horizon = y0_hat.shape[1]
    anchor = _linear_history_anchor(x_context, horizon)
    y0_p, _ = _to_patches(y0_hat, patch_len)
    anchor_p, _ = _to_patches(anchor, patch_len)
    drift_patch = (anchor_p - y0_p).mean(dim=2)

    hist_scale = x_context[:, -min(48, x_context.shape[1]):, :].std(dim=1, keepdim=False).clamp_min(EPS)
    max_abs = float(max_ratio) * hist_scale.unsqueeze(1)
    drift_patch = drift_patch.clamp(-max_abs, max_abs)
    drift_patch = _smooth_patch_values(drift_patch)

    w_t = _time_gate(t, n_steps, time_min, time_max, time_power)
    w_var = _variance_gate_from_history(
        x_context, horizon, patch_len, beta=var_beta, min_gate=var_min
    ).to(y0_hat.device)
    drift_patch = float(base_strength) * float(w_t) * w_var * drift_patch
    return _expand_patch_values(drift_patch, horizon, patch_len)


def _spectral_residual_correct(residual, target_var, t, n_steps, patch_len, n_bands,
                               base_strength, gamma_min, gamma_max,
                               time_min, time_max, time_power, var_beta, var_min,
                               x_context=None, energy_norm="legacy",
                               preserve_dc=True, return_diagnostics=False,
                               preserve_residual_energy=True,
                               gamma_pool="group_patch", group_size=1,
                               gamma_log_deadband=0.1,
                               gamma_confidence_prior=32.0,
                               gamma_confidence_z=1.0):
    if residual.ndim != 3:
        raise ValueError(f"residual must have shape [B, H, C], got {tuple(residual.shape)}")
    if int(patch_len) < 1:
        raise ValueError(f"patch_len must be positive, got {patch_len}")
    if int(n_bands) < 1:
        raise ValueError(f"n_bands must be positive, got {n_bands}")
    if float(gamma_min) <= 0.0 or float(gamma_max) < float(gamma_min):
        raise ValueError("gamma bounds must satisfy 0 < gamma_min <= gamma_max")
    energy_norm = str(energy_norm).strip().lower()
    if energy_norm not in {"legacy", "weighted_bin"}:
        raise ValueError("energy_norm must be 'legacy' or 'weighted_bin'")
    gamma_pool = str(gamma_pool).strip().lower()
    if gamma_pool not in {"local", "legacy", "patch", "group_patch", "batch_patch"}:
        raise ValueError(
            "gamma_pool must be one of: local, legacy, patch, group_patch, batch_patch"
        )
    if float(gamma_log_deadband) < 0.0:
        raise ValueError("gamma_log_deadband must be non-negative")
    if float(gamma_confidence_prior) < 0.0 or float(gamma_confidence_z) < 0.0:
        raise ValueError("gamma confidence parameters must be non-negative")

    target_var = torch.as_tensor(target_var, device=residual.device, dtype=residual.dtype)
    try:
        target_var = torch.broadcast_to(target_var, residual.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"target_var with shape {tuple(target_var.shape)} is not broadcastable to "
            f"residual shape {tuple(residual.shape)}"
        ) from exc
    if bool((target_var < 0).any()):
        raise ValueError("target_var must be non-negative")

    if float(base_strength) == 0.0:
        if not return_diagnostics:
            return residual
        zero = residual.new_zeros(())
        return residual, {
            "applied": torch.tensor(False, device=residual.device),
            "variance_before": residual.var(unbiased=False),
            "variance_after": residual.var(unbiased=False),
            "target_variance": target_var.mean(),
            "patch_mean_max_abs_change": zero,
            "ac_energy_relative_error_max": zero,
            "energy_rescale_mean": residual.new_ones(()),
            "preserve_residual_energy": torch.tensor(
                bool(preserve_residual_energy), device=residual.device
            ),
            "gamma_pool": gamma_pool,
            "gate_mean_per_band": residual.new_empty(0),
            "gamma_mean_per_band": residual.new_empty(0),
            "factor_mean_per_band": residual.new_empty(0),
            "raw_log_ratio_mean_per_band": residual.new_empty(0),
            "effective_log_ratio_mean_per_band": residual.new_empty(0),
            "gamma_deadband_per_band": residual.new_empty(0),
            "gamma_confidence_per_band": residual.new_empty(0),
            "gamma_effective_count_per_band": residual.new_empty(0),
            "band_edges": torch.empty(0, device=residual.device, dtype=torch.long),
        }

    patches, horizon = _to_patches(residual, patch_len)
    var_patches, _ = _to_patches(target_var, patch_len)
    target_var_patch = var_patches.mean(dim=2).clamp_min(EPS)
    residual_fft = torch.fft.rfft(patches, dim=2)
    corrected_fft = residual_fft.clone()

    w_t = _time_gate(t, n_steps, time_min, time_max, time_power)
    lam = float(base_strength) * float(w_t)

    band_slices = _make_band_slices(patches.shape[2], n_bands, preserve_dc=preserve_dc)
    fft_weights = _rfft_weights(
        patches.shape[2], device=residual.device, dtype=residual_fft.real.dtype
    )
    w_var = _band_variance_gate_from_history(
        x_context,
        target_var_patch,
        patches.shape[2],
        band_slices,
        fft_weights,
        beta=var_beta,
        min_gate=var_min,
        preserve_dc=preserve_dc,
    )
    gamma_values = []
    factor_values = []
    gamma_stat_values = []
    for k, (start, end) in enumerate(band_slices):
        band_fft = residual_fft[:, :, start:end, :]
        if energy_norm == "weighted_bin":
            weights = fft_weights[start:end].view(1, 1, -1, 1)
            cur_energy = (
                band_fft.abs().square() * weights
            ).sum(dim=2) / weights.sum().clamp_min(EPS)
            estimator_weights = fft_weights[start:end]
        else:
            cur_energy = band_fft.abs().square().mean(dim=2)
            estimator_weights = torch.ones_like(fft_weights[start:end])
        # Both branches above estimate energy *per RFFT bin*.  Under the
        # unnormalised torch FFT convention, a white process with variance v
        # has E|X_k|^2 = L*v for every bin.  The former legacy implementation
        # multiplied this target by the number of bins despite using a mean,
        # inflating white-noise variance by roughly that band width.
        target_energy = float(patches.shape[2]) * target_var_patch
        cur_energy = cur_energy.clamp_min(EPS)
        gamma, gamma_stats = _estimate_band_gamma(
            cur_energy,
            target_energy,
            estimator_weights,
            gamma_min,
            gamma_max,
            gamma_pool=gamma_pool,
            group_size=group_size,
            log_deadband=gamma_log_deadband,
            confidence_prior=gamma_confidence_prior,
            confidence_z=gamma_confidence_z,
        )
        gamma_lambda = lam * w_var[:, :, k, :]
        factor = gamma.pow(gamma_lambda).unsqueeze(2)
        corrected_fft[:, :, start:end, :] = band_fft * factor
        if return_diagnostics:
            gamma_values.append(gamma)
            factor_values.append(factor.squeeze(2))
            gamma_stat_values.append(gamma_stats)

    corrected_patches = torch.fft.irfft(corrected_fft, n=patches.shape[2], dim=2)
    corrected = _from_patches(corrected_patches, horizon)
    if bool(preserve_dc):
        # Keeping bin zero untouched preserves full-patch means analytically;
        # this final correction also covers the valid part of a padded tail
        # patch and removes floating-point roundoff.
        corrected = _restore_exact_patch_means(corrected, residual, patch_len)
    energy_scale = None
    if bool(preserve_residual_energy):
        if return_diagnostics:
            corrected, energy_scale = _preserve_patch_ac_energy(
                corrected, residual, patch_len, return_scale=True
            )
        else:
            corrected = _preserve_patch_ac_energy(corrected, residual, patch_len)
        if bool(preserve_dc):
            corrected = _restore_exact_patch_means(corrected, residual, patch_len)
    if not return_diagnostics:
        return corrected

    if gamma_values:
        gamma_tensor = torch.stack(gamma_values, dim=2)
        factor_tensor = torch.stack(factor_values, dim=2)
        gate_mean_per_band = w_var.mean(dim=(0, 1, 3))
        gamma_mean_per_band = gamma_tensor.mean(dim=(0, 1, 3))
        factor_mean_per_band = factor_tensor.mean(dim=(0, 1, 3))
        raw_log_ratio_mean_per_band = torch.stack(
            [stats["raw_log_ratio"].mean() for stats in gamma_stat_values]
        )
        effective_log_ratio_mean_per_band = torch.stack(
            [stats["effective_log_ratio"].mean() for stats in gamma_stat_values]
        )
        gamma_deadband_per_band = torch.stack(
            [stats["deadband"].mean() for stats in gamma_stat_values]
        )
        gamma_confidence_per_band = torch.stack(
            [stats["confidence"].mean() for stats in gamma_stat_values]
        )
        gamma_effective_count_per_band = torch.stack(
            [stats["effective_count"].mean() for stats in gamma_stat_values]
        )
        edge_values = [band_slices[0][0]] + [end for _, end in band_slices]
        band_edges = torch.tensor(edge_values, device=residual.device, dtype=torch.long)
    else:
        gate_mean_per_band = residual.new_empty(0)
        gamma_mean_per_band = residual.new_empty(0)
        factor_mean_per_band = residual.new_empty(0)
        raw_log_ratio_mean_per_band = residual.new_empty(0)
        effective_log_ratio_mean_per_band = residual.new_empty(0)
        gamma_deadband_per_band = residual.new_empty(0)
        gamma_confidence_per_band = residual.new_empty(0)
        gamma_effective_count_per_band = residual.new_empty(0)
        band_edges = torch.empty(0, device=residual.device, dtype=torch.long)
    mean_delta = _patch_mean_max_abs_delta(corrected, residual, patch_len)
    ac_energy_before = _patch_ac_energy(residual, patch_len)
    ac_energy_after = _patch_ac_energy(corrected, patch_len)
    ac_energy_error = (
        (ac_energy_after - ac_energy_before).abs()
        / ac_energy_before.clamp_min(EPS)
    ).amax()
    diagnostics = {
        "applied": torch.tensor(bool(band_slices) and lam != 0.0, device=residual.device),
        "variance_before": residual.var(unbiased=False),
        "variance_after": corrected.var(unbiased=False),
        "target_variance": target_var.mean(),
        "patch_mean_max_abs_change": mean_delta,
        "ac_energy_relative_error_max": ac_energy_error,
        "energy_rescale_mean": (
            energy_scale.mean() if energy_scale is not None else residual.new_ones(())
        ),
        "preserve_residual_energy": torch.tensor(
            bool(preserve_residual_energy), device=residual.device
        ),
        "gamma_pool": gamma_pool,
        "gate_mean_per_band": gate_mean_per_band,
        "gamma_mean_per_band": gamma_mean_per_band,
        "factor_mean_per_band": factor_mean_per_band,
        "raw_log_ratio_mean_per_band": raw_log_ratio_mean_per_band,
        "effective_log_ratio_mean_per_band": effective_log_ratio_mean_per_band,
        "gamma_deadband_per_band": gamma_deadband_per_band,
        "gamma_confidence_per_band": gamma_confidence_per_band,
        "gamma_effective_count_per_band": gamma_effective_count_per_band,
        "band_edges": band_edges,
    }
    return corrected, diagnostics


@torch.no_grad()
def p_sample_pe_patch_stc(
    model, x, x_mark, y, y_0_hat, gx, y_T_mean, t,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled_all, betas_bar_all, betas_tiled_m_1_all, betas_bar_m_1_all,
    mode="both", patch_len=24, n_bands=3,
    spectral_strength=0.5, mean_strength=0.05,
    gamma_min=0.5, gamma_max=2.0,
    time_min=0.0, time_max=1.0, time_power=1.0,
    var_beta=0.5, var_min=0.2, mean_max_ratio=0.5,
    energy_norm="legacy", center_mode="none", group_size=1,
    preserve_dc=True, return_diagnostics=False,
    preserve_residual_energy=True,
    gamma_pool="group_patch", gamma_log_deadband=0.1,
    gamma_confidence_prior=32.0, gamma_confidence_z=1.0,
    spectral_strategy="energy", band_layout="linear",
    time_adaptive=True, variance_adaptive=True,
    time_normalize=True,
    differential_reference="forward",
    high_frequency_ratio=1.0,
    variance_normalize=True,
    snr_trigger_mode="always",
    snr_bias_threshold=0.0,
    snr_trigger_sidedness="two_sided",
    var_ratio_cap=0.0,
    snr_bias_scale=5.0,
    trigger_state=None,
    snr_pool="trajectory",
    snr_route_mode="legacy",
    snr_route_max_gain=1.0,
    snr_route_min_coherence=0.0,
    snr_route_coherence_power=0.0,
):
    device = next(model.parameters()).device
    t_tensor = torch.tensor([t], device=device)
    (
        mode,
        energy_norm,
        center_mode,
        gamma_pool,
        spectral_strategy,
        band_layout,
        time_adaptive,
        variance_adaptive,
        time_normalize,
        differential_reference,
        high_frequency_ratio,
        variance_normalize,
    ) = _validate_patch_stc_config(
        mode, patch_len, n_bands,
        spectral_strength, mean_strength, gamma_min, gamma_max,
        time_min, time_max, time_power, var_beta, var_min, mean_max_ratio,
        energy_norm, center_mode, group_size,
        gamma_pool, gamma_log_deadband, gamma_confidence_prior, gamma_confidence_z,
        spectral_strategy, band_layout, time_adaptive, variance_adaptive,
        time_normalize,
        differential_reference,
        high_frequency_ratio,
        variance_normalize,
    )
    snr_pool, group_size = _validate_snr_pool_config(
        snr_pool, group_size, y.shape[0]
    )
    (
        snr_trigger_mode,
        snr_bias_threshold,
        snr_trigger_sidedness,
    ) = _validate_snr_trigger_config(
        snr_trigger_mode,
        snr_bias_threshold,
        variance_adaptive,
        snr_trigger_sidedness,
    )
    (
        snr_route_mode,
        snr_route_max_gain,
        snr_route_min_coherence,
        snr_route_coherence_power,
    ) = _validate_snr_route_config(
        snr_route_mode,
        snr_route_max_gain,
        snr_route_min_coherence,
        snr_route_coherence_power,
        trigger_mode=snr_trigger_mode,
        snr_pool=snr_pool,
        group_size=group_size,
    )

    eps_theta, sigma_theta = model(x, x_mark, y, y_0_hat, gx, t_tensor)
    eps_theta = eps_theta.to(device).detach()
    sigma_theta = sigma_theta.to(device).detach()

    z = torch.randn_like(y)
    sqrt_one_minus_alpha_bar_t = extract(one_minus_alphas_bar_sqrt, t_tensor, y)
    sqrt_alpha_bar_t = (1 - sqrt_one_minus_alpha_bar_t.square()).sqrt()
    sqrt_alpha_bar_prev = extract(alpha_bar_prev, t_tensor, y).sqrt()
    betas_bar = extract(betas_bar_all, t_tensor, y)
    noise = betas_bar * gx
    forward_var_prev = extract(betas_bar_m_1_all, t_tensor, y) * gx

    y_0_reparam = 1 / sqrt_alpha_bar_t * (
        y - (1 - sqrt_alpha_bar_t) * y_T_mean - eps_theta * torch.sqrt(noise)
    )
    current_forward_reference = (
        sqrt_alpha_bar_t * y_0_reparam
        + (1.0 - sqrt_alpha_bar_t) * y_T_mean
    )
    state_snr_bias_scores = None
    if (
        snr_trigger_mode == "snr_once"
        and mode in ("spectral", "both")
        and spectral_strategy == "differential"
    ):
        state_band_slices = _make_temporal_band_slices(
            int(patch_len),
            int(n_bands),
            layout=band_layout,
            preserve_dc=preserve_dc,
        )
        state_snr_bias_scores = _state_band_snr_bias_scores(
            y,
            current_forward_reference,
            noise,
            int(patch_len),
            state_band_slices,
            snr_pool=snr_pool,
            group_size=group_size,
        )
    gamma_0, gamma_1, gamma_2 = calc_gammas(
        alphas, alphas_cumprod, alphas_cumprod_sum, alpha_bar_prev,
        alphas_cumprod_sum_prev, betas_tiled_m_1_all, betas_bar_m_1_all,
        gx, gx, t_tensor,
    )
    target_reverse_var = cal_sigma_tilde(
        alphas,
        alphas_cumprod,
        alphas_cumprod_sum,
        alpha_bar_prev,
        alphas_cumprod_sum_prev,
        betas_tiled_m_1_all,
        betas_bar_m_1_all,
        gx,
        gx,
        t_tensor,
    ).clamp_min(EPS)
    mean_raw = (gamma_0 * y_0_reparam + gamma_1 * y + gamma_2 * y_T_mean).to(device)
    innovation_var = sigma_theta.clamp_min(EPS)
    innovation = torch.sqrt(innovation_var) * z.to(device)

    output_mean = mean_raw
    if mode in ("mean", "both"):
        drift = _patch_mean_drift(
            y_0_reparam, x, t, int(model.num_timesteps), patch_len,
            mean_strength, time_min, time_max, time_power,
            var_beta, var_min, mean_max_ratio,
        )
        output_mean = output_mean + sqrt_alpha_bar_prev * drift

    spectral_diagnostics = None
    if mode in ("spectral", "both") and spectral_strategy == "energy":
        residual_center = None
        if center_mode in ("ensemble", "group", "sample"):
            innovation, residual_center = _center_by_group(innovation, group_size)
        spectral_result = _spectral_residual_correct(
            innovation, innovation_var, t, int(model.num_timesteps), patch_len, n_bands,
            spectral_strength, gamma_min, gamma_max,
            time_min, time_max, time_power, var_beta, var_min, x_context=x,
            energy_norm=energy_norm, preserve_dc=preserve_dc,
            return_diagnostics=return_diagnostics,
            preserve_residual_energy=preserve_residual_energy,
            gamma_pool=gamma_pool, group_size=group_size,
            gamma_log_deadband=gamma_log_deadband,
            gamma_confidence_prior=gamma_confidence_prior,
            gamma_confidence_z=gamma_confidence_z,
        )
        if return_diagnostics:
            innovation, spectral_diagnostics = spectral_result
        else:
            innovation = spectral_result
        innovation = _restore_group_center(innovation, residual_center, group_size)
    output = output_mean + innovation
    if mode in ("spectral", "both") and spectral_strategy == "differential":
        forward_reference = (
            sqrt_alpha_bar_prev * y_0_reparam
            + (1.0 - sqrt_alpha_bar_prev) * y_T_mean
        )
        if differential_reference == "forward":
            spectral_reference = forward_reference
        else:
            spectral_reference = y_0_reparam
        spectral_result = _spectral_differential_correct(
            output,
            spectral_reference,
            innovation_var,
            x,
            t,
            int(model.num_timesteps),
            patch_len,
            n_bands,
            spectral_strength,
            time_min=time_min,
            time_max=time_max,
            time_power=time_power,
            var_beta=var_beta,
            var_min=var_min,
            band_layout=band_layout,
            time_adaptive=time_adaptive,
            time_normalize=time_normalize,
            variance_adaptive=variance_adaptive,
            variance_normalize=variance_normalize,
            high_frequency_ratio=high_frequency_ratio,
            preserve_dc=preserve_dc,
            return_diagnostics=return_diagnostics,
            reverse_mean=output_mean,
            forward_var=forward_var_prev,
            snr_reference=forward_reference,
            snr_bias_scores=state_snr_bias_scores,
            snr_trigger_mode=snr_trigger_mode,
            snr_bias_threshold=snr_bias_threshold,
            snr_trigger_sidedness=snr_trigger_sidedness,
            target_reverse_var=target_reverse_var,
            var_ratio_cap=var_ratio_cap,
            snr_bias_scale=snr_bias_scale,
            trigger_state=trigger_state,
            snr_pool=snr_pool,
            group_size=group_size,
            snr_route_mode=snr_route_mode,
            snr_route_max_gain=snr_route_max_gain,
            snr_route_min_coherence=snr_route_min_coherence,
            snr_route_coherence_power=snr_route_coherence_power,
        )
        if return_diagnostics:
            output, spectral_diagnostics = spectral_result
        else:
            output = spectral_result
    if not return_diagnostics:
        return output
    mean_drift_rms = drift.square().mean().sqrt() if mode in ("mean", "both") else output.new_zeros(())
    return output, {
        "mode": mode,
        "timestep": int(t),
        "spectral_strategy": spectral_strategy,
        "differential_reference": differential_reference,
        "snr_trigger_mode": snr_trigger_mode,
        "snr_bias_threshold": float(snr_bias_threshold),
        "snr_trigger_sidedness": snr_trigger_sidedness,
        "var_ratio_cap": float(var_ratio_cap),
        "snr_bias_scale": float(snr_bias_scale),
        "snr_pool": snr_pool,
        "snr_group_size": int(group_size),
        "snr_route_mode": snr_route_mode,
        "snr_route_max_gain": float(snr_route_max_gain),
        "snr_route_min_coherence": float(snr_route_min_coherence),
        "snr_route_coherence_power": float(snr_route_coherence_power),
        "mean_drift_rms": mean_drift_rms,
        "spectral": spectral_diagnostics,
    }


@torch.no_grad()
def p_sample_loop_pe_patch_stc(
    model, x, x_mark, y_0_hat, gx, y_T_mean, n_steps,
    alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
    alpha_bar_prev, alphas_cumprod_sum_prev,
    betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    mode="both", patch_len=24, n_bands=3,
    spectral_strength=0.5, mean_strength=0.05,
    gamma_min=0.5, gamma_max=2.0,
    time_min=0.0, time_max=1.0, time_power=1.0,
    var_beta=0.5, var_min=0.2, mean_max_ratio=0.5,
    energy_norm="legacy", center_mode="none", group_size=1,
    terminal_adapter=None, terminal_start_scale=1.0,
    prior_terminal_bridge=None, virtual_prior_step=False,
    preserve_dc=True, return_diagnostics=False,
    preserve_residual_energy=True,
    gamma_pool="group_patch", gamma_log_deadband=0.1,
    gamma_confidence_prior=32.0, gamma_confidence_z=1.0,
    spectral_strategy="energy", band_layout="linear",
    time_adaptive=True, variance_adaptive=True,
    time_normalize=True,
    differential_reference="forward",
    high_frequency_ratio=1.0,
    variance_normalize=True,
    snr_trigger_mode="always",
    snr_bias_threshold=0.0,
    snr_trigger_sidedness="two_sided",
    var_ratio_cap=0.0,
    snr_bias_scale=5.0,
    snr_pool="trajectory",
    snr_route_mode="legacy",
    snr_route_max_gain=1.0,
    snr_route_min_coherence=0.0,
    snr_route_coherence_power=0.0,
):
    (
        mode,
        energy_norm,
        center_mode,
        gamma_pool,
        spectral_strategy,
        band_layout,
        time_adaptive,
        variance_adaptive,
        time_normalize,
        differential_reference,
        high_frequency_ratio,
        variance_normalize,
    ) = _validate_patch_stc_config(
        mode, patch_len, n_bands,
        spectral_strength, mean_strength, gamma_min, gamma_max,
        time_min, time_max, time_power, var_beta, var_min, mean_max_ratio,
        energy_norm, center_mode, group_size,
        gamma_pool, gamma_log_deadband, gamma_confidence_prior, gamma_confidence_z,
        spectral_strategy, band_layout, time_adaptive, variance_adaptive,
        time_normalize,
        differential_reference,
        high_frequency_ratio,
        variance_normalize,
    )
    snr_pool, group_size = _validate_snr_pool_config(
        snr_pool, group_size, y_0_hat.shape[0]
    )
    (
        snr_trigger_mode,
        snr_bias_threshold,
        snr_trigger_sidedness,
    ) = _validate_snr_trigger_config(
        snr_trigger_mode,
        snr_bias_threshold,
        variance_adaptive,
        snr_trigger_sidedness,
    )
    (
        snr_route_mode,
        snr_route_max_gain,
        snr_route_min_coherence,
        snr_route_coherence_power,
    ) = _validate_snr_route_config(
        snr_route_mode,
        snr_route_max_gain,
        snr_route_min_coherence,
        snr_route_coherence_power,
        trigger_mode=snr_trigger_mode,
        snr_pool=snr_pool,
        group_size=group_size,
    )
    device = next(model.parameters()).device
    cur_y = adapt_terminal_start(
        y_T_mean, gx, terminal_adapter, terminal_start_scale,
        prior_terminal_bridge, x_context=x,
    ).to(device)
    if virtual_prior_step:
        cur_y = p_sample_prior_to_terminal(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean,
            n_steps, torch.sqrt(alphas_cumprod), betas_bar,
        )

    y_p_seq = [cur_y]
    step_diagnostics = []
    trigger_state = {} if snr_trigger_mode == "snr_once" else None
    for t in reversed(range(1, n_steps)):
        sample_result = p_sample_pe_patch_stc(
            model, x, x_mark, cur_y, y_0_hat, gx, y_T_mean, t,
            alphas, one_minus_alphas_bar_sqrt, alphas_cumprod, alphas_cumprod_sum,
            alpha_bar_prev, alphas_cumprod_sum_prev,
            betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
            mode=mode, patch_len=patch_len, n_bands=n_bands,
            spectral_strength=spectral_strength, mean_strength=mean_strength,
            gamma_min=gamma_min, gamma_max=gamma_max,
            time_min=time_min, time_max=time_max, time_power=time_power,
            var_beta=var_beta, var_min=var_min, mean_max_ratio=mean_max_ratio,
            energy_norm=energy_norm, center_mode=center_mode, group_size=group_size,
            preserve_dc=preserve_dc, return_diagnostics=return_diagnostics,
            preserve_residual_energy=preserve_residual_energy,
            gamma_pool=gamma_pool, gamma_log_deadband=gamma_log_deadband,
            gamma_confidence_prior=gamma_confidence_prior,
            gamma_confidence_z=gamma_confidence_z,
            spectral_strategy=spectral_strategy, band_layout=band_layout,
            time_adaptive=time_adaptive, variance_adaptive=variance_adaptive,
            time_normalize=time_normalize,
            differential_reference=differential_reference,
            high_frequency_ratio=high_frequency_ratio,
            variance_normalize=variance_normalize,
            snr_trigger_mode=snr_trigger_mode,
            snr_bias_threshold=snr_bias_threshold,
            snr_trigger_sidedness=snr_trigger_sidedness,
            var_ratio_cap=var_ratio_cap,
            snr_bias_scale=snr_bias_scale,
            trigger_state=trigger_state,
            snr_pool=snr_pool,
            snr_route_mode=snr_route_mode,
            snr_route_max_gain=snr_route_max_gain,
            snr_route_min_coherence=snr_route_min_coherence,
            snr_route_coherence_power=snr_route_coherence_power,
        )
        if return_diagnostics:
            cur_y, current_diagnostics = sample_result
            step_diagnostics.append(current_diagnostics)
        else:
            cur_y = sample_result
        y_p_seq.append(cur_y)
    assert len(y_p_seq) == n_steps

    y_0 = p_sample_t_1to0_pe(
        model, x, x_mark, y_p_seq[-1], y_0_hat, gx, y_T_mean,
        one_minus_alphas_bar_sqrt, alphas, alphas_cumprod, alphas_cumprod_sum,
        alpha_bar_prev, alphas_cumprod_sum_prev,
        betas_tiled, betas_bar, betas_tiled_m_1, betas_bar_m_1,
    )
    y_p_seq.append(y_0)
    if trigger_state is not None:
        model._last_patch_stc_trigger_state = {
            key: value.detach()
            for key, value in trigger_state.items()
            if torch.is_tensor(value)
        }
        model._last_patch_stc_snr_pool = snr_pool
        model._last_patch_stc_snr_group_size = int(group_size)
    if not return_diagnostics:
        return y_p_seq
    return y_p_seq, {
        "mode": mode,
        "spectral_strategy": spectral_strategy,
        "band_layout": band_layout,
        "time_adaptive": bool(time_adaptive),
        "variance_adaptive": bool(variance_adaptive),
        "differential_reference": differential_reference,
        "snr_trigger_mode": snr_trigger_mode,
        "snr_bias_threshold": float(snr_bias_threshold),
        "snr_trigger_sidedness": snr_trigger_sidedness,
        "var_ratio_cap": float(var_ratio_cap),
        "snr_bias_scale": float(snr_bias_scale),
        "snr_pool": snr_pool,
        "snr_group_size": int(group_size),
        "snr_route_mode": snr_route_mode,
        "snr_route_max_gain": float(snr_route_max_gain),
        "snr_route_min_coherence": float(snr_route_min_coherence),
        "snr_route_coherence_power": float(snr_route_coherence_power),
        "triggered_total": (
            trigger_state.get("used") if trigger_state is not None else None
        ),
        "triggered_step": (
            trigger_state.get("step") if trigger_state is not None else None
        ),
        "triggered_score": (
            trigger_state.get("score") if trigger_state is not None else None
        ),
        "triggered_direction": (
            trigger_state.get("direction") if trigger_state is not None else None
        ),
        "triggered_gate": (
            trigger_state.get("gate") if trigger_state is not None else None
        ),
        "preserve_dc": bool(preserve_dc),
        "preserve_residual_energy": bool(preserve_residual_energy),
        "gamma_pool": gamma_pool,
        "steps": step_diagnostics,
    }
