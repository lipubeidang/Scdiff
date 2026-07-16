#!/usr/bin/env python
"""Paired, inference-only baseline vs. SSSC evaluation for NsDiff.

The evaluator deliberately does not call ``NsDiffForecast.run`` and never
constructs an optimizer.  It restores one explicit checkpoint directory and
evaluates the baseline and requested patch-STC variants with identical test
data and identical Python/NumPy/CPU/CUDA RNG snapshots.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
import datetime as dt
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Dict, Iterable, Iterator, List, Mapping, MutableMapping, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import numpy as np
    import torch
except ModuleNotFoundError as exc:  # Keep --help and the error message useful.
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    _RUNTIME_IMPORT_ERROR: Optional[ModuleNotFoundError] = exc
else:
    _RUNTIME_IMPORT_ERROR = None


class EvaluationError(RuntimeError):
    """A user-actionable paired-evaluation configuration/runtime error."""


CORE_COMPONENT_FILES = {
    "model": "model.pth",
    "cond_pred_model": "cond_pred_model.pth",
    "cond_pred_model_g": "cond_pred_model_g.pth",
}
OPTIONAL_COMPONENT_FILES = {
    "terminal_adapter": "terminal_adapter.pth",
    "prior_terminal_bridge": "prior_terminal_bridge.pth",
    "mean_corrector": "mean_corrector.pth",
}

# Any of these can select a different reverse kernel for the baseline and then
# be pre-empted by patch-STC.  Rejecting them preserves a one-switch ablation.
CONFLICTING_SAMPLER_FLAGS = (
    "use_ns_correction",
    "use_fcp_lf",
    "use_ncc",
    "use_eps_amp",
    "use_patch_nsc",
    "use_continuous_time_alignment",
    "use_rollout_crps_adapter",
    "use_rclr_v1",
    "use_marginal_consistency",
    "use_trajectory_alignment",
    "use_lowfreq_corrector",
    "use_temporal_eps_correction",
)

LOWER_IS_BETTER = {
    "crps",
    "crps_sum",
    "mse",
    "mae",
    "rmse",
    "qice",
}

PRIDGE_KEYS = (
    "use_prior_bridge",
    "prior_bridge_mode",
    "prior_bridge_weight",
    "prior_bridge_min_eta",
    "prior_bridge_samples",
    "prior_bridge_detach_prior",
    "prior_bridge_analytic_init",
    "prior_bridge_analytic_strength",
    "prior_bridge_use_context",
    "prior_bridge_hidden_dim",
    "prior_bridge_residual_gate_init",
    "prior_bridge_lr",
    "prior_bridge_grad_clip",
    "prior_bridge_max_normalized_delta",
    "use_terminal_adapter",
    "terminal_start_scale",
)

SSSC_KEYS = (
    "use_patch_stc",
    "patch_stc_mode",
    "patch_stc_strategy",
    "patch_stc_differential_reference",
    "patch_stc_band_layout",
    "patch_stc_patch_len",
    "patch_stc_n_bands",
    "patch_stc_spectral_strength",
    "patch_stc_high_frequency_ratio",
    "patch_stc_mean_strength",
    "patch_stc_gamma_min",
    "patch_stc_gamma_max",
    "patch_stc_time_min",
    "patch_stc_time_max",
    "patch_stc_time_power",
    "patch_stc_time_adaptive",
    "patch_stc_time_normalize",
    "patch_stc_var_beta",
    "patch_stc_var_min",
    "patch_stc_variance_adaptive",
    "patch_stc_variance_normalize",
    "patch_stc_snr_trigger_mode",
    "patch_stc_snr_pool",
    "patch_stc_snr_bias_threshold",
    "patch_stc_snr_bias_scale",
    "patch_stc_snr_trigger_sidedness",
    "patch_stc_snr_route_mode",
    "patch_stc_snr_route_max_gain",
    "patch_stc_snr_route_min_coherence",
    "patch_stc_snr_route_coherence_power",
    "patch_stc_var_ratio_cap",
    "patch_stc_mean_max_ratio",
    "patch_stc_energy_norm",
    "patch_stc_center_mode",
    "patch_stc_preserve_dc",
    "patch_stc_preserve_residual_energy",
    "patch_stc_gamma_pool",
    "patch_stc_gamma_log_deadband",
    "patch_stc_gamma_confidence_prior",
    "patch_stc_gamma_confidence_z",
    "patch_stc_output_spread_rho",
    "patch_stc_output_anchor_lambda",
    "patch_stc_distributional_anchor_lambda",
    "patch_stc_output_calibration_path",
    "patch_stc_effective_output_anchor_lambda",
)

# Reported by the evaluator, but computed from the selected mode and anchor
# controls.  A frozen preset must never be able to inject this derived value.
DERIVED_SSSC_KEYS = frozenset({"patch_stc_effective_output_anchor_lambda"})
SETTABLE_SSSC_KEYS = frozenset(SSSC_KEYS) - DERIVED_SSSC_KEYS
SNR_POOL_CHOICES = ("trajectory", "case")
SNR_ROUTE_CHOICES = (
    "legacy",
    "case_mean",
    "case_centered",
    "case_closed_loop",
    "case_budgeted",
    "case_kernel",
)


def _normalize_snr_pool(value: Any) -> str:
    """Return the canonical SNR pooling layout used by every paired variant."""

    normalized = str(value).strip().lower()
    if normalized not in SNR_POOL_CHOICES:
        raise EvaluationError(
            "patch_stc_snr_pool must be 'trajectory' or 'case'; "
            f"got {value!r}"
        )
    return normalized


def _require_runtime() -> None:
    if _RUNTIME_IMPORT_ERROR is not None:
        missing = _RUNTIME_IMPORT_ERROR.name or str(_RUNTIME_IMPORT_ERROR)
        raise EvaluationError(
            f"missing Python dependency {missing!r}. Activate the project runtime "
            "(default: my_fram) and install the repository requirements. This "
            "evaluation command never installs dependencies itself."
        )


def _import_forecast_class():
    _require_runtime()
    try:
        from src.experiments.NsDiff import NsDiffForecast
    except ModuleNotFoundError as exc:
        missing = exc.name or str(exc)
        raise EvaluationError(
            f"cannot import NsDiffForecast because dependency {missing!r} is "
            "missing. Activate the project runtime (default: my_fram) and install "
            "the repository requirements; no training was started."
        ) from exc
    except Exception as exc:
        raise EvaluationError(
            "failed to import src.experiments.NsDiff.NsDiffForecast: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    return NsDiffForecast


def load_run_config(ckpt_dir: Path, args_json: Optional[Path] = None) -> Dict[str, Any]:
    """Load the training configuration associated with an explicit run folder."""

    path = (args_json or (ckpt_dir / "args.json")).expanduser().resolve()
    if not path.is_file():
        raise EvaluationError(
            f"training configuration not found: {path}. Pass --args-json when "
            "args.json is stored outside --ckpt-dir."
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"invalid JSON in {path}: {exc}") from exc
    except OSError as exc:
        raise EvaluationError(f"cannot read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise EvaluationError(f"{path} must contain a JSON object")
    raw["_paired_eval_args_json"] = str(path)
    return raw


def load_sssc_preset(path: Path) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Load and validate one frozen, SSSC-only JSON preset.

    Presets may either be a direct SSSC configuration mapping or a manifest
    whose top-level ``config`` member contains that mapping.  The file hash is
    over the exact bytes on disk so the report identifies the exact artifact
    used for evaluation.
    """

    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise EvaluationError(f"SSSC preset not found: {resolved}")
    try:
        payload_bytes = resolved.read_bytes()
        raw = json.loads(payload_bytes.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise EvaluationError(f"SSSC preset is not UTF-8: {resolved}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"invalid JSON in SSSC preset {resolved}: {exc}") from exc
    except OSError as exc:
        raise EvaluationError(f"cannot read SSSC preset {resolved}: {exc}") from exc
    if not isinstance(raw, dict):
        raise EvaluationError(f"SSSC preset {resolved} must contain a JSON object")

    if "config" in raw:
        config = raw["config"]
        if not isinstance(config, dict):
            raise EvaluationError(
                f"SSSC preset manifest {resolved} must contain an object at 'config'"
            )
        # Do not silently ignore controls accidentally placed beside the
        # manifest's config object. Ordinary provenance metadata is permitted.
        misplaced = (set(raw) - {"config"}) & (
            set(SSSC_KEYS) | set(PRIDGE_KEYS)
        )
        if misplaced:
            raise EvaluationError(
                "SSSC preset manifest has controls outside 'config': "
                + ", ".join(sorted(misplaced))
            )
    else:
        config = raw

    keys = set(config)
    pridge_keys = sorted(keys & set(PRIDGE_KEYS))
    derived_keys = sorted(keys & DERIVED_SSSC_KEYS)
    unknown_keys = sorted(keys - SETTABLE_SSSC_KEYS - set(PRIDGE_KEYS))
    errors: List[str] = []
    if pridge_keys:
        errors.append("PRIDGE keys are forbidden: " + ", ".join(pridge_keys))
    if derived_keys:
        errors.append("derived SSSC keys are forbidden: " + ", ".join(derived_keys))
    if unknown_keys:
        errors.append("unknown keys: " + ", ".join(unknown_keys))
    if errors:
        raise EvaluationError("invalid SSSC preset: " + "; ".join(errors))
    if config.get("use_patch_stc") != 1:
        raise EvaluationError(
            "invalid SSSC preset: use_patch_stc must be 1 so the preset "
            "describes an enabled SSSC variant"
        )

    config = dict(config)
    if "patch_stc_snr_pool" in config:
        config["patch_stc_snr_pool"] = _normalize_snr_pool(
            config["patch_stc_snr_pool"]
        )

    return config, {
        "resolved_path": str(resolved),
        "sha256": hashlib.sha256(payload_bytes).hexdigest(),
    }


def merge_sssc_preset(
    base_config: Mapping[str, Any], preset_config: Mapping[str, Any]
) -> Dict[str, Any]:
    """Apply preset values over args.json; CLI variant overrides are later."""

    merged = dict(base_config)
    merged.update(preset_config)
    return merged


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "off", "none", "no"}
    return bool(value)


def validate_pridge_upstream_request(
    config: Mapping[str, Any],
    *,
    strict_spectral: bool,
    allow_pridge_upstream: bool,
) -> None:
    """Validate the explicit strict-SSSC-over-frozen-PRIDGE composition mode."""

    if not allow_pridge_upstream:
        return
    if not strict_spectral:
        raise EvaluationError(
            "--allow-pridge-upstream is only meaningful together with "
            "--strict-spectral"
        )
    bridge_mode = str(config.get("prior_bridge_mode", "none")).strip().lower()
    bridge_active = (
        _truthy(config.get("use_prior_bridge", False))
        and float(config.get("prior_bridge_weight", 0.0) or 0.0) > 0.0
        and bridge_mode in {"terminal", "distributional", "dist"}
    )
    if not bridge_active:
        raise EvaluationError(
            "--allow-pridge-upstream requires an active frozen PRIDGE checkpoint "
            "(use_prior_bridge=True, terminal/distributional mode, and "
            "prior_bridge_weight>0)"
        )


def validate_paired_config(
    config: Mapping[str, Any],
    *,
    allow_conflicting_samplers: bool = False,
    allow_oracle_prior: bool = False,
) -> List[str]:
    """Validate that enabling SSSC will actually be an isolated ablation."""

    warnings: List[str] = []
    if _truthy(config.get("use_sigma_y0", True)):
        raise EvaluationError(
            "SSSC patch-STC is only wired to the gx-only sampler. The checkpoint "
            "configuration has use_sigma_y0=True, so SSSC would be silently "
            "inactive. Use a checkpoint trained with use_sigma_y0=False."
        )

    conflicts = [name for name in CONFLICTING_SAMPLER_FLAGS if _truthy(config.get(name, False))]
    if conflicts and not allow_conflicting_samplers:
        raise EvaluationError(
            "the checkpoint args enable reverse-kernel corrections that prevent a "
            "one-switch SSSC ablation: "
            + ", ".join(conflicts)
            + ". Disable them in the source run or pass --allow-conflicting-samplers "
            "and interpret the result as a non-isolated comparison."
        )
    if conflicts:
        warnings.append("non-isolated sampler flags enabled: " + ", ".join(conflicts))

    oracle_mode = str(config.get("oracle_prior", "none")).strip().lower()
    if oracle_mode not in {"", "none", "off", "false", "0"}:
        if not allow_oracle_prior:
            raise EvaluationError(
                f"oracle_prior={oracle_mode!r} uses future labels and is not a "
                "valid forecast. Pass --allow-oracle-prior only for diagnostics."
            )
        warnings.append(f"diagnostic oracle prior enabled: {oracle_mode}")

    if str(config.get("patch_stc_energy_norm", "legacy")).strip().lower() == "legacy":
        warnings.append(
            "patch_stc_energy_norm='legacy' selected for args.json compatibility; "
            "new experiments should also report an explicit weighted_bin ablation"
        )
    return warnings


@dataclass(frozen=True)
class Variant:
    name: str
    overrides: Mapping[str, Any]


def make_variants(
    modes: Sequence[str],
    *,
    spectral_strength: Optional[float] = None,
    mean_strength: Optional[float] = None,
    n_bands: Optional[int] = None,
    patch_len: Optional[int] = None,
    energy_norm: Optional[str] = None,
    center_mode: Optional[str] = None,
    output_spread_rho: Optional[float] = None,
    output_anchor_lambda: Optional[float] = None,
    distributional_anchor_lambda: Optional[float] = None,
    output_calibration_path: Optional[str] = None,
    gamma_pool: Optional[str] = None,
    gamma_log_deadband: Optional[float] = None,
    gamma_confidence_prior: Optional[float] = None,
    gamma_confidence_z: Optional[float] = None,
    preserve_dc: Optional[bool] = None,
    preserve_residual_energy: Optional[bool] = None,
    spectral_strategy: Optional[str] = None,
    band_layout: Optional[str] = None,
    time_min: Optional[float] = None,
    time_max: Optional[float] = None,
    time_power: Optional[float] = None,
    time_adaptive: Optional[bool] = None,
    var_beta: Optional[float] = None,
    var_min: Optional[float] = None,
    variance_adaptive: Optional[bool] = None,
    strict_spectral: bool = False,
    allow_pridge_upstream: bool = False,
    differential_reference: Optional[str] = None,
    high_frequency_ratio: Optional[float] = None,
    variance_normalize: Optional[bool] = None,
    time_normalize: Optional[bool] = None,
    snr_trigger_mode: Optional[str] = None,
    snr_pool: Optional[str] = None,
    snr_bias_threshold: Optional[float] = None,
    snr_bias_scale: Optional[float] = None,
    snr_trigger_sidedness: Optional[str] = None,
    snr_route_mode: Optional[str] = None,
    snr_route_max_gain: Optional[float] = None,
    snr_route_min_coherence: Optional[float] = None,
    snr_route_coherence_power: Optional[float] = None,
    var_ratio_cap: Optional[float] = None,
) -> List[Variant]:
    if snr_pool is not None:
        snr_pool = _normalize_snr_pool(snr_pool)
    variants = [Variant("baseline", {"use_patch_stc": 0})]
    for raw_mode in modes:
        mode = raw_mode.strip().lower()
        if mode not in {"spectral", "both"}:
            raise EvaluationError(
                f"unsupported SSSC mode {raw_mode!r}; expected spectral or both"
            )
        if strict_spectral and mode != "spectral":
            raise EvaluationError("strict SSSC evaluation only permits spectral mode")
        overrides: Dict[str, Any] = {
            "use_patch_stc": 1,
            "patch_stc_mode": mode,
        }
        if mode == "spectral":
            # This makes the reported effective config unambiguous even though
            # the mean correction is ignored by the spectral branch.
            overrides["patch_stc_mean_strength"] = 0.0
        if spectral_strength is not None:
            overrides["patch_stc_spectral_strength"] = spectral_strength
        if mean_strength is not None and mode == "both":
            overrides["patch_stc_mean_strength"] = mean_strength
        if n_bands is not None:
            overrides["patch_stc_n_bands"] = n_bands
        if patch_len is not None:
            overrides["patch_stc_patch_len"] = patch_len
        if energy_norm is not None:
            overrides["patch_stc_energy_norm"] = energy_norm
        if center_mode is not None:
            overrides["patch_stc_center_mode"] = center_mode
        if output_spread_rho is not None:
            overrides["patch_stc_output_spread_rho"] = output_spread_rho
        if output_anchor_lambda is not None:
            overrides["patch_stc_output_anchor_lambda"] = output_anchor_lambda
        if distributional_anchor_lambda is not None:
            overrides["patch_stc_distributional_anchor_lambda"] = (
                distributional_anchor_lambda
            )
        if output_calibration_path is not None:
            overrides["patch_stc_output_calibration_path"] = output_calibration_path
        if gamma_pool is not None:
            overrides["patch_stc_gamma_pool"] = gamma_pool
        if gamma_log_deadband is not None:
            overrides["patch_stc_gamma_log_deadband"] = gamma_log_deadband
        if gamma_confidence_prior is not None:
            overrides["patch_stc_gamma_confidence_prior"] = gamma_confidence_prior
        if gamma_confidence_z is not None:
            overrides["patch_stc_gamma_confidence_z"] = gamma_confidence_z
        if preserve_dc is not None:
            overrides["patch_stc_preserve_dc"] = preserve_dc
        if preserve_residual_energy is not None:
            overrides["patch_stc_preserve_residual_energy"] = preserve_residual_energy
        if spectral_strategy is not None:
            overrides["patch_stc_strategy"] = spectral_strategy
        if differential_reference is not None:
            overrides["patch_stc_differential_reference"] = differential_reference
        if high_frequency_ratio is not None:
            overrides["patch_stc_high_frequency_ratio"] = high_frequency_ratio
        if band_layout is not None:
            overrides["patch_stc_band_layout"] = band_layout
        if time_min is not None:
            overrides["patch_stc_time_min"] = time_min
        if time_max is not None:
            overrides["patch_stc_time_max"] = time_max
        if time_power is not None:
            overrides["patch_stc_time_power"] = time_power
        if time_adaptive is not None:
            overrides["patch_stc_time_adaptive"] = time_adaptive
        if time_normalize is not None:
            overrides["patch_stc_time_normalize"] = time_normalize
        if var_beta is not None:
            overrides["patch_stc_var_beta"] = var_beta
        if var_min is not None:
            overrides["patch_stc_var_min"] = var_min
        if variance_adaptive is not None:
            overrides["patch_stc_variance_adaptive"] = variance_adaptive
        if variance_normalize is not None:
            overrides["patch_stc_variance_normalize"] = variance_normalize
        if snr_trigger_mode is not None:
            overrides["patch_stc_snr_trigger_mode"] = snr_trigger_mode
        if snr_pool is not None:
            overrides["patch_stc_snr_pool"] = snr_pool
        if snr_bias_threshold is not None:
            overrides["patch_stc_snr_bias_threshold"] = snr_bias_threshold
        if snr_bias_scale is not None:
            overrides["patch_stc_snr_bias_scale"] = snr_bias_scale
        if snr_trigger_sidedness is not None:
            overrides["patch_stc_snr_trigger_sidedness"] = snr_trigger_sidedness
        if snr_route_mode is not None:
            overrides["patch_stc_snr_route_mode"] = snr_route_mode
        if snr_route_max_gain is not None:
            overrides["patch_stc_snr_route_max_gain"] = snr_route_max_gain
        if snr_route_min_coherence is not None:
            overrides["patch_stc_snr_route_min_coherence"] = (
                snr_route_min_coherence
            )
        if snr_route_coherence_power is not None:
            overrides["patch_stc_snr_route_coherence_power"] = (
                snr_route_coherence_power
            )
        if var_ratio_cap is not None:
            overrides["patch_stc_var_ratio_cap"] = var_ratio_cap
        if strict_spectral:
            strict_overrides = {
                "patch_stc_mode": "spectral",
                "patch_stc_mean_strength": 0.0,
                "patch_stc_output_spread_rho": 1.0,
                "patch_stc_output_anchor_lambda": 0.0,
                "patch_stc_distributional_anchor_lambda": 0.0,
                "patch_stc_output_calibration_path": "",
                "use_terminal_adapter": 0,
                "output_recenter_strength": 0.0,
                "use_ensemble_spread_calibration": 0,
                "oracle_prior": "none",
            }
            if not allow_pridge_upstream:
                strict_overrides.update(
                    {
                        "use_prior_bridge": False,
                        "prior_bridge_weight": 0.0,
                    }
                )
            overrides.update(strict_overrides)
        variants.append(Variant(f"sssc-{mode}", overrides))
    return variants


def _effective_config(
    base: Mapping[str, Any],
    variant: Variant,
    *,
    device: str,
    num_worker: int,
    batch_size: Optional[int],
) -> Dict[str, Any]:
    config = {key: value for key, value in base.items() if not key.startswith("_paired_eval_")}
    config.update(variant.overrides)
    config["device"] = device
    config["num_worker"] = num_worker
    if batch_size is not None:
        config["batch_size"] = batch_size
    # All f/g/model weights are explicitly restored below. Avoid an unrelated
    # pretrain-file lookup during model construction.
    config["load_pretrain"] = False
    config["no_resume"] = False
    patch_mode = str(config.get("patch_stc_mode", "both")).strip().lower()
    effective_anchor = 0.0
    if patch_mode in {"mean", "both"}:
        effective_anchor = float(config.get("patch_stc_output_anchor_lambda", 0.0))
        bridge_mode = str(config.get("prior_bridge_mode", "none")).strip().lower()
        bridge_active = _truthy(config.get("use_prior_bridge", False)) and float(
            config.get("prior_bridge_weight", 0.0)
        ) > 0.0
        if bridge_active and bridge_mode in {"distributional", "dist"}:
            effective_anchor = float(
                config.get(
                    "patch_stc_distributional_anchor_lambda", effective_anchor
                )
            )
    config["patch_stc_effective_output_anchor_lambda"] = effective_anchor
    return config


def _filter_constructor_config(config: Mapping[str, Any], forecast_class: Any) -> Dict[str, Any]:
    accepted = {field.name for field in fields(forecast_class)}
    return {key: value for key, value in config.items() if key in accepted}


def _torch_load(path: Path, device: str) -> Any:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # Compatibility with older torch releases.
        return torch.load(path, map_location=device)
    except Exception as exc:
        raise EvaluationError(f"failed to load checkpoint {path}: {exc}") from exc


def _is_state_dict(value: Any) -> bool:
    return isinstance(value, Mapping) and bool(value) and all(
        isinstance(key, str) for key in value.keys()
    )


def _extract_component_state(payload: Any, component: str, path: Path) -> Mapping[str, Any]:
    if isinstance(payload, Mapping) and component in payload and _is_state_dict(payload[component]):
        return payload[component]
    if path.name == "run_checkpoint.pth":
        raise EvaluationError(
            f"{path} has no state_dict for enabled component {component!r}"
        )
    if _is_state_dict(payload):
        return payload
    raise EvaluationError(
        f"{path} does not contain a state_dict for component {component!r}"
    )


def locate_checkpoint_files(ckpt_dir: Path) -> Dict[str, Path]:
    """Return the exact files that will supply each model component."""

    ckpt_dir = ckpt_dir.expanduser().resolve()
    if not ckpt_dir.is_dir():
        raise EvaluationError(f"checkpoint directory not found: {ckpt_dir}")

    files: Dict[str, Path] = {}
    separate_core = {name: ckpt_dir / filename for name, filename in CORE_COMPONENT_FILES.items()}
    present_core = {name: path.is_file() for name, path in separate_core.items()}
    use_separate_best = all(present_core.values())
    if use_separate_best:
        files.update(separate_core)
    else:
        if any(present_core.values()):
            present = [name for name, exists in present_core.items() if exists]
            missing = [name for name, exists in present_core.items() if not exists]
            raise EvaluationError(
                "checkpoint has a partial best-model set; refusing to mix or "
                f"silently fall back to the last epoch. Present={present}, missing={missing}"
            )
        run_checkpoint = ckpt_dir / "run_checkpoint.pth"
        if not run_checkpoint.is_file():
            missing = [str(path) for path in separate_core.values() if not path.is_file()]
            raise EvaluationError(
                "checkpoint is incomplete. Missing separate best-model files "
                f"{missing}, and fallback {run_checkpoint} does not exist."
            )
        files.update({name: run_checkpoint for name in CORE_COMPONENT_FILES})

    for name, filename in OPTIONAL_COMPONENT_FILES.items():
        path = ckpt_dir / filename
        if use_separate_best and path.is_file():
            files[name] = path
        elif not use_separate_best:
            files[name] = ckpt_dir / "run_checkpoint.pth"
    return files


def load_checkpoint_into_experiment(
    experiment: Any,
    ckpt_dir: Path,
    component_files: Mapping[str, Path],
) -> List[str]:
    """Strictly restore every component present in the constructed experiment."""

    cache: Dict[Path, Any] = {}
    loaded: List[str] = []
    for component in tuple(CORE_COMPONENT_FILES) + tuple(OPTIONAL_COMPONENT_FILES):
        module = getattr(experiment, component, None)
        if module is None:
            continue
        path = component_files.get(component)
        if path is None:
            raise EvaluationError(
                f"checkpoint {ckpt_dir} has no weights for enabled component "
                f"{component!r}; refusing to evaluate an initialized-but-untrained module"
            )
        if path not in cache:
            cache[path] = _torch_load(path, experiment.device)
        state = _extract_component_state(cache[path], component, path)
        try:
            module.load_state_dict(state, strict=True)
        except Exception as exc:
            raise EvaluationError(
                f"state_dict mismatch for {component!r} from {path}: {exc}"
            ) from exc
        loaded.append(component)
    return loaded


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_manifest(
    ckpt_dir: Path,
    component_files: Mapping[str, Path],
    *,
    hash_files: bool,
) -> Dict[str, Any]:
    unique_files = sorted(set(component_files.values()), key=lambda path: str(path))
    entries = []
    for path in unique_files:
        stat = path.stat()
        entry: Dict[str, Any] = {
            "path": str(path.resolve()),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        if hash_files:
            entry["sha256"] = _sha256(path)
        entries.append(entry)
    identity_input = json.dumps(entries, sort_keys=True, separators=(",", ":"))
    return {
        "directory": str(ckpt_dir.resolve()),
        "components": {name: str(path.resolve()) for name, path in component_files.items()},
        "files": entries,
        "manifest_id": hashlib.sha256(identity_input.encode("utf-8")).hexdigest(),
        "content_hashed": hash_files,
    }


@dataclass
class RNGSnapshot:
    python_state: object
    numpy_state: tuple
    torch_cpu_state: Any
    torch_cuda_states: Optional[List[Any]]


def capture_rng_snapshot(*, include_cuda: bool) -> RNGSnapshot:
    _require_runtime()
    cuda_states = None
    if include_cuda and torch.cuda.is_available():
        cuda_states = [state.clone() for state in torch.cuda.get_rng_state_all()]
    return RNGSnapshot(
        python_state=random.getstate(),
        numpy_state=np.random.get_state(),
        torch_cpu_state=torch.random.get_rng_state().clone(),
        torch_cuda_states=cuda_states,
    )


def restore_rng_snapshot(snapshot: RNGSnapshot) -> None:
    random.setstate(snapshot.python_state)
    np.random.set_state(snapshot.numpy_state)
    torch.random.set_rng_state(snapshot.torch_cpu_state.clone())
    if snapshot.torch_cuda_states is not None:
        if not torch.cuda.is_available():
            raise EvaluationError("CUDA RNG snapshot cannot be restored because CUDA is unavailable")
        torch.cuda.set_rng_state_all([state.clone() for state in snapshot.torch_cuda_states])


def make_seed_snapshot(seed: int, *, include_cuda: bool) -> RNGSnapshot:
    """Create an RNG state independent of training/initialization RNG history."""

    previous = capture_rng_snapshot(include_cuda=include_cuda)
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if include_cuda and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        return capture_rng_snapshot(include_cuda=include_cuda)
    finally:
        restore_rng_snapshot(previous)


@contextmanager
def restored_rng(snapshot: RNGSnapshot, *, include_cuda: bool) -> Iterator[None]:
    """Run one variant from a snapshot, then restore the caller's RNG state."""

    previous = capture_rng_snapshot(include_cuda=include_cuda)
    restore_rng_snapshot(snapshot)
    try:
        yield
    finally:
        restore_rng_snapshot(previous)


@contextmanager
def _repo_working_directory() -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(REPO_ROOT)
    try:
        yield
    finally:
        os.chdir(previous)


def build_experiment(
    base_config: Mapping[str, Any],
    variant: Variant,
    ckpt_dir: Path,
    component_files: Mapping[str, Path],
    *,
    device: str,
    num_worker: int,
    batch_size: Optional[int],
    fast_test: bool,
    fast_val: bool = True,
) -> Tuple[Any, Dict[str, Any], List[str]]:
    forecast_class = _import_forecast_class()
    effective = _effective_config(
        base_config,
        variant,
        device=device,
        num_worker=num_worker,
        batch_size=batch_size,
    )
    constructor_config = _filter_constructor_config(effective, forecast_class)
    try:
        experiment = forecast_class(**constructor_config)
        # Include dataclass defaults introduced after an older args.json was
        # written so the reported effective configuration matches the object
        # that is actually evaluated.
        effective = {**asdict(experiment), **effective}
        # Reuse the existing NsDiff data/model/metric construction without
        # _setup_run(): no optimizer, run checkpoint, early stopper, or training.
        experiment._init_data_loader(
            shuffle=False,
            fast_test=fast_test,
            fast_val=fast_val,
        )
        experiment._init_metrics()
        experiment._init_model()
        experiment.run_save_dir = str(ckpt_dir)
        loaded = load_checkpoint_into_experiment(experiment, ckpt_dir, component_files)
    except EvaluationError:
        raise
    except FileNotFoundError as exc:
        raise EvaluationError(
            f"required dataset/config file not found while constructing {variant.name}: {exc}"
        ) from exc
    except Exception as exc:
        raise EvaluationError(
            f"failed to construct {variant.name}: {type(exc).__name__}: {exc}"
        ) from exc
    return experiment, effective, loaded


def _flag_block(config: Mapping[str, Any], keys: Iterable[str]) -> Dict[str, Any]:
    return {key: config.get(key) for key in keys}


def _delta_block(metrics: Mapping[str, float], baseline: Mapping[str, float]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for name, value in metrics.items():
        if name not in baseline:
            continue
        base = baseline[name]
        absolute = value - base
        relative = None if base == 0 else 100.0 * absolute / abs(base)
        item: Dict[str, Any] = {
            "absolute": absolute,
            "relative_percent": relative,
            "lower_is_better": name in LOWER_IS_BETTER,
        }
        if name in LOWER_IS_BETTER:
            item["improvement_percent"] = None if base == 0 else 100.0 * (base - value) / abs(base)
        result[name] = item
    return result


def validate_distribution_diagnostics(
    payload: Any, *, pred_len: int
) -> Mapping[str, Any]:
    """Reject incomplete calibration diagnostics before writing an audit report."""

    if not isinstance(payload, Mapping) or payload.get("schema_version") != 1:
        raise EvaluationError("distribution diagnostics are missing or have an invalid schema")
    qice = payload.get("qice")
    picp = payload.get("picp")
    by_lead = payload.get("by_lead")
    if not isinstance(qice, Mapping) or not isinstance(picp, Mapping):
        raise EvaluationError("distribution diagnostics must contain QICE and PICP blocks")
    if int(qice.get("n_bins", -1)) != 10:
        raise EvaluationError("QICE diagnostics must contain exactly 10 rank bins")
    for key in ("bin_counts", "bin_ratios"):
        values = qice.get(key)
        if not isinstance(values, list) or len(values) != 10:
            raise EvaluationError(f"QICE diagnostics {key} must contain 10 values")
    qice_leads = qice.get("per_lead")
    picp_leads = picp.get("per_lead")
    if not isinstance(qice_leads, list) or len(qice_leads) != int(pred_len):
        raise EvaluationError("QICE per-lead diagnostics do not match pred_len")
    if not isinstance(picp_leads, list) or len(picp_leads) != int(pred_len):
        raise EvaluationError("PICP per-lead diagnostics do not match pred_len")
    if not isinstance(by_lead, list) or len(by_lead) != int(pred_len):
        raise EvaluationError("combined per-lead diagnostics do not match pred_len")
    for index, row in enumerate(by_lead):
        if not isinstance(row, Mapping):
            raise EvaluationError("combined per-lead diagnostics rows must be mappings")
        if row.get("lead_index") != index or row.get("horizon_step") != index + 1:
            raise EvaluationError("combined per-lead diagnostics have inconsistent lead indices")
        for key in ("qice", "picp", "interval_width", "ensemble_std"):
            value = row.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise EvaluationError(
                    f"combined per-lead diagnostic {key!r} must be finite"
                )
    return payload


def _subsample_loader(
    loader: Any,
    *,
    stride: int = 1,
    offset: int = 0,
    limit: Optional[int] = None,
) -> Any:
    """Return an ordered deterministic subset of a validation/test loader."""

    stride = int(stride)
    offset = int(offset)
    if stride < 1:
        raise EvaluationError("origin stride must be positive")
    if offset < 0:
        raise EvaluationError("origin offset must be non-negative")
    if limit is not None and int(limit) < 1:
        raise EvaluationError("origin limit must be positive when provided")
    if stride == 1 and offset == 0 and limit is None:
        return loader

    from torch.utils.data import DataLoader, Subset

    indices = list(range(offset, len(loader.dataset), stride))
    if limit is not None:
        indices = indices[: int(limit)]
    if not indices:
        raise EvaluationError("origin subset is empty")
    dataset = Subset(loader.dataset, indices)
    return DataLoader(
        dataset,
        batch_size=loader.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=loader.collate_fn,
        pin_memory=bool(getattr(loader, "pin_memory", False)),
        drop_last=False,
    )


def evaluate_variants(
    base_config: Mapping[str, Any],
    variants: Sequence[Variant],
    eval_seeds: Sequence[int],
    ckpt_dir: Path,
    component_files: Mapping[str, Path],
    checkpoint_info: Mapping[str, Any],
    *,
    checkpoint_training_seed: Optional[int],
    device: str,
    num_worker: int,
    batch_size: Optional[int],
    fast_test: bool,
    split: str = "test",
    fast_val: bool = True,
    origin_stride: int = 1,
    origin_offset: int = 0,
    origin_limit: Optional[int] = None,
    external_target_start: int = 14400,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    _require_runtime()
    split = str(split).strip().lower()
    if split not in {"test", "val", "external"}:
        raise EvaluationError(
            f"split must be 'test', 'val', or 'external'; got {split!r}"
        )
    if split == "external" and (int(origin_offset) != 0 or origin_limit is not None):
        raise EvaluationError(
            "external split does not accept origin_offset/origin_limit; use "
            "external_target_start and origin_stride so absolute target metadata "
            "remains auditable"
        )
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise EvaluationError(f"device={device!r} requested, but torch.cuda.is_available() is False")
    include_cuda = device.startswith("cuda")
    snapshots = {
        int(seed): make_seed_snapshot(int(seed), include_cuda=include_cuda)
        for seed in eval_seeds
    }
    raw_results: Dict[str, Dict[int, Dict[str, float]]] = {}
    distribution_diagnostics: Dict[str, Dict[int, Any]] = {}
    runtime_results: Dict[str, Dict[int, Any]] = {}
    effective_by_variant: Dict[str, Dict[str, Any]] = {}
    loaded_by_variant: Dict[str, List[str]] = {}
    evaluated_windows_by_variant: Dict[str, int] = {}
    elapsed_by_variant_seed: Dict[Tuple[str, int], float] = {}
    data_metadata_by_variant: Dict[str, Optional[Dict[str, Any]]] = {}

    with _repo_working_directory():
        for variant in variants:
            experiment, effective, loaded = build_experiment(
                base_config,
                variant,
                ckpt_dir,
                component_files,
                device=device,
                num_worker=num_worker,
                batch_size=batch_size,
                fast_test=fast_test,
                fast_val=fast_val,
            )
            effective_by_variant[variant.name] = effective
            loaded_by_variant[variant.name] = loaded
            raw_results[variant.name] = {}
            distribution_diagnostics[variant.name] = {}
            runtime_results[variant.name] = {}
            try:
                for seed in eval_seeds:
                    started = time.perf_counter()
                    if hasattr(experiment, "_patch_stc_runtime_accumulator"):
                        delattr(experiment, "_patch_stc_runtime_accumulator")
                    # This restoration happens immediately before every full
                    # evaluation pass. It is independent of the checkpoint's
                    # saved training-epoch RNG and model-construction draws.
                    with restored_rng(snapshots[int(seed)], include_cuda=include_cuda):
                        if split == "external":
                            from tools.sssc_external_holdout import (
                                build_etth_external_loader,
                            )

                            loader, data_metadata = build_etth_external_loader(
                                experiment,
                                target_start=int(external_target_start),
                                batch_size=batch_size,
                                stride=int(origin_stride),
                            )
                        else:
                            data_metadata = None
                            loader = (
                                experiment.val_loader
                                if split == "val"
                                else experiment.test_loader
                            )
                            loader = _subsample_loader(
                                loader,
                                stride=origin_stride,
                                offset=origin_offset,
                                limit=origin_limit,
                            )
                        previous_metadata = data_metadata_by_variant.get(variant.name)
                        if (
                            previous_metadata is not None
                            and previous_metadata != data_metadata
                        ):
                            raise EvaluationError(
                                "evaluation data metadata changed across paired seeds"
                            )
                        data_metadata_by_variant[variant.name] = data_metadata
                        evaluated_windows_by_variant[variant.name] = len(loader.dataset)
                        metrics = experiment._evaluate(loader)
                        distribution_diagnostics[variant.name][int(seed)] = dict(
                            validate_distribution_diagnostics(
                                getattr(
                                    experiment,
                                    "_last_distribution_diagnostics",
                                    None,
                                ),
                                pred_len=int(effective.get("pred_len")),
                            )
                        )
                    runtime_summary = None
                    if hasattr(experiment, "patch_stc_runtime_summary"):
                        runtime_summary = experiment.patch_stc_runtime_summary()
                    runtime_results[variant.name][int(seed)] = runtime_summary
                    elapsed_by_variant_seed[(variant.name, int(seed))] = time.perf_counter() - started
                    raw_results[variant.name][int(seed)] = {
                        key: float(value) for key, value in metrics.items()
                    }
            finally:
                del experiment
                gc.collect()
                if include_cuda:
                    torch.cuda.empty_cache()

    records: List[Dict[str, Any]] = []
    for seed in eval_seeds:
        baseline = raw_results["baseline"][int(seed)]
        for variant in variants:
            effective = effective_by_variant[variant.name]
            metrics = raw_results[variant.name][int(seed)]
            records.append(
                {
                    "eval_seed": int(seed),
                    "checkpoint_training_seed": checkpoint_training_seed,
                    "variant": variant.name,
                    "checkpoint_manifest_id": checkpoint_info["manifest_id"],
                    "same_checkpoint_as_baseline": True,
                    "split": split,
                    "evaluated_windows": evaluated_windows_by_variant[variant.name],
                    "data_metadata": data_metadata_by_variant.get(variant.name),
                    "rng_protocol": "restored-identical-python-numpy-cpu-cuda-snapshot",
                    "loaded_components": loaded_by_variant[variant.name],
                    "pridge": _flag_block(effective, PRIDGE_KEYS),
                    "sssc": _flag_block(effective, SSSC_KEYS),
                    "shared_model": {
                        "model_type": effective.get("model_type"),
                        "dataset_type": effective.get("dataset_type"),
                        "windows": effective.get("windows"),
                        "pred_len": effective.get("pred_len"),
                        "diffusion_steps": effective.get("diffusion_steps"),
                        "beta_schedule": effective.get("beta_schedule"),
                        "use_sigma_y0": effective.get("use_sigma_y0"),
                    },
                    "metrics": metrics,
                    "distribution_diagnostics": distribution_diagnostics[
                        variant.name
                    ][int(seed)],
                    "sssc_runtime": runtime_results[variant.name][int(seed)],
                    "delta_vs_baseline": _delta_block(metrics, baseline),
                    "elapsed_seconds": elapsed_by_variant_seed[(variant.name, int(seed))],
                }
            )
    return records, effective_by_variant


def summarize_records(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for record in records:
        grouped.setdefault(str(record["variant"]), []).append(record)
    summaries: List[Dict[str, Any]] = []
    for variant, rows in grouped.items():
        metric_names = sorted(
            set.intersection(*(set(row["metrics"].keys()) for row in rows))
        )
        metric_summary: Dict[str, Any] = {}
        improvement_summary: Dict[str, Any] = {}
        for name in metric_names:
            values = [float(row["metrics"][name]) for row in rows]
            metric_summary[name] = {
                "mean": statistics.fmean(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "n": len(values),
            }
            improvements = [
                row["delta_vs_baseline"].get(name, {}).get("improvement_percent")
                for row in rows
            ]
            improvements = [float(value) for value in improvements if value is not None]
            if improvements:
                improvement_summary[name] = {
                    "mean": statistics.fmean(improvements),
                    "std": statistics.stdev(improvements) if len(improvements) > 1 else 0.0,
                    "n": len(improvements),
                }
        summaries.append(
            {
                "variant": variant,
                "n_eval_seeds": len(rows),
                "metrics": metric_summary,
                "paired_improvement_percent_vs_baseline": improvement_summary,
            }
        )
    return summaries


def _finite_or_none(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_or_none(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_or_none(item) for item in value]
    return value


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.{digits}g}"


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Paired baseline vs SSSC evaluation",
        "",
        f"- Checkpoint: `{report['checkpoint']['directory']}`",
        f"- Checkpoint manifest: `{report['checkpoint']['manifest_id']}`",
        f"- Args: `{report['args_json']}`",
        f"- Split: `{report['evaluation'].get('split', 'test')}`",
        f"- Eval seeds: `{report['evaluation']['eval_seeds']}`",
        f"- RNG protocol: `{report['evaluation']['rng_protocol']}`",
        f"- Device: `{report['environment']['device']}`",
    ]
    warnings = report.get("warnings") or []
    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in warnings)

    lines.extend(
        [
            "",
            "## Per-seed paired metrics",
            "",
            "| Eval seed | Variant | CRPS | Δ CRPS improvement | MSE | MAE | RMSE | PICP | Seconds |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["records"]:
        metrics = row["metrics"]
        crps_delta = row["delta_vs_baseline"].get("crps", {}).get("improvement_percent")
        lines.append(
            "| {seed} | {variant} | {crps} | {delta} | {mse} | {mae} | {rmse} | {picp} | {seconds} |".format(
                seed=row["eval_seed"],
                variant=row["variant"],
                crps=_fmt(metrics.get("crps")),
                delta="—" if crps_delta is None else f"{crps_delta:+.3f}%",
                mse=_fmt(metrics.get("mse")),
                mae=_fmt(metrics.get("mae")),
                rmse=_fmt(metrics.get("rmse")),
                picp=_fmt(metrics.get("picp")),
                seconds=_fmt(row.get("elapsed_seconds"), 5),
            )
        )

    lines.extend(
        [
            "",
            "## Across-seed summary",
            "",
            "| Variant | CRPS mean ± std | CRPS paired improvement | MSE mean ± std | MAE mean ± std |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for summary in report["summary"]:
        metrics = summary["metrics"]
        improvements = summary["paired_improvement_percent_vs_baseline"]

        def mean_std(name: str) -> str:
            item = metrics.get(name)
            return "—" if not item else f"{_fmt(item['mean'])} ± {_fmt(item['std'])}"

        crps_improvement = improvements.get("crps")
        improvement_text = (
            "—"
            if not crps_improvement
            else f"{crps_improvement['mean']:+.3f}% ± {crps_improvement['std']:.3f}%"
        )
        lines.append(
            f"| {summary['variant']} | {mean_std('crps')} | {improvement_text} | "
            f"{mean_std('mse')} | {mean_std('mae')} |"
        )

    lines.extend(["", "## Effective PRIDGE and SSSC flags", ""])
    for name, config in report["effective_variant_configs"].items():
        block = {
            "pridge": _flag_block(config, PRIDGE_KEYS),
            "sssc": _flag_block(config, SSSC_KEYS),
        }
        lines.extend(
            [
                f"### {name}",
                "",
                "```json",
                json.dumps(block, ensure_ascii=False, indent=2, sort_keys=True),
                "```",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


class _StoreExplicitModes(argparse.Action):
    """Store --modes while retaining whether the user actually supplied it."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Sequence[str],
        option_string: Optional[str] = None,
    ) -> None:
        del parser, option_string
        setattr(namespace, self.dest, values)
        setattr(namespace, "_modes_explicit", True)


class _StoreExplicitSNRPool(argparse.Action):
    """Store --snr-pool while preserving preset/config precedence."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str,
        option_string: Optional[str] = None,
    ) -> None:
        del parser, option_string
        setattr(namespace, self.dest, values)
        setattr(namespace, "_snr_pool_explicit", True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate baseline and SSSC spectral/both with one explicit NsDiff "
            "checkpoint and identical RNG snapshots. Never trains."
        )
    )
    parser.add_argument("--ckpt-dir", type=Path, required=True, help="Run directory containing args.json and checkpoint files")
    parser.add_argument("--args-json", type=Path, help="Optional args.json path (default: CKPT_DIR/args.json)")
    parser.add_argument(
        "--sssc-preset",
        type=Path,
        help=(
            "Frozen SSSC JSON preset or manifest. Precedence is args.json < "
            "preset < explicit SSSC CLI flags"
        ),
    )
    parser.add_argument("--eval-seed", "--seed", dest="eval_seeds", action="append", type=int, help="Evaluation RNG seed; repeat for paired multi-seed evaluation")
    parser.add_argument("--seeds", nargs="+", type=int, help="Additional evaluation RNG seeds")
    parser.add_argument("--checkpoint-training-seed", type=int, help="Optional provenance label for the trained checkpoint")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("spectral", "both"),
        action=_StoreExplicitModes,
        default=("spectral", "both"),
        help=(
            "SSSC variants to evaluate. Defaults to spectral+both without a "
            "preset, or to the preset's patch_stc_mode with a preset"
        ),
    )
    parser.set_defaults(_modes_explicit=False)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-worker", type=int, default=0, help="Use 0 for reproducible paired loading")
    parser.add_argument("--batch-size", type=int, help="Evaluation batch size override")
    parser.add_argument(
        "--split",
        choices=("test", "val", "external"),
        default="test",
        help="Dataset split to evaluate; external starts after official ETTh test labels",
    )
    parser.add_argument("--full-test", action="store_true", help="Disable the repository's fast_test dataset wrapper")
    parser.add_argument("--full-val", action="store_true", help="Disable the repository's fast_val dataset wrapper")
    parser.add_argument("--origin-stride", type=int, default=1)
    parser.add_argument("--origin-offset", type=int, default=0)
    parser.add_argument("--origin-limit", type=int)
    parser.add_argument(
        "--external-target-start",
        type=int,
        default=14400,
        help="Absolute first target for --split external (default: 14400)",
    )
    parser.add_argument("--spectral-strength", type=float)
    parser.add_argument("--high-frequency-ratio", type=float)
    parser.add_argument(
        "--spectral-strategy",
        choices=("energy", "differential"),
        help="Strict SSSC uses differential x_next-x0 correction",
    )
    parser.add_argument(
        "--differential-reference",
        choices=("forward", "x0"),
        help="Use NsDiff's schedule-consistent forward signal or the raw clean x0",
    )
    parser.add_argument("--band-layout", choices=("linear", "log"))
    parser.add_argument("--mean-strength", type=float)
    parser.add_argument("--n-bands", type=int)
    parser.add_argument("--patch-len", type=int)
    parser.add_argument("--energy-norm")
    parser.add_argument("--center-mode")
    parser.add_argument("--time-min", type=float)
    parser.add_argument("--time-max", type=float)
    parser.add_argument("--time-power", type=float)
    parser.add_argument(
        "--time-adaptive", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--time-normalize", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--var-beta", type=float)
    parser.add_argument("--var-min", type=float)
    parser.add_argument(
        "--variance-adaptive", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--variance-normalize", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--snr-trigger-mode",
        choices=("always", "snr_once"),
        help="Apply every eligible step or only once per trajectory/frequency band",
    )
    parser.add_argument(
        "--snr-pool",
        "--patch-stc-snr-pool",
        dest="snr_pool",
        choices=SNR_POOL_CHOICES,
        action=_StoreExplicitSNRPool,
        default="trajectory",
        help=(
            "Pool SNR trigger statistics independently per trajectory or across "
            "all ensemble trajectories for the same forecast case (default: "
            "preset/args.json value, otherwise trajectory)"
        ),
    )
    parser.set_defaults(_snr_pool_explicit=False)
    parser.add_argument(
        "--snr-bias-threshold",
        type=float,
        help="Minimum log(SNR_forward/SNR_reverse) required by snr_once",
    )
    parser.add_argument(
        "--snr-bias-scale",
        type=float,
        help="Log-SNR excess needed to ramp event strength from its floor to full scale",
    )
    parser.add_argument(
        "--snr-trigger-sidedness",
        choices=("low_snr", "two_sided"),
        help="Detect only lower reverse SNR or deviations in either direction",
    )
    parser.add_argument(
        "--snr-route-mode",
        choices=SNR_ROUTE_CHOICES,
        help=(
            "Route high-reverse-SNR expansion through the full differential, "
            "case mean, centered innovation, case-level closed-loop controller, "
            "case-level budgeted controller, or case-level kernel controller; "
            "case-level routes require --snr-pool case"
        ),
    )
    parser.add_argument(
        "--snr-route-max-gain",
        type=float,
        help="Hard positive-gain bound for case-level SNR routing",
    )
    parser.add_argument(
        "--snr-route-min-coherence",
        type=float,
        help="Reject case-level SNR events below this ensemble coherence",
    )
    parser.add_argument(
        "--snr-route-coherence-power",
        type=float,
        help="Temper accepted case-level event strength by coherence to this power",
    )
    parser.add_argument(
        "--var-ratio-cap",
        type=float,
        help="Maximum analytic-posterior variance ratio allowed for innovation expansion",
    )
    parser.add_argument(
        "--output-spread-rho",
        type=float,
        help="SSSC-only ensemble spread multiplier; baseline remains unchanged",
    )
    parser.add_argument(
        "--output-anchor-lambda",
        type=float,
        help="SSSC both-mode mean shrinkage toward the trained conditional prior",
    )
    parser.add_argument(
        "--distributional-anchor-lambda",
        type=float,
        help="SSSC mean-debias coefficient when composed with distributional PRIDGE",
    )
    parser.add_argument(
        "--output-calibration-path",
        type=Path,
        help="Validation-fitted SSSC output-calibration JSON artifact",
    )
    parser.add_argument("--gamma-pool")
    parser.add_argument("--gamma-log-deadband", type=float)
    parser.add_argument("--gamma-confidence-prior", type=float)
    parser.add_argument("--gamma-confidence-z", type=float)
    parser.add_argument(
        "--preserve-dc",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--preserve-residual-energy",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--allow-conflicting-samplers", action="store_true")
    parser.add_argument("--allow-oracle-prior", action="store_true")
    parser.add_argument(
        "--strict-spectral",
        action="store_true",
        help="Reject non-spectral/output-calibrated variants and force all output controls to identity",
    )
    parser.add_argument(
        "--allow-pridge-upstream",
        action="store_true",
        help=(
            "With --strict-spectral, preserve one active frozen PRIDGE bridge "
            "as the upstream terminal mapper instead of disabling it"
        ),
    )
    parser.add_argument("--skip-checkpoint-hash", action="store_true")
    parser.add_argument("--output-json", type=Path, help="Output JSON path (default: diagnostics/paired_sssc_eval_TIMESTAMP.json)")
    parser.add_argument("--output-md", type=Path, help="Output Markdown path (default: JSON path with .md suffix)")
    return parser


def run_from_args(args: argparse.Namespace) -> Tuple[Path, Path, Dict[str, Any]]:
    _require_runtime()
    ckpt_dir = args.ckpt_dir.expanduser().resolve()
    args_json = args.args_json.expanduser().resolve() if args.args_json else ckpt_dir / "args.json"
    base_config = load_run_config(ckpt_dir, args_json)
    preset_config: Optional[Dict[str, Any]] = None
    preset_info: Optional[Dict[str, str]] = None
    if args.sssc_preset is not None:
        preset_config, preset_info = load_sssc_preset(args.sssc_preset)
        base_config = merge_sssc_preset(base_config, preset_config)
    # Resolve this layout once and put it in the common base configuration.
    # Baseline does not use SSSC, but retaining the same layout field in both
    # effective configurations makes the paired protocol explicit and avoids
    # constructing the candidate from a different sampling layout.
    snr_pool = _normalize_snr_pool(
        args.snr_pool
        if getattr(args, "_snr_pool_explicit", False)
        else base_config.get("patch_stc_snr_pool", "trajectory")
    )
    base_config = dict(base_config)
    base_config["patch_stc_snr_pool"] = snr_pool
    warnings = validate_paired_config(
        base_config,
        allow_conflicting_samplers=args.allow_conflicting_samplers,
        allow_oracle_prior=args.allow_oracle_prior,
    )
    validate_pridge_upstream_request(
        base_config,
        strict_spectral=bool(args.strict_spectral),
        allow_pridge_upstream=bool(args.allow_pridge_upstream),
    )
    if args.allow_pridge_upstream:
        warnings.append(
            "strict spectral SSSC is composed over one active frozen PRIDGE bridge"
        )
    eval_seeds = list(args.eval_seeds or []) + list(args.seeds or [])
    if not eval_seeds:
        eval_seeds = [1]
    if len(set(eval_seeds)) != len(eval_seeds):
        raise EvaluationError(f"evaluation seeds must be unique; got {eval_seeds}")
    if getattr(args, "_modes_explicit", False):
        modes: Sequence[str] = args.modes
    elif preset_config is None:
        # Preserve the evaluator's historical no-preset behavior.
        modes = args.modes
    else:
        preset_mode = preset_config.get("patch_stc_mode")
        if preset_mode is None:
            raise EvaluationError(
                "SSSC preset must define patch_stc_mode when --modes is omitted"
            )
        modes = (str(preset_mode),)
    variants = make_variants(
        modes,
        spectral_strength=args.spectral_strength,
        mean_strength=args.mean_strength,
        n_bands=args.n_bands,
        patch_len=args.patch_len,
        energy_norm=args.energy_norm,
        center_mode=args.center_mode,
        output_spread_rho=args.output_spread_rho,
        output_anchor_lambda=args.output_anchor_lambda,
        distributional_anchor_lambda=args.distributional_anchor_lambda,
        output_calibration_path=(
            str(args.output_calibration_path.expanduser().resolve())
            if args.output_calibration_path is not None
            else None
        ),
        gamma_pool=args.gamma_pool,
        gamma_log_deadband=args.gamma_log_deadband,
        gamma_confidence_prior=args.gamma_confidence_prior,
        gamma_confidence_z=args.gamma_confidence_z,
        preserve_dc=args.preserve_dc,
        preserve_residual_energy=args.preserve_residual_energy,
        spectral_strategy=args.spectral_strategy,
        band_layout=args.band_layout,
        time_min=args.time_min,
        time_max=args.time_max,
        time_power=args.time_power,
        time_adaptive=args.time_adaptive,
        var_beta=args.var_beta,
        var_min=args.var_min,
        variance_adaptive=args.variance_adaptive,
        strict_spectral=bool(args.strict_spectral),
        allow_pridge_upstream=bool(args.allow_pridge_upstream),
        differential_reference=args.differential_reference,
        high_frequency_ratio=args.high_frequency_ratio,
        variance_normalize=args.variance_normalize,
        time_normalize=args.time_normalize,
        snr_trigger_mode=args.snr_trigger_mode,
        snr_pool=snr_pool,
        snr_bias_threshold=args.snr_bias_threshold,
        snr_bias_scale=args.snr_bias_scale,
        snr_trigger_sidedness=args.snr_trigger_sidedness,
        snr_route_mode=args.snr_route_mode,
        snr_route_max_gain=args.snr_route_max_gain,
        snr_route_min_coherence=args.snr_route_min_coherence,
        snr_route_coherence_power=args.snr_route_coherence_power,
        var_ratio_cap=args.var_ratio_cap,
    )
    component_files = locate_checkpoint_files(ckpt_dir)
    if args.allow_pridge_upstream and "prior_terminal_bridge" not in component_files:
        raise EvaluationError(
            "--allow-pridge-upstream requested, but prior_terminal_bridge.pth "
            f"is missing from {ckpt_dir}"
        )
    checkpoint_info = checkpoint_manifest(
        ckpt_dir,
        component_files,
        hash_files=not args.skip_checkpoint_hash,
    )
    records, effective_configs = evaluate_variants(
        base_config,
        variants,
        eval_seeds,
        ckpt_dir,
        component_files,
        checkpoint_info,
        checkpoint_training_seed=args.checkpoint_training_seed,
        device=args.device,
        num_worker=args.num_worker,
        batch_size=args.batch_size,
        fast_test=not args.full_test,
        split=args.split,
        fast_val=not args.full_val,
        origin_stride=args.origin_stride,
        origin_offset=args.origin_offset,
        origin_limit=args.origin_limit,
        external_target_start=args.external_target_start,
    )
    report: Dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "args_json": str(args_json),
        "sssc_preset": preset_info,
        "strict_controls": {
            "strict_spectral": bool(args.strict_spectral),
            "allow_pridge_upstream": bool(args.allow_pridge_upstream),
            "patch_stc_snr_pool": snr_pool,
            "paired_base_layout_identical": True,
        },
        "checkpoint": checkpoint_info,
        "evaluation": {
            "eval_seeds": eval_seeds,
            "checkpoint_training_seed": args.checkpoint_training_seed,
            "variants": [variant.name for variant in variants],
            "rng_protocol": "restore identical Python/NumPy/torch CPU/all CUDA RNG snapshot immediately before each variant evaluation pass",
            "training_invoked": False,
            "split": args.split,
            "fast_test": not args.full_test,
            "fast_val": not args.full_val,
            "external_target_start": (
                args.external_target_start if args.split == "external" else None
            ),
        },
        "environment": {
            "python": sys.executable,
            "torch": torch.__version__,
            "device": args.device,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_name": (
                torch.cuda.get_device_name(torch.device(args.device))
                if args.device.startswith("cuda") and torch.cuda.is_available()
                else None
            ),
        },
        "warnings": warnings,
        "records": records,
        "summary": summarize_records(records),
        "effective_variant_configs": effective_configs,
    }
    report = _finite_or_none(report)

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_json = (args.output_json or (REPO_ROOT / "diagnostics" / f"paired_sssc_eval_{timestamp}.json")).expanduser().resolve()
    output_md = (args.output_md or output_json.with_suffix(".md")).expanduser().resolve()
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    output_md.write_text(render_markdown(report), encoding="utf-8")
    return output_json, output_md, report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        output_json, output_md, report = run_from_args(args)
    except EvaluationError as exc:
        print(f"paired_sssc_eval: ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("paired_sssc_eval: interrupted; no training was running", file=sys.stderr)
        return 130

    for record in report["records"]:
        print(json.dumps(record, ensure_ascii=False, sort_keys=True))
    print(f"JSON report: {output_json}")
    print(f"Markdown report: {output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
