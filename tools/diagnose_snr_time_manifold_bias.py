"""Diagnose train--inference noise-time mismatch in conditional NsDiff.

The script makes no correction and does not retrain the forecasting model.  It
tests three concrete questions on held-out windows:

1. Fixed-label SNR sweep: if the denoiser is told that the time is ``t`` but is
   fed a forward state generated at another time ``s``, how do its output
   magnitude and reconstruction error change?
2. Same-time train/test comparison: at the same nominal ``t``, does a reverse
   state elicit a different denoiser output from a forward-training state?
3. Effective time: which forward time best matches a reverse state by true
   conditional SNR, temporal-state distribution, and a state-only time probe?

Ground-truth futures are used only for offline diagnosis.  Nothing computed by
this script is a deployable test-time correction.
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.layer.nsdiff_utils import EPS, extract, p_sample_loop_pe
from tools.diagnose_temporal_error_sources_gx import (
    forward_state,
    sampler_args,
    x0_estimate,
)
from tools.paired_rclr_eval import make_exp
from tools.train_rollout_crps_adapter import prepare_batch


def _new_matrix(rows, cols):
    return [[defaultdict(float) for _ in cols] for _ in rows]


def _add_sums(target, values, weight):
    for key, value in values.items():
        target[key] += float(value) * int(weight)
    target["weight"] += int(weight)


def _average(values):
    weight = max(int(values.get("weight", 0)), 1)
    return {
        key: value / weight
        for key, value in values.items()
        if key != "weight"
    }


def _rms(value):
    return value.square().mean().sqrt()


def _cosine(left, right):
    numerator = (left * right).flatten(1).sum(dim=1)
    denominator = (
        left.flatten(1).norm(dim=1) * right.flatten(1).norm(dim=1)
    ).clamp_min(EPS)
    return (numerator / denominator).mean()


def _time_coefficients(exp, reference, t):
    t_vec = torch.full(
        (reference.shape[0],), int(t), device=reference.device, dtype=torch.long
    )
    sqrt_one_minus = extract(
        exp.model.one_minus_alphas_bar_sqrt, t_vec, reference
    )
    sqrt_alpha = torch.sqrt((1.0 - sqrt_one_minus.square()).clamp_min(EPS))
    beta_bar = extract(exp.model.betas_bar, t_vec, reference)
    return sqrt_alpha, beta_bar


def _required_epsilon(state, truth, prior, gx, exp, label_t):
    sqrt_alpha, beta_bar = _time_coefficients(exp, state, label_t)
    scale = torch.sqrt((beta_bar * gx).clamp_min(EPS))
    return (
        state - sqrt_alpha * truth - (1.0 - sqrt_alpha) * prior
    ) / scale


def _temporal_state_features(standardized_state):
    """State-only temporal summaries, returned as one vector per window."""
    horizon = standardized_state.shape[1]
    mean = standardized_state.mean(dim=1)
    centered = standardized_state - mean.unsqueeze(1)
    std = centered.square().mean(dim=1).sqrt()
    rms = standardized_state.square().mean(dim=1).sqrt()
    diff_rms = (
        standardized_state[:, 1:] - standardized_state[:, :-1]
    ).square().mean(dim=1).sqrt()
    lag_numerator = (centered[:, 1:] * centered[:, :-1]).mean(dim=1)
    lag_denominator = centered[:, :-1].square().mean(dim=1).clamp_min(EPS)
    lag1 = lag_numerator / lag_denominator

    spectrum = torch.fft.rfft(centered, dim=1)
    power = spectrum.abs().square() / float(horizon * horizon)
    weights = torch.full(
        (power.shape[1],), 2.0, device=power.device, dtype=power.dtype
    )
    weights[0] = 1.0
    if horizon % 2 == 0:
        weights[-1] = 1.0
    power = power * weights.view(1, -1, 1)
    low_end = min(4, power.shape[1] - 1)
    mid_end = min(24, power.shape[1] - 1)
    low = power[:, 1:low_end + 1].sum(dim=1).clamp_min(0).sqrt()
    mid = power[:, low_end + 1:mid_end + 1].sum(dim=1).clamp_min(0).sqrt()
    high = power[:, mid_end + 1:].sum(dim=1).clamp_min(0).sqrt()
    return torch.cat((mean, std, rms, diff_rms, lag1, low, mid, high), dim=1)


def _energy_distance(left, right):
    cross = torch.cdist(left, right).mean()
    within_left = torch.cdist(left, left).mean()
    within_right = torch.cdist(right, right).mean()
    return float((2.0 * cross - within_left - within_right).clamp_min(0))


class _StateOnlyTimeProbe(nn.Module):
    def __init__(self, feature_dim, num_times):
        super().__init__()
        hidden = max(32, min(128, feature_dim * 2))
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_times),
        )

    def forward(self, features):
        return self.net(features)


def _fit_state_only_time_probe(forward_features, seed, epochs, device):
    """Fit on alternating held-out windows; time labels are not model inputs."""
    torch.manual_seed(int(seed))
    num_times = len(forward_features)
    sample_count = min(features.shape[0] for features in forward_features)
    train_index = torch.arange(sample_count) % 2 == 0
    test_index = ~train_index

    train_x = torch.cat(
        [features[:sample_count][train_index] for features in forward_features], dim=0
    )
    test_x = torch.cat(
        [features[:sample_count][test_index] for features in forward_features], dim=0
    )
    train_y = torch.cat([
        torch.full((int(train_index.sum()),), t, dtype=torch.long)
        for t in range(num_times)
    ])
    test_y = torch.cat([
        torch.full((int(test_index.sum()),), t, dtype=torch.long)
        for t in range(num_times)
    ])

    mean = train_x.mean(dim=0)
    std = train_x.std(dim=0, unbiased=False).clamp_min(1e-5)
    train_x = ((train_x - mean) / std).to(device)
    test_x = ((test_x - mean) / std).to(device)
    train_y = train_y.to(device)
    test_y = test_y.to(device)

    probe = _StateOnlyTimeProbe(train_x.shape[1], num_times).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    probe.train()
    for _ in range(int(epochs)):
        logits = probe(train_x)
        loss = criterion(logits, train_y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    probe.eval()
    with torch.no_grad():
        prediction = probe(test_x).argmax(dim=1)
        error = (prediction - test_y).abs()
        metrics = {
            "exact_accuracy": float((error == 0).float().mean()),
            "within_1_accuracy": float((error <= 1).float().mean()),
            "within_2_accuracy": float((error <= 2).float().mean()),
            "time_mae": float(error.float().mean()),
            "chance_exact_accuracy": 1.0 / num_times,
            "holdout_samples": int(test_y.numel()),
        }
    return probe, mean, std, metrics


def _probe_reverse_times(probe, mean, std, reverse_features, device):
    result = {}
    with torch.no_grad():
        for t, features in reverse_features.items():
            normalized = ((features - mean) / std).to(device)
            probability = probe(normalized).softmax(dim=1)
            hard = probability.argmax(dim=1).float()
            time_grid = torch.arange(
                probability.shape[1], device=device, dtype=probability.dtype
            )
            soft = (probability * time_grid.view(1, -1)).sum(dim=1)
            result[int(t)] = {
                "hard_mean": float(hard.mean()),
                "hard_median": float(hard.median()),
                "soft_mean": float(soft.mean()),
                "boundary_fraction": float(
                    ((hard == 0) | (hard == probability.shape[1] - 1)).float().mean()
                ),
            }
    return result


@torch.no_grad()
def _collect(exp, loader, num_batches, seed, nominal_steps):
    T = int(exp.model.num_timesteps)
    all_times = list(range(T))
    fixed = _new_matrix(nominal_steps, all_times)
    matched = [defaultdict(float) for _ in all_times]
    reverse = [defaultdict(float) for _ in nominal_steps]
    forward_features = [[] for _ in all_times]
    endpoint_forward_features = [[] for _ in all_times]
    reverse_features = {int(t): [] for t in nominal_steps}
    snr_sums = {
        "forward_signal": torch.zeros(T, dtype=torch.float64),
        "forward_noise": torch.zeros(T, dtype=torch.float64),
        "reverse_signal": torch.zeros(T, dtype=torch.float64),
        "reverse_noise": torch.zeros(T, dtype=torch.float64),
        "endpoint_forward_signal": torch.zeros(T, dtype=torch.float64),
        "endpoint_forward_noise": torch.zeros(T, dtype=torch.float64),
        "endpoint_reverse_signal": torch.zeros(T, dtype=torch.float64),
        "endpoint_reverse_noise": torch.zeros(T, dtype=torch.float64),
    }
    element_counts = torch.zeros(T, dtype=torch.float64)
    batches = 0

    for batch_index, batch in enumerate(loader):
        if batch_index >= int(num_batches):
            break
        batch_x, batch_x_mark, truth, _history, prior, gx = prepare_batch(exp, batch)
        batch_size = int(truth.shape[0])
        batch_seed = int(seed) + 1009 * batch_index
        torch.manual_seed(batch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(batch_seed)
        sequence = p_sample_loop_pe(
            *sampler_args(exp, batch_x, batch_x_mark, prior, gx),
            terminal_adapter=exp.terminal_adapter,
            terminal_start_scale=exp._terminal_start_scale_value,
            prior_terminal_bridge=exp.prior_terminal_bridge,
        )

        generator = torch.Generator(device=truth.device)
        generator.manual_seed(batch_seed + 7919)
        innovation = torch.randn(
            truth.shape, generator=generator, device=truth.device, dtype=truth.dtype
        )
        sqrt_gx = gx.clamp_min(EPS).sqrt()
        standardized_truth = (truth - prior) / sqrt_gx
        generated_endpoint = sequence[-1]
        standardized_endpoint = (generated_endpoint - prior) / sqrt_gx

        forward_states = []
        endpoint_forward_states = []
        matched_results = []
        for s in all_times:
            state = forward_state(exp, truth, prior, gx, s, innovation)
            forward_states.append(state)
            standardized = (state - prior) / sqrt_gx
            forward_features[s].append(_temporal_state_features(standardized).cpu())

            x0, eps_pred, _sigma = x0_estimate(
                exp, batch_x, batch_x_mark, state, prior, gx, s
            )
            matched_results.append((x0, eps_pred))
            _add_sums(matched[s], {
                "eps_output_power": float(eps_pred.square().mean()),
                "eps_target_mse": float((eps_pred - innovation).square().mean()),
                "eps_target_cosine": float(_cosine(eps_pred, innovation)),
                "x0_truth_rmse": float(_rms(x0 - truth)),
            }, batch_size)

            sqrt_alpha, beta_bar = _time_coefficients(exp, truth, s)
            signal = sqrt_alpha * standardized_truth
            noise = standardized - signal
            snr_sums["forward_signal"][s] += float(signal.square().sum())
            snr_sums["forward_noise"][s] += float(noise.square().sum())
            element_counts[s] += signal.numel()

            endpoint_state = forward_state(
                exp, generated_endpoint, prior, gx, s, innovation
            )
            endpoint_forward_states.append(endpoint_state)
            standardized_endpoint_state = (endpoint_state - prior) / sqrt_gx
            endpoint_forward_features[s].append(
                _temporal_state_features(standardized_endpoint_state).cpu()
            )
            endpoint_signal = sqrt_alpha * standardized_endpoint
            endpoint_noise = standardized_endpoint_state - endpoint_signal
            snr_sums["endpoint_forward_signal"][s] += float(
                endpoint_signal.square().sum()
            )
            snr_sums["endpoint_forward_noise"][s] += float(
                endpoint_noise.square().sum()
            )

        for nominal_index, t in enumerate(nominal_steps):
            test_state = sequence[T - 1 - int(t)]
            test_x0, test_eps, test_sigma = x0_estimate(
                exp, batch_x, batch_x_mark, test_state, prior, gx, t
            )
            standardized_test = (test_state - prior) / sqrt_gx
            reverse_features[int(t)].append(
                _temporal_state_features(standardized_test).cpu()
            )

            sqrt_alpha_t, beta_t = _time_coefficients(exp, truth, t)
            signal_raw = sqrt_alpha_t * truth + (1.0 - sqrt_alpha_t) * prior
            reverse_residual = (test_state - signal_raw) / sqrt_gx
            reverse_signal = sqrt_alpha_t * standardized_truth
            snr_sums["reverse_signal"][t] += float(reverse_signal.square().sum())
            snr_sums["reverse_noise"][t] += float(reverse_residual.square().sum())

            endpoint_signal_raw = (
                sqrt_alpha_t * generated_endpoint + (1.0 - sqrt_alpha_t) * prior
            )
            endpoint_reverse_residual = (
                test_state - endpoint_signal_raw
            ) / sqrt_gx
            endpoint_reverse_signal = sqrt_alpha_t * standardized_endpoint
            snr_sums["endpoint_reverse_signal"][t] += float(
                endpoint_reverse_signal.square().sum()
            )
            snr_sums["endpoint_reverse_noise"][t] += float(
                endpoint_reverse_residual.square().sum()
            )

            endpoint_train_state = endpoint_forward_states[t]
            endpoint_train_x0, endpoint_train_eps, _endpoint_train_sigma = x0_estimate(
                exp, batch_x, batch_x_mark, endpoint_train_state, prior, gx, t
            )

            train_x0, train_eps = matched_results[t]
            train_state = forward_states[t]
            nominal_noise_rms = torch.sqrt((beta_t * gx).clamp_min(EPS)).mean()
            _add_sums(reverse[nominal_index], {
                "forward_eps_power": float(train_eps.square().mean()),
                "reverse_eps_power": float(test_eps.square().mean()),
                "eps_power_ratio_reverse_over_forward": float(
                    test_eps.square().mean() / train_eps.square().mean().clamp_min(EPS)
                ),
                "eps_rms_ratio_reverse_over_forward": float(
                    _rms(test_eps) / _rms(train_eps).clamp_min(EPS)
                ),
                "forward_x0_truth_rmse": float(_rms(train_x0 - truth)),
                "reverse_x0_truth_rmse": float(_rms(test_x0 - truth)),
                "endpoint_forward_eps_power": float(endpoint_train_eps.square().mean()),
                "eps_power_ratio_reverse_over_endpoint_forward": float(
                    test_eps.square().mean()
                    / endpoint_train_eps.square().mean().clamp_min(EPS)
                ),
                "endpoint_forward_x0_endpoint_rmse": float(
                    _rms(endpoint_train_x0 - generated_endpoint)
                ),
                "reverse_x0_endpoint_rmse": float(
                    _rms(test_x0 - generated_endpoint)
                ),
                "reverse_residual_to_endpoint_scheduled_noise_power": float(
                    endpoint_reverse_residual.square().mean()
                    / beta_t.mean().clamp_min(EPS)
                ),
                "state_gap_to_endpoint_forward_noise_rms": float(
                    _rms(test_state - endpoint_train_state)
                    / nominal_noise_rms.clamp_min(EPS)
                ),
                "reverse_residual_to_scheduled_noise_power": float(
                    reverse_residual.square().mean() / beta_t.mean().clamp_min(EPS)
                ),
                "state_gap_to_nominal_noise_rms": float(
                    _rms(test_state - train_state) / nominal_noise_rms.clamp_min(EPS)
                ),
                "reverse_sigma_power": float(test_sigma.square().mean()),
            }, batch_size)

            for s in all_times:
                state = forward_states[s]
                x0, eps_pred, _sigma = x0_estimate(
                    exp, batch_x, batch_x_mark, state, prior, gx, t
                )
                required = _required_epsilon(state, truth, prior, gx, exp, t)
                _add_sums(fixed[nominal_index][s], {
                    "eps_output_power": float(eps_pred.square().mean()),
                    "eps_output_rms": float(_rms(eps_pred)),
                    "eps_vs_injected_mse": float((eps_pred - innovation).square().mean()),
                    "eps_vs_required_mse": float((eps_pred - required).square().mean()),
                    "eps_required_power": float(required.square().mean()),
                    "x0_truth_rmse": float(_rms(x0 - truth)),
                }, batch_size)

        batches += 1
        print(f"[snr-time-bias] batch {batches}/{num_batches}", flush=True)

    return {
        "batches": batches,
        "fixed": fixed,
        "matched": matched,
        "reverse": reverse,
        "forward_features": [torch.cat(items, dim=0) for items in forward_features],
        "endpoint_forward_features": [
            torch.cat(items, dim=0) for items in endpoint_forward_features
        ],
        "reverse_features": {
            t: torch.cat(items, dim=0) for t, items in reverse_features.items()
        },
        "snr_sums": snr_sums,
        "element_counts": element_counts,
    }


def _analyse(collected, nominal_steps, device, seed, classifier_epochs):
    T = len(collected["matched"])
    all_times = list(range(T))
    fixed_rows = []
    same_time_rows = []
    effective_rows = []

    fixed_means = [
        [_average(cell) for cell in row] for row in collected["fixed"]
    ]
    matched_means = [_average(cell) for cell in collected["matched"]]
    reverse_means = [_average(cell) for cell in collected["reverse"]]

    for nominal_index, t in enumerate(nominal_steps):
        for s in all_times:
            row = {"nominal_t": int(t), "actual_forward_s": int(s)}
            row.update(fixed_means[nominal_index][s])
            row["matched_label_eps_target_mse"] = matched_means[s]["eps_target_mse"]
            row["matched_label_x0_truth_rmse"] = matched_means[s]["x0_truth_rmse"]
            fixed_rows.append(row)
        same = {"t": int(t)}
        same.update(reverse_means[nominal_index])
        same_time_rows.append(same)

    forward_features = collected["forward_features"]
    endpoint_forward_features = collected["endpoint_forward_features"]
    reverse_features = collected["reverse_features"]
    feature_train = torch.cat(forward_features, dim=0)
    feature_mean = feature_train.mean(dim=0)
    feature_std = feature_train.std(dim=0, unbiased=False).clamp_min(1e-5)
    standardized_forward = [
        (features - feature_mean) / feature_std for features in forward_features
    ]
    standardized_reverse = {
        t: (features - feature_mean) / feature_std
        for t, features in reverse_features.items()
    }
    endpoint_feature_train = torch.cat(endpoint_forward_features, dim=0)
    endpoint_feature_mean = endpoint_feature_train.mean(dim=0)
    endpoint_feature_std = endpoint_feature_train.std(
        dim=0, unbiased=False
    ).clamp_min(1e-5)
    standardized_endpoint_forward = [
        (features - endpoint_feature_mean) / endpoint_feature_std
        for features in endpoint_forward_features
    ]
    standardized_reverse_for_endpoint = {
        t: (features - endpoint_feature_mean) / endpoint_feature_std
        for t, features in reverse_features.items()
    }

    probe, probe_mean, probe_std, probe_metrics = _fit_state_only_time_probe(
        forward_features, seed + 4049, classifier_epochs, device
    )
    reverse_probe = _probe_reverse_times(
        probe, probe_mean, probe_std, reverse_features, device
    )
    endpoint_probe, endpoint_probe_mean, endpoint_probe_std, endpoint_probe_metrics = (
        _fit_state_only_time_probe(
            endpoint_forward_features, seed + 5051, classifier_epochs, device
        )
    )
    endpoint_reverse_probe = _probe_reverse_times(
        endpoint_probe,
        endpoint_probe_mean,
        endpoint_probe_std,
        reverse_features,
        device,
    )

    snr = collected["snr_sums"]
    forward_snr = (
        snr["forward_signal"] / snr["forward_noise"].clamp_min(1e-12)
    )
    forward_log_snr = torch.log(forward_snr.clamp_min(1e-12))
    forward_snr_min = float(forward_snr.min())
    forward_snr_max = float(forward_snr.max())
    forward_self_distance = []
    for features in standardized_forward:
        even = features[::2]
        odd = features[1::2]
        count = min(even.shape[0], odd.shape[0])
        if count == 0:
            forward_self_distance.append(float("nan"))
        else:
            forward_self_distance.append(
                _energy_distance(even[:count], odd[:count])
            )
    endpoint_forward_snr = (
        snr["endpoint_forward_signal"]
        / snr["endpoint_forward_noise"].clamp_min(1e-12)
    )
    endpoint_forward_log_snr = torch.log(endpoint_forward_snr.clamp_min(1e-12))
    endpoint_snr_min = float(endpoint_forward_snr.min())
    endpoint_snr_max = float(endpoint_forward_snr.max())
    endpoint_forward_self_distance = []
    for features in standardized_endpoint_forward:
        even = features[::2]
        odd = features[1::2]
        count = min(even.shape[0], odd.shape[0])
        if count == 0:
            endpoint_forward_self_distance.append(float("nan"))
        else:
            endpoint_forward_self_distance.append(
                _energy_distance(even[:count], odd[:count])
            )

    distance_rows = []
    for nominal_index, t in enumerate(nominal_steps):
        reverse_snr = (
            snr["reverse_signal"][t] / snr["reverse_noise"][t].clamp_min(1e-12)
        )
        log_reverse_snr = torch.log(reverse_snr.clamp_min(1e-12))
        snr_distance = (forward_log_snr - log_reverse_snr).abs()
        effective_snr = int(snr_distance.argmin())
        endpoint_reverse_snr = (
            snr["endpoint_reverse_signal"][t]
            / snr["endpoint_reverse_noise"][t].clamp_min(1e-12)
        )
        endpoint_log_reverse_snr = torch.log(
            endpoint_reverse_snr.clamp_min(1e-12)
        )
        endpoint_snr_distance = (
            endpoint_forward_log_snr - endpoint_log_reverse_snr
        ).abs()
        effective_endpoint_snr = int(endpoint_snr_distance.argmin())

        state_distances = []
        for s in all_times:
            value = _energy_distance(
                standardized_reverse[t], standardized_forward[s]
            )
            state_distances.append(value)
            distance_rows.append({
                "nominal_t": int(t),
                "candidate_forward_s": int(s),
                "temporal_feature_energy_distance": value,
            })
        effective_dist = int(torch.tensor(state_distances).argmin())
        endpoint_state_distances = []
        for s in all_times:
            endpoint_state_distances.append(_energy_distance(
                standardized_reverse_for_endpoint[t],
                standardized_endpoint_forward[s],
            ))
        effective_endpoint_dist = int(
            torch.tensor(endpoint_state_distances).argmin()
        )

        reverse_eps_power = reverse_means[nominal_index]["reverse_eps_power"]
        sweep_power = torch.tensor([
            fixed_means[nominal_index][s]["eps_output_power"] for s in all_times
        ])
        output_distance = (
            torch.log(sweep_power.clamp_min(1e-12))
            - math.log(max(reverse_eps_power, 1e-12))
        ).abs()
        effective_output = int(output_distance.argmin())
        sweep_min = float(sweep_power.min())
        sweep_max = float(sweep_power.max())
        best_state_distance = state_distances[effective_dist]
        reference_distance = forward_self_distance[effective_dist]
        distance_ratio = (
            best_state_distance / reference_distance
            if reference_distance > 0 else float("inf")
        )
        endpoint_best_distance = endpoint_state_distances[effective_endpoint_dist]
        endpoint_reference_distance = endpoint_forward_self_distance[
            effective_endpoint_dist
        ]
        endpoint_distance_ratio = (
            endpoint_best_distance / endpoint_reference_distance
            if endpoint_reference_distance > 0 else float("inf")
        )

        effective_rows.append({
            "nominal_t": int(t),
            "effective_t_by_true_conditional_snr": effective_snr,
            "effective_t_by_temporal_state_distribution": effective_dist,
            "effective_t_by_denoiser_output_power": effective_output,
            "effective_t_by_state_probe_soft": reverse_probe[t]["soft_mean"],
            "effective_t_by_state_probe_hard_mean": reverse_probe[t]["hard_mean"],
            "state_probe_boundary_fraction": reverse_probe[t]["boundary_fraction"],
            "endpoint_effective_t_by_conditional_snr": effective_endpoint_snr,
            "endpoint_effective_t_by_temporal_state_distribution": effective_endpoint_dist,
            "endpoint_effective_t_by_state_probe_soft": endpoint_reverse_probe[t]["soft_mean"],
            "endpoint_state_probe_boundary_fraction": endpoint_reverse_probe[t]["boundary_fraction"],
            "endpoint_reverse_snr_within_forward_schedule": bool(
                endpoint_snr_min
                <= float(endpoint_reverse_snr)
                <= endpoint_snr_max
            ),
            "endpoint_reverse_snr_to_noisiest_forward_snr": float(
                endpoint_reverse_snr / max(endpoint_snr_min, 1e-12)
            ),
            "endpoint_best_temporal_distribution_distance": endpoint_best_distance,
            "endpoint_nominal_temporal_distribution_distance": endpoint_state_distances[t],
            "endpoint_forward_holdout_distance_at_best_time": endpoint_reference_distance,
            "endpoint_reverse_best_to_forward_holdout_distance_ratio": endpoint_distance_ratio,
            "endpoint_forward_log_snr_at_t": float(endpoint_forward_log_snr[t]),
            "endpoint_reverse_log_snr_at_t": float(endpoint_log_reverse_snr),
            "endpoint_log_snr_gap_reverse_minus_forward": float(
                endpoint_log_reverse_snr - endpoint_forward_log_snr[t]
            ),
            "reverse_snr_within_forward_schedule": bool(
                forward_snr_min <= float(reverse_snr) <= forward_snr_max
            ),
            "reverse_snr_to_noisiest_forward_snr": float(
                reverse_snr / max(forward_snr_min, 1e-12)
            ),
            "reverse_output_within_fixed_label_sweep": bool(
                sweep_min <= reverse_eps_power <= sweep_max
            ),
            "reverse_output_to_sweep_min": reverse_eps_power / max(sweep_min, 1e-12),
            "reverse_output_to_sweep_max": reverse_eps_power / max(sweep_max, 1e-12),
            "fixed_label_output_relative_range": (
                sweep_max - sweep_min
            ) / max(float(sweep_power[t]), 1e-12),
            "best_temporal_distribution_distance": best_state_distance,
            "nominal_temporal_distribution_distance": state_distances[t],
            "forward_holdout_distance_at_best_time": reference_distance,
            "reverse_best_to_forward_holdout_distance_ratio": distance_ratio,
            "forward_log_snr_at_t": float(forward_log_snr[t]),
            "reverse_log_snr_at_t": float(log_reverse_snr),
            "log_snr_gap_reverse_minus_forward": float(
                log_reverse_snr - forward_log_snr[t]
            ),
            "effective_snr_hits_boundary": effective_snr in (0, T - 1),
            "effective_dist_hits_boundary": effective_dist in (0, T - 1),
            "effective_output_hits_boundary": effective_output in (0, T - 1),
        })

    return {
        "fixed_label_sweep": fixed_rows,
        "same_t_reverse_vs_forward": same_time_rows,
        "effective_time": effective_rows,
        "state_distance_grid": distance_rows,
        "state_only_time_probe": probe_metrics,
        "endpoint_state_only_time_probe": endpoint_probe_metrics,
        "forward_schedule": [
            {
                "t": t,
                "conditional_snr": float(forward_snr[t]),
                "log_conditional_snr": float(forward_log_snr[t]),
                **matched_means[t],
            }
            for t in all_times
        ],
    }


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _make_plots(out_dir, result, nominal_steps, T):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[snr-time-bias] plot skipped: {exc}", flush=True)
        return []

    paths = []
    sweep = result["fixed_label_sweep"]
    matrix = torch.empty((len(nominal_steps), T))
    for row in sweep:
        i = nominal_steps.index(int(row["nominal_t"]))
        matrix[i, int(row["actual_forward_s"])] = math.log10(
            max(row["eps_output_power"], 1e-12)
        )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    image = ax.imshow(matrix.numpy(), aspect="auto", origin="lower", cmap="viridis")
    ax.set_yticks(range(len(nominal_steps)), nominal_steps)
    ax.set_xlabel("actual forward-noising time s")
    ax.set_ylabel("fixed denoiser time label t")
    ax.set_title("Fixed-label sweep: log10 denoiser output power")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    path = out_dir / "fixed_label_output_power.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(str(path))

    same = result["same_t_reverse_vs_forward"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ts = [row["t"] for row in same]
    axes[0].plot(ts, [row["eps_power_ratio_reverse_over_forward"] for row in same], "o-")
    axes[0].axhline(1.0, color="black", linewidth=1, linestyle="--")
    axes[0].set_xlabel("nominal time t")
    axes[0].set_ylabel("reverse / forward output power")
    axes[0].set_title("Same-time denoiser response")
    axes[1].plot(ts, [row["reverse_residual_to_scheduled_noise_power"] for row in same], "o-")
    axes[1].axhline(1.0, color="black", linewidth=1, linestyle="--")
    axes[1].set_xlabel("nominal time t")
    axes[1].set_ylabel("reverse residual / scheduled noise")
    axes[1].set_yscale("log")
    axes[1].set_title("True-future diagnostic only")
    fig.tight_layout()
    path = out_dir / "same_time_reverse_forward.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(str(path))

    effective = result["effective_time"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    nominal = [row["nominal_t"] for row in effective]
    ax.plot(nominal, nominal, "k--", label="matched time")
    ax.plot(nominal, [row["effective_t_by_true_conditional_snr"] for row in effective], "o-", label="conditional SNR")
    ax.plot(nominal, [row["effective_t_by_temporal_state_distribution"] for row in effective], "s-", label="temporal distribution")
    ax.plot(nominal, [row["effective_t_by_denoiser_output_power"] for row in effective], "^-", label="denoiser output")
    ax.plot(nominal, [row["effective_t_by_state_probe_soft"] for row in effective], "d-", label="state-only probe")
    ax.plot(nominal, [row["endpoint_effective_t_by_conditional_snr"] for row in effective], "o--", label="endpoint-conditioned SNR")
    ax.plot(nominal, [row["endpoint_effective_t_by_temporal_state_distribution"] for row in effective], "s--", label="endpoint-conditioned distribution")
    ax.set_xlabel("nominal reverse time t")
    ax.set_ylabel("closest forward time")
    ax.set_ylim(-0.5, T - 0.5)
    ax.legend(fontsize=8)
    ax.set_title("Does a reverse state look like its nominal training time?")
    fig.tight_layout()
    path = out_dir / "effective_time.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(str(path))
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--out_dir", default="diagnostics/snr_time_manifold_bias")
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--steps", default="2,5,10,15,18")
    parser.add_argument("--classifier_epochs", type=int, default=250)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--full_test", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("WANDB_SILENT", "true")
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.mc_strength = 0.0
    args.minisample = 1
    args.fast_val = not args.full_test
    args.fast_test = not args.full_test
    nominal_steps = [int(value) for value in args.steps.split(",")]

    exp = make_exp(args)
    T = int(exp.model.num_timesteps)
    if not nominal_steps or min(nominal_steps) < 0 or max(nominal_steps) >= T:
        raise ValueError(f"steps must be inside [0, {T - 1}]")
    for module in (exp.model, exp.cond_pred_model, exp.cond_pred_model_g):
        module.eval()

    loader = exp.val_loader if args.split == "val" else exp.test_loader
    collected = _collect(
        exp, loader, args.num_batches, args.seed, nominal_steps
    )
    result = _analyse(
        collected, nominal_steps, exp.device, args.seed, args.classifier_epochs
    )
    result["protocol"] = {
        "checkpoint": args.ckpt_dir,
        "split": args.split,
        "full_loader": bool(args.full_test),
        "num_batches": collected["batches"],
        "nominal_steps": nominal_steps,
        "all_forward_times": list(range(T)),
        "seed": args.seed,
        "standardization": "(state - conditional_prior) / sqrt(g_x)",
        "fixed_label_control": "same truth, condition, and Gaussian innovation across all actual forward times s",
        "truth_usage": "offline SNR and reconstruction diagnosis only; no correction",
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "snr_time_manifold_bias.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    for key in (
        "fixed_label_sweep",
        "same_t_reverse_vs_forward",
        "effective_time",
        "state_distance_grid",
        "forward_schedule",
    ):
        _write_csv(out_dir / f"{key}.csv", result[key])
    plot_paths = _make_plots(out_dir, result, nominal_steps, T)

    print(json.dumps({
        "state_only_time_probe": result["state_only_time_probe"],
        "endpoint_state_only_time_probe": result["endpoint_state_only_time_probe"],
        "same_t_reverse_vs_forward": result["same_t_reverse_vs_forward"],
        "effective_time": result["effective_time"],
        "plots": plot_paths,
    }, indent=2), flush=True)
    print(f"[snr-time-bias] wrote {json_path}", flush=True)


if __name__ == "__main__":
    main()
