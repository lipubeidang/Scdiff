"""Paired evaluation for a lightweight rollout-conditioned location-scale rectifier.

RCLR-v0 is deliberately an endpoint prototype.  It freezes NsDiff, generates
free-running forecast ensembles, fits a small ridge location adapter on training
rollouts, selects shrinkage/spread on validation CRPS, and evaluates test once.
If the location-scale hypothesis is useful, the same adapter can later be moved
inside the reverse loop to correct every clean-state estimate.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torch_timeseries.utils.reproduce import reproducible

from src.experiments.NsDiff import EPS, NsDiffForecast
from src.experiments.prob_forecast import update_metrics
from tools.paired_sssc_eval import (
    load_checkpoint_into_experiment,
    locate_checkpoint_files,
)


def load_checkpoint(exp, ckpt_dir):
    """Restore a legacy RCLR experiment through the strict checkpoint loader."""
    directory = Path(ckpt_dir)
    component_files = locate_checkpoint_files(directory)
    return load_checkpoint_into_experiment(exp, directory, component_files)


def evaluate_tensor_metrics(exp, preds, truths):
    exp.metrics.reset()
    update_metrics(preds.contiguous().cpu(), truths.contiguous().cpu(), exp.metrics)
    return {name: float(metric.compute()) for name, metric in exp.metrics.items()}


def fast_ensemble_crps(preds, truths):
    """Biased empirical ensemble CRPS, used only for validation selection."""
    samples = preds.movedim(-1, -1)
    m = samples.shape[-1]
    term_obs = (samples - truths.unsqueeze(-1)).abs().mean(dim=-1)
    ordered = samples.sort(dim=-1).values
    coeff = torch.arange(1, m + 1, dtype=ordered.dtype, device=ordered.device)
    coeff = 2.0 * coeff - float(m) - 1.0
    term_pair = (ordered * coeff).sum(dim=-1) / float(m * m)
    return float((term_obs - term_pair).mean())


def _slice_data(data, start, end):
    return {key: value[start:end] for key, value in data.items()}


def _robust_selection_score(cal_crps, val_crps, cal_base, val_base):
    """Penalize candidates that only improve one chronological regime."""
    rel_cal = (float(cal_crps) - float(cal_base)) / max(float(cal_base), 1e-8)
    rel_val = (float(val_crps) - float(val_base)) / max(float(val_base), 1e-8)
    return 0.5 * (rel_cal + rel_val) + 0.5 * max(rel_cal, rel_val)


def _conditional_anchor(exp, batch_x, batch_x_mark, batch_y_mark):
    batch_y_mark_input = torch.concat(
        [batch_x_mark[:, -exp.label_len:, :], batch_y_mark], dim=1
    )
    dec_inp_pred = torch.zeros(
        [batch_x.size(0), exp.pred_len, exp.dataset.num_features],
        device=exp.device,
        dtype=batch_x.dtype,
    )
    dec_inp_label = batch_x[:, -exp.label_len:, :]
    dec_inp = torch.cat([dec_inp_label, dec_inp_pred], dim=1)
    y_0_hat, _ = exp.cond_pred_model(batch_x, batch_x_mark, dec_inp, batch_y_mark_input)
    gx = exp.cond_pred_model_g(batch_x) + EPS
    y_0_hat, _ = exp._apply_mean_correction(y_0_hat, gx + EPS, batch_x)
    if hasattr(exp, "_diffusion_local_variance"):
        gx = exp._diffusion_local_variance(gx)
    f_dim = -1 if exp.args.features == "MS" else 0
    return (
        y_0_hat[:, -exp.pred_len:, f_dim:].detach(),
        gx[:, -exp.pred_len:, f_dim:].detach(),
    )


def _linear_history_anchor(history, horizon, lookback=24):
    k = min(int(lookback), history.shape[1])
    tail = history[:, -k:, :]
    x = torch.arange(k, dtype=tail.dtype, device=tail.device)
    x = x - x.mean()
    denom = x.square().sum().clamp_min(1.0)
    slope = (tail * x.view(1, k, 1)).sum(dim=1) / denom
    steps = torch.arange(1, horizon + 1, dtype=tail.dtype, device=tail.device)
    return tail[:, -1:, :] + steps.view(1, horizon, 1) * slope.unsqueeze(1)


@torch.no_grad()
def collect_rollout_context(exp, loader, seed, max_batches=-1):
    reproducible(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()

    chunks = {
        k: []
        for k in (
            "preds",
            "truths",
            "anchor",
            "gx",
            "trend",
            "last",
            "hist_scale",
        )
    }
    for batch_idx, batch in enumerate(loader):
        if int(max_batches) > 0 and batch_idx >= int(max_batches):
            break
        batch_x, batch_y, origin_x, origin_y, batch_x_mark, batch_y_mark = batch
        batch_x = batch_x.to(exp.device).float()
        batch_y = batch_y.to(exp.device).float()
        batch_x_mark = batch_x_mark.to(exp.device).float()
        batch_y_mark = batch_y_mark.to(exp.device).float()

        anchor, gx = _conditional_anchor(exp, batch_x, batch_x_mark, batch_y_mark)
        if hasattr(exp, "_diffusion_prior_mean"):
            anchor = exp._diffusion_prior_mean(anchor, batch_x)
        preds, truths = exp._process_val_batch(batch_x, batch_y, batch_x_mark, batch_y_mark)
        f_dim = -1 if exp.args.features == "MS" else 0
        if exp.invtrans_loss:
            preds = exp.scaler.inverse_transform(preds)
            truths = origin_y[:, -exp.pred_len:, f_dim:].to(exp.device).float()
            anchor = exp.scaler.inverse_transform(anchor)
            history = origin_x[:, :, f_dim:].to(exp.device).float()
        else:
            history = batch_x[:, :, f_dim:]

        trend = _linear_history_anchor(history, exp.pred_len)
        last = history[:, -1:, :].expand(-1, exp.pred_len, -1)
        hist_scale = history[:, -min(48, history.shape[1]):, :].std(
            dim=1, unbiased=False
        ).clamp_min(1e-4)

        chunks["preds"].append(preds.detach().cpu())
        chunks["truths"].append(truths.detach().cpu())
        chunks["anchor"].append(anchor.detach().cpu())
        chunks["gx"].append(gx.detach().cpu())
        chunks["trend"].append(trend.detach().cpu())
        chunks["last"].append(last.detach().cpu())
        chunks["hist_scale"].append(hist_scale.detach().cpu())
        print(
            f"[rclr] collected batch {batch_idx + 1}"
            + (f"/{max_batches}" if int(max_batches) > 0 else ""),
            flush=True,
        )
    if not chunks["preds"]:
        raise RuntimeError("no rollout batches collected")
    return {key: torch.cat(value, dim=0) for key, value in chunks.items()}


def _location_features(data):
    mean = data["preds"].mean(dim=-1)
    spread = data["preds"].std(dim=-1, unbiased=False).clamp_min(1e-5)
    # Difference features are more stable across chronological splits than
    # fitting absolute levels directly.
    return torch.stack(
        [
            data["anchor"] - mean,
            data["trend"] - mean,
            data["last"] - mean,
            spread,
            torch.ones_like(mean),
        ],
        dim=-1,
    )


def fit_patch_ridge(data, patch_len=48, ridge=10.0):
    features = _location_features(data)
    mean = data["preds"].mean(dim=-1)
    target = data["truths"] - mean
    _, horizon, channels, n_features = features.shape
    n_patches = (horizon + int(patch_len) - 1) // int(patch_len)
    weights = torch.zeros(n_patches, channels, n_features)
    feat_mean = torch.zeros_like(weights)
    feat_std = torch.ones_like(weights)

    for patch in range(n_patches):
        start = patch * int(patch_len)
        end = min(horizon, start + int(patch_len))
        for channel in range(channels):
            x = features[:, start:end, channel, :].reshape(-1, n_features).float()
            y = target[:, start:end, channel].reshape(-1).float()
            mu = x.mean(dim=0)
            sd = x.std(dim=0, unbiased=False).clamp_min(1e-4)
            # Preserve the explicit intercept feature.
            mu[-1] = 0.0
            sd[-1] = 1.0
            xn = (x - mu) / sd
            reg = torch.eye(n_features, dtype=x.dtype) * float(ridge)
            reg[-1, -1] = float(ridge) * 0.1
            w = torch.linalg.solve(xn.T @ xn + reg, xn.T @ y)
            weights[patch, channel] = w
            feat_mean[patch, channel] = mu
            feat_std[patch, channel] = sd
    return {
        "patch_len": int(patch_len),
        "ridge": float(ridge),
        "weights": weights,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
    }


def predict_location_delta(data, calibrator, clip_ratio=0.5):
    features = _location_features(data)
    _, horizon, channels, _ = features.shape
    delta = torch.zeros_like(data["truths"])
    patch_len = int(calibrator["patch_len"])
    for patch in range(calibrator["weights"].shape[0]):
        start = patch * patch_len
        end = min(horizon, start + patch_len)
        mu = calibrator["feat_mean"][patch].view(1, 1, channels, -1)
        sd = calibrator["feat_std"][patch].view(1, 1, channels, -1)
        w = calibrator["weights"][patch].view(1, 1, channels, -1)
        delta[:, start:end, :] = (((features[:, start:end] - mu) / sd) * w).sum(-1)
    limit = float(clip_ratio) * data["hist_scale"].unsqueeze(1)
    return delta.clamp(-limit, limit)


def apply_rectifier(data, delta=None, location_strength=0.0, spread_scale=1.0):
    preds = data["preds"]
    mean = preds.mean(dim=-1)
    residual = preds - mean.unsqueeze(-1)
    corrected_mean = mean
    if delta is not None:
        corrected_mean = mean + float(location_strength) * delta
    return corrected_mean.unsqueeze(-1) + float(spread_scale) * residual


def make_exp(args):
    checkpoint_args = {}
    checkpoint_arg_path = Path(args.ckpt_dir) / "args.json"
    if checkpoint_arg_path.exists():
        with checkpoint_arg_path.open("r", encoding="utf-8") as handle:
            checkpoint_args = json.load(handle)

    def configured(name, default):
        # An explicit diagnostic CLI value wins.  Otherwise reconstruct the
        # process/component configuration saved with the checkpoint; silently
        # falling back to NsDiff here would invalidate HDB/ablation diagnoses.
        return getattr(args, name, checkpoint_args.get(name, default))

    exp = NsDiffForecast(
        model_type=args.model_type or f"NsDiff_{args.dataset_type}_RCLR_EVAL",
        dataset_type=args.dataset_type,
        device=args.device,
        batch_size=int(args.batch_size),
        num_worker=0,
        horizon=int(configured("horizon", 1)),
        pred_len=int(configured("pred_len", 192)),
        windows=int(configured("windows", 168)),
        data_path=str(configured("data_path", "./data")),
        load_pretrain=False,
        no_resume=True,
        use_sigma_y0=False,
        use_local_variance_refinement=bool(
            configured("use_local_variance_refinement", False)
        ),
        local_variance_strength=float(
            configured("local_variance_strength", 0.10)
        ),
        local_variance_kernel=int(configured("local_variance_kernel", 3)),
        local_variance_max_change=float(
            configured("local_variance_max_change", 0.05)
        ),
        forward_process=str(configured("forward_process", "nsdiff")),
        hdb_kappa_terminal=float(configured("hdb_kappa_terminal", 0.35)),
        hdb_variance_terminal=float(
            configured("hdb_variance_terminal", 0.80)
        ),
        hdb_signal_power=float(configured("hdb_signal_power", 1.5)),
        hdb_variance_power=float(configured("hdb_variance_power", 1.0)),
        hdb_history_strength=float(
            configured("hdb_history_strength", 0.15)
        ),
        hdb_history_decay=float(configured("hdb_history_decay", 48.0)),
        hdb_seasonal_strength=float(configured("hdb_seasonal_strength", 0.0)),
        hdb_seasonal_period=int(configured("hdb_seasonal_period", 24)),
        hdb_reverse_variance_mode=str(
            configured("hdb_reverse_variance_mode", "analytic")
        ),
        use_terminal_adapter=0,
        terminal_start_scale=1.0,
        use_prior_bridge=bool(configured("use_prior_bridge", True)),
        prior_bridge_mode=str(configured("prior_bridge_mode", "distributional")),
        prior_bridge_weight=float(configured("prior_bridge_weight", 0.1)),
        prior_bridge_min_eta=float(configured("prior_bridge_min_eta", 0.2)),
        prior_bridge_samples=int(configured("prior_bridge_samples", 4)),
        fast_val=bool(getattr(args, "fast_val", True)),
        fast_test=bool(getattr(args, "fast_test", True)),
        epochs=10,
        patience=5,
        metric_workers=0,
        use_temporal_eps_correction=0,
        use_patch_stc=0,
        use_patch_nsc=0,
        use_fcp_lf=0,
        use_ncc=0,
        use_eps_amp=0,
        use_marginal_consistency=1 if int(args.use_mc) == 1 else 0,
        marginal_consistency_strength=float(args.mc_strength),
        marginal_consistency_norm="channel",
        marginal_consistency_start_ratio=1.0,
        marginal_consistency_x0_smooth=0.0,
        marginal_consistency_time_power=0.0,
        marginal_consistency_final_x0_smooth=0.0,
        use_trajectory_alignment=0,
    )
    exp._setup_run(args.seed)
    exp.diffusion_config.testing.minisample = int(args.minisample)
    exp.run_save_dir = str(Path(args.out_dir))
    load_checkpoint(exp, args.ckpt_dir)
    return exp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260710)
    parser.add_argument("--out_dir", default="diagnostics/paired_rclr_eval")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--fit_batches", type=int, default=8)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--clip_ratio", type=float, default=0.5)
    parser.add_argument("--use_mc", type=int, default=0)
    parser.add_argument("--mc_strength", type=float, default=0.5)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = make_exp(args)

    print("[rclr] collecting training rollouts", flush=True)
    fit_data = collect_rollout_context(
        exp, exp.train_loader, args.eval_seed, max_batches=args.fit_batches
    )
    print("[rclr] collecting validation rollouts", flush=True)
    val_data = collect_rollout_context(exp, exp.val_loader, args.eval_seed + 1)
    print("[rclr] collecting test rollouts", flush=True)
    test_data = collect_rollout_context(exp, exp.test_loader, args.eval_seed + 2)

    split = max(1, int(round(0.75 * fit_data["preds"].shape[0])))
    split = min(split, fit_data["preds"].shape[0] - 1)
    fit_core = _slice_data(fit_data, 0, split)
    fit_cal = _slice_data(fit_data, split, fit_data["preds"].shape[0])
    baseline_cal_crps = fast_ensemble_crps(fit_cal["preds"], fit_cal["truths"])
    baseline_val_crps = fast_ensemble_crps(val_data["preds"], val_data["truths"])
    candidates = []
    for patch_len in (24, 48, 96, 192):
        for ridge in (1.0, 10.0, 100.0):
            calibrator = fit_patch_ridge(fit_core, patch_len=patch_len, ridge=ridge)
            cal_delta = predict_location_delta(
                fit_cal, calibrator, clip_ratio=args.clip_ratio
            )
            val_delta = predict_location_delta(
                val_data, calibrator, clip_ratio=args.clip_ratio
            )
            for strength in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
                cal_pred = apply_rectifier(
                    fit_cal, cal_delta, location_strength=strength, spread_scale=1.0
                )
                val_pred = apply_rectifier(
                    val_data, val_delta, location_strength=strength, spread_scale=1.0
                )
                cal_crps = fast_ensemble_crps(cal_pred, fit_cal["truths"])
                val_crps = fast_ensemble_crps(val_pred, val_data["truths"])
                candidates.append(
                    {
                        "patch_len": patch_len,
                        "ridge": ridge,
                        "location_strength": strength,
                        "cal_crps": cal_crps,
                        "val_crps": val_crps,
                        "selection_score": _robust_selection_score(
                            cal_crps,
                            val_crps,
                            baseline_cal_crps,
                            baseline_val_crps,
                        ),
                        "calibrator": calibrator,
                    }
                )
    best_location = min(candidates, key=lambda item: item["selection_score"])

    cal_delta = predict_location_delta(
        fit_cal, best_location["calibrator"], clip_ratio=args.clip_ratio
    )
    val_delta = predict_location_delta(
        val_data, best_location["calibrator"], clip_ratio=args.clip_ratio
    )
    cal_location_pred = apply_rectifier(
        fit_cal,
        cal_delta,
        location_strength=best_location["location_strength"],
        spread_scale=1.0,
    )
    val_location_pred = apply_rectifier(
        val_data,
        val_delta,
        location_strength=best_location["location_strength"],
        spread_scale=1.0,
    )
    location_cal_crps = fast_ensemble_crps(cal_location_pred, fit_cal["truths"])
    location_val_crps = fast_ensemble_crps(val_location_pred, val_data["truths"])
    spread_candidates = []
    for rho in (0.75, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.5):
        cal_pred = apply_rectifier(
            fit_cal,
            cal_delta,
            location_strength=best_location["location_strength"],
            spread_scale=rho,
        )
        val_pred = apply_rectifier(
            val_data,
            val_delta,
            location_strength=best_location["location_strength"],
            spread_scale=rho,
        )
        cal_crps = fast_ensemble_crps(cal_pred, fit_cal["truths"])
        val_crps = fast_ensemble_crps(val_pred, val_data["truths"])
        spread_candidates.append(
            {
                "rho": rho,
                "cal_crps": cal_crps,
                "val_crps": val_crps,
                "selection_score": _robust_selection_score(
                    cal_crps,
                    val_crps,
                    location_cal_crps,
                    location_val_crps,
                ),
            }
        )
    best_spread = min(spread_candidates, key=lambda item: item["selection_score"])

    # Refit the selected adapter on every available training rollout after all
    # hyperparameters have been selected without looking at test.
    final_calibrator = fit_patch_ridge(
        fit_data,
        patch_len=best_location["patch_len"],
        ridge=best_location["ridge"],
    )

    test_delta = predict_location_delta(
        test_data, final_calibrator, clip_ratio=args.clip_ratio
    )
    test_variants = {
        "baseline": test_data["preds"],
        "location_only": apply_rectifier(
            test_data,
            test_delta,
            location_strength=best_location["location_strength"],
            spread_scale=1.0,
        ),
        "spread_only": apply_rectifier(
            test_data, None, location_strength=0.0, spread_scale=best_spread["rho"]
        ),
        "rclr": apply_rectifier(
            test_data,
            test_delta,
            location_strength=best_location["location_strength"],
            spread_scale=best_spread["rho"],
        ),
    }
    metrics = {
        name: evaluate_tensor_metrics(exp, pred, test_data["truths"])
        for name, pred in test_variants.items()
    }
    baseline = metrics["baseline"]
    deltas = {
        name: {key: value[key] - baseline[key] for key in baseline if key in value}
        for name, value in metrics.items()
        if name != "baseline"
    }

    calibrator_path = out_dir / f"rclr_calibrator_seed{args.seed}.pt"
    torch.save(final_calibrator, calibrator_path)
    result = {
        "checkpoint": str(args.ckpt_dir),
        "dataset_type": args.dataset_type,
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "fit_batches": args.fit_batches,
        "base_sampler": "mc_channel" if int(args.use_mc) == 1 else "baseline",
        "mc_strength": float(args.mc_strength) if int(args.use_mc) == 1 else 0.0,
        "fit_examples": int(fit_data["preds"].shape[0]),
        "fit_core_examples": int(fit_core["preds"].shape[0]),
        "fit_cal_examples": int(fit_cal["preds"].shape[0]),
        "baseline_cal_fast_crps": baseline_cal_crps,
        "baseline_val_fast_crps": baseline_val_crps,
        "best_location": {
            key: best_location[key]
            for key in (
                "patch_len",
                "ridge",
                "location_strength",
                "cal_crps",
                "val_crps",
                "selection_score",
            )
        },
        "best_spread": best_spread,
        "test_metrics": metrics,
        "delta_vs_baseline": deltas,
        "calibrator_path": str(calibrator_path),
    }
    out_path = out_dir / f"paired_rclr_seed{args.seed}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[rclr] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
