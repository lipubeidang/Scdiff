"""Train a sample-conditioned NSR center/dispersion gate with CRPS.

The frozen Baseline and NSR ensembles are paired by random seed.  A small
shared gate uses only inference-visible ensemble statistics, horizon, and
channel to choose center strength and residual recovery for every forecast
position.  Test truths are never used for fitting or model selection.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.layer.exposure_response_alignment import ExposureResponseAdapter
from tools.eval_exposure_response_hybrid import score
from tools.eval_nsr_conditional_dispersion import element_crps_terms
from tools.paired_rclr_eval import collect_rollout_context, make_exp
from tools.train_exposure_response_alignment import set_eval_mode


class ConditionalNSRGate(nn.Module):
    def __init__(self, feature_dim, hidden, max_offset_ratio=0.0):
        super().__init__()
        self.max_offset_ratio = float(max_offset_ratio)
        if int(hidden) > 0:
            self.net = nn.Sequential(
                nn.Linear(feature_dim, int(hidden)),
                nn.SiLU(),
                nn.Linear(int(hidden), int(hidden)),
                nn.SiLU(),
                nn.Linear(int(hidden), 3),
            )
        else:
            self.net = nn.Linear(feature_dim, 3)
        last = self.net[-1] if isinstance(self.net, nn.Sequential) else self.net
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        # center raw=0 -> weight 1.0; residual raw=4 -> weight 0.982.
        with torch.no_grad():
            last.bias[1] = 4.0

    def forward(self, features):
        raw = self.net(features)
        center_weight = 0.25 + 1.5 * torch.sigmoid(raw[..., 0])
        residual_weight = torch.sigmoid(raw[..., 1])
        offset_ratio = self.max_offset_ratio * torch.tanh(raw[..., 2])
        return center_weight, residual_weight, offset_ratio


def raw_features(baseline, corrected, context=None):
    base_mean = baseline.mean(dim=-1)
    corr_mean = corrected.mean(dim=-1)
    base_std = baseline.std(dim=-1, unbiased=False).clamp_min(1e-4)
    corr_std = corrected.std(dim=-1, unbiased=False).clamp_min(1e-4)
    base_residual = baseline - base_mean.unsqueeze(-1)
    corr_residual = corrected - corr_mean.unsqueeze(-1)
    correlation = (
        (base_residual * corr_residual).mean(dim=-1)
        / (base_std * corr_std).clamp_min(1e-4)
    ).clamp(-1.0, 1.0)
    delta = corr_mean - base_mean
    scale = base_std.clamp_min(1e-4)
    continuous = torch.stack(
        [
            base_mean,
            corr_mean,
            delta / scale,
            delta.abs() / scale,
            base_std.log(),
            corr_std.log(),
            (corr_std / scale).clamp(0.0, 4.0),
            correlation,
            base_residual.abs().mean(dim=-1) / scale,
            corr_residual.abs().mean(dim=-1) / scale,
        ],
        dim=-1,
    )
    _, horizon, channels, _ = continuous.shape
    h = torch.linspace(-1.0, 1.0, horizon, dtype=continuous.dtype)
    h = h.view(1, horizon, 1, 1).expand(continuous.shape[0], -1, channels, -1)
    h_sin = torch.sin(torch.pi * h)
    h_cos = torch.cos(torch.pi * h)
    channel = torch.eye(channels, dtype=continuous.dtype)
    channel = channel.view(1, 1, channels, channels).expand(
        continuous.shape[0], horizon, -1, -1
    )
    features = [continuous, h, h_sin, h_cos, channel]
    if context is not None:
        hist_scale = context["hist_scale"]
        if hist_scale.ndim == 2:
            hist_scale = hist_scale.unsqueeze(1)
        hist_scale = hist_scale.expand(-1, horizon, -1).clamp_min(1e-4)
        anchor = context["anchor"]
        trend = context["trend"]
        last = context["last"]
        gx = context["gx"].clamp_min(1e-6)
        conditional = torch.stack(
            [
                (anchor - base_mean) / hist_scale,
                (anchor - corr_mean) / hist_scale,
                (trend - base_mean) / hist_scale,
                (last - base_mean) / hist_scale,
                hist_scale.log(),
                gx.log(),
                gx.sqrt() / base_std,
            ],
            dim=-1,
        )
        features.append(conditional)
    return torch.cat(features, dim=-1)


def normalize_features(features, mean=None, std=None):
    if mean is None:
        mean = features.reshape(-1, features.shape[-1]).mean(dim=0)
    if std is None:
        std = features.reshape(-1, features.shape[-1]).std(
            dim=0, unbiased=False
        ).clamp_min(1e-4)
    return (features - mean) / std, mean, std


def components(baseline, corrected, truths, features):
    base_mean = baseline.mean(dim=-1)
    corr_mean = corrected.mean(dim=-1)
    return {
        "features": features.reshape(-1, features.shape[-1]),
        "base_mean": base_mean.reshape(-1),
        "base_std": baseline.std(dim=-1, unbiased=False).clamp_min(1e-4).reshape(-1),
        "center_delta": (corr_mean - base_mean).reshape(-1),
        "base_residual": (baseline - base_mean.unsqueeze(-1)).reshape(
            -1, baseline.shape[-1]
        ),
        "corr_residual": (corrected - corr_mean.unsqueeze(-1)).reshape(
            -1, corrected.shape[-1]
        ),
        "truth": truths.reshape(-1),
        "shape": truths.shape,
    }


def prediction_from_outputs(data, center_weight, residual_weight, offset_ratio):
    center = (
        data["base_mean"]
        + center_weight * data["center_delta"]
        + offset_ratio * data["base_std"]
    )
    residual = (
        residual_weight.unsqueeze(-1) * data["base_residual"]
        + (1.0 - residual_weight).unsqueeze(-1) * data["corr_residual"]
    )
    return center.unsqueeze(-1) + residual


def empirical_crps(prediction, truth):
    a = (prediction - truth.unsqueeze(-1)).abs().mean(dim=-1)
    ordered = prediction.sort(dim=-1).values
    m = ordered.shape[-1]
    coeff = torch.arange(1, m + 1, dtype=prediction.dtype, device=prediction.device)
    coeff = 2.0 * coeff - float(m) - 1.0
    d = (ordered * coeff).sum(dim=-1) / float(m * m)
    return (a - d).mean()


@torch.no_grad()
def predict_flat(model, data, device, chunk_size=32768):
    model.eval()
    predictions = []
    center_weights = []
    residual_weights = []
    offset_ratios = []
    for start in range(0, data["features"].shape[0], int(chunk_size)):
        end = min(data["features"].shape[0], start + int(chunk_size))
        features = data["features"][start:end].to(device)
        center_weight, residual_weight, offset_ratio = model(features)
        part = {
            key: value[start:end].to(device)
            for key, value in data.items()
            if key not in ("features", "shape")
        }
        predictions.append(
            prediction_from_outputs(
                part, center_weight, residual_weight, offset_ratio
            ).cpu()
        )
        center_weights.append(center_weight.cpu())
        residual_weights.append(residual_weight.cpu())
        offset_ratios.append(offset_ratio.cpu())
    return (
        torch.cat(predictions),
        torch.cat(center_weights),
        torch.cat(residual_weights),
        torch.cat(offset_ratios),
    )


def fast_score(model, data, device):
    prediction, center_weight, residual_weight, offset_ratio = predict_flat(
        model, data, device
    )
    return {
        "crps": float(empirical_crps(prediction, data["truth"])),
        "center_weight_mean": float(center_weight.mean()),
        "center_weight_std": float(center_weight.std(unbiased=False)),
        "residual_weight_mean": float(residual_weight.mean()),
        "residual_weight_std": float(residual_weight.std(unbiased=False)),
        "offset_ratio_mean": float(offset_ratio.mean()),
        "offset_ratio_std": float(offset_ratio.std(unbiased=False)),
    }


def robust_score(cal_crps, val_crps, cal_base, val_base):
    rel_cal = (float(cal_crps) - float(cal_base)) / max(float(cal_base), 1e-8)
    rel_val = (float(val_crps) - float(val_base)) / max(float(val_base), 1e-8)
    return 0.5 * (rel_cal + rel_val) + 0.5 * max(rel_cal, rel_val)


def train_one(train, cal, val, config, device, seed):
    torch.manual_seed(int(seed))
    model = ConditionalNSRGate(
        train["features"].shape[-1],
        config["hidden"],
        max_offset_ratio=config["max_offset_ratio"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    n = train["features"].shape[0]
    best = None
    history = []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        generator = torch.Generator().manual_seed(int(seed) + epoch)
        order = torch.randperm(n, generator=generator)
        for start in range(0, n, config["batch_size"]):
            index = order[start : start + config["batch_size"]]
            features = train["features"][index].to(device)
            batch = {
                key: value[index].to(device)
                for key, value in train.items()
                if key not in ("features", "shape")
            }
            center_weight, residual_weight, offset_ratio = model(features)
            prediction = prediction_from_outputs(
                batch, center_weight, residual_weight, offset_ratio
            )
            loss = empirical_crps(prediction, batch["truth"])
            loss = loss + float(config["identity_weight"]) * (
                (center_weight - 1.0).square().mean()
                + (residual_weight - 1.0).square().mean()
                + offset_ratio.square().mean()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        if epoch == 1 or epoch % config["eval_every"] == 0 or epoch == config["epochs"]:
            cal_metrics = fast_score(model, cal, device)
            val_metrics = fast_score(model, val, device)
            selection_score = robust_score(
                cal_metrics["crps"],
                val_metrics["crps"],
                config["cal_base"],
                config["val_base"],
            )
            row = {
                "epoch": epoch,
                "selection_score": selection_score,
                "cal": cal_metrics,
                "validation": val_metrics,
            }
            history.append(row)
            if best is None or selection_score < best["selection_score"]:
                best = {**row, "state_dict": copy.deepcopy(model.state_dict())}
    model.load_state_dict(best["state_dict"])
    return model, best, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--paired_cache", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260901)
    parser.add_argument("--fit_batches", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--max_ratio", type=float, default=2.0)
    parser.add_argument("--strength", type=float, default=0.5)
    parser.add_argument("--gate_hidden_grid", default="0,16,32")
    parser.add_argument("--weight_decay_grid", default="0.0001,0.001")
    parser.add_argument("--identity_weight_grid", default="0,0.001,0.01")
    parser.add_argument("--max_offset_ratio_grid", default="0,0.1,0.25,0.5")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--gate_batch_size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument(
        "--disable_pridge",
        action="store_true",
        help="Disable PriorTerminalBridge for a pure-NSR ablation.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.fit_batches = int(args.fit_batches)
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.mc_strength = 0.0
    args.fast_val = True
    args.fast_test = True
    if args.disable_pridge:
        args.use_prior_bridge = False
    exp = make_exp(args)
    adapter = ExposureResponseAdapter(
        exp.dataset.num_features, hidden=args.hidden, max_ratio=args.max_ratio
    ).to(exp.device)
    adapter.load_state_dict(torch.load(args.adapter_path, map_location=exp.device))
    adapter.eval()

    cache_path = Path(args.paired_cache)
    paired = torch.load(cache_path, map_location="cpu")

    def configure(enabled):
        set_eval_mode(exp, adapter, enabled, args.strength if enabled else 0.0)
        exp.exposure_response_active_steps = ",".join(
            str(t) for t in range(1, exp.model.num_timesteps)
        )

    desired_fit_cases = int(args.fit_batches) * int(args.batch_size)
    if (
        "baseline_fit" not in paired
        or int(paired["baseline_fit"].shape[0]) < desired_fit_cases
    ):
        configure(False)
        baseline_fit = collect_rollout_context(
            exp, exp.train_loader, args.eval_seed, max_batches=args.fit_batches
        )
        configure(True)
        corrected_fit = collect_rollout_context(
            exp, exp.train_loader, args.eval_seed, max_batches=args.fit_batches
        )
        paired.update(
            {
                "baseline_fit": baseline_fit["preds"],
                "corrected_fit": corrected_fit["preds"],
                "truth_fit": baseline_fit["truths"],
            }
        )
        torch.save(paired, cache_path)
        print(f"[nsr-gate] added fit rollouts to {cache_path}", flush=True)

    context_names = ("anchor", "gx", "trend", "last", "hist_scale")
    if (
        any(f"{name}_fit" not in paired for name in context_names)
        or int(paired["anchor_fit"].shape[0]) != int(paired["baseline_fit"].shape[0])
    ):
        configure(False)
        context_fit = collect_rollout_context(
            exp, exp.train_loader, args.eval_seed, max_batches=args.fit_batches
        )
        context_val = collect_rollout_context(
            exp, exp.val_loader, args.eval_seed + 101, max_batches=-1
        )
        context_test = collect_rollout_context(
            exp, exp.test_loader, args.eval_seed + 102, max_batches=-1
        )
        for split_name, context_data, expected_truth in (
            ("fit", context_fit, paired["truth_fit"]),
            ("val", context_val, paired["truth_val"]),
            ("test", context_test, paired["truth_test"]),
        ):
            if context_data["truths"].shape != expected_truth.shape or not torch.allclose(
                context_data["truths"], expected_truth, atol=1e-5, rtol=1e-5
            ):
                raise RuntimeError(
                    f"{split_name} context order does not match paired prediction cache"
                )
            for name in context_names:
                paired[f"{name}_{split_name}"] = context_data[name]
        torch.save(paired, cache_path)
        print(f"[nsr-gate] added inference context to {cache_path}", flush=True)

    def context(split_name):
        return {name: paired[f"{name}_{split_name}"] for name in context_names}

    fit_features = raw_features(
        paired["baseline_fit"], paired["corrected_fit"], context("fit")
    )
    n_cases = fit_features.shape[0]
    split = max(1, min(n_cases - 1, int(round(0.75 * n_cases))))
    normalized_fit, feature_mean, feature_std = normalize_features(fit_features[:split])
    normalized_all_fit, _, _ = normalize_features(
        fit_features, feature_mean, feature_std
    )
    val_features, _, _ = normalize_features(
        raw_features(
            paired["baseline_val"], paired["corrected_val"], context("val")
        ),
        feature_mean,
        feature_std,
    )
    test_features, _, _ = normalize_features(
        raw_features(
            paired["baseline_test"], paired["corrected_test"], context("test")
        ),
        feature_mean,
        feature_std,
    )

    all_fit = components(
        paired["baseline_fit"], paired["corrected_fit"], paired["truth_fit"],
        normalized_all_fit,
    )
    positions_per_case = paired["truth_fit"].shape[1] * paired["truth_fit"].shape[2]
    split_position = split * positions_per_case
    train = {
        key: (value[:split_position] if key != "shape" else None)
        for key, value in all_fit.items()
    }
    cal = {
        key: (value[split_position:] if key != "shape" else None)
        for key, value in all_fit.items()
    }
    val = components(
        paired["baseline_val"], paired["corrected_val"], paired["truth_val"],
        val_features,
    )
    test = components(
        paired["baseline_test"], paired["corrected_test"], paired["truth_test"],
        test_features,
    )

    def baseline_flat_crps(data):
        prediction = data["base_mean"].unsqueeze(-1) + data["base_residual"]
        return float(empirical_crps(prediction, data["truth"]))

    cal_base = baseline_flat_crps(cal)
    val_base = baseline_flat_crps(val)
    configs = []
    for hidden in [int(v) for v in args.gate_hidden_grid.split(",") if v.strip()]:
        for weight_decay in [
            float(v) for v in args.weight_decay_grid.split(",") if v.strip()
        ]:
            for identity_weight in [
                float(v) for v in args.identity_weight_grid.split(",") if v.strip()
            ]:
                for max_offset_ratio in [
                    float(v)
                    for v in args.max_offset_ratio_grid.split(",")
                    if v.strip()
                ]:
                    configs.append(
                        {
                            "hidden": hidden,
                            "weight_decay": weight_decay,
                            "identity_weight": identity_weight,
                            "max_offset_ratio": max_offset_ratio,
                            "epochs": args.epochs,
                            "batch_size": args.gate_batch_size,
                            "lr": args.lr,
                            "eval_every": args.eval_every,
                            "cal_base": cal_base,
                            "val_base": val_base,
                        }
                    )

    trials = []
    best_trial = None
    best_model = None
    for trial_index, config in enumerate(configs):
        model, best, history = train_one(
            train, cal, val, config, exp.device, args.seed * 1000 + trial_index
        )
        serializable_best = {key: value for key, value in best.items() if key != "state_dict"}
        trial = {
            "config": config,
            "best": serializable_best,
            "history": history,
        }
        trials.append(trial)
        if best_trial is None or best["selection_score"] < best_trial["selection_score"]:
            best_trial = {**best, "config": config}
            best_model = model
        print(
            f"[nsr-gate] trial {trial_index + 1}/{len(configs)} "
            f"score={best['selection_score']:.6f} val={best['validation']['crps']:.6f}",
            flush=True,
        )

    test_flat, center_weight, residual_weight, offset_ratio = predict_flat(
        best_model, test, exp.device
    )
    test_prediction = test_flat.reshape(*paired["truth_test"].shape, -1)
    test_metrics = score(exp, test_prediction, paired["truth_test"])
    baseline_test_metrics = score(exp, paired["baseline_test"], paired["truth_test"])
    raw_corrected_metrics = score(exp, paired["corrected_test"], paired["truth_test"])
    hard_prediction = (
        paired["corrected_test"].mean(dim=-1, keepdim=True)
        + paired["baseline_test"]
        - paired["baseline_test"].mean(dim=-1, keepdim=True)
    )
    hard_metrics = score(exp, hard_prediction, paired["truth_test"])
    relative_improvement = (
        baseline_test_metrics["fast_crps"] - test_metrics["fast_crps"]
    ) / baseline_test_metrics["fast_crps"]
    state_path = out_dir / "conditional_nsr_gate.pth"
    torch.save(
        {
            "state_dict": best_model.state_dict(),
            "feature_mean": feature_mean,
            "feature_std": feature_std,
            "config": best_trial["config"],
        },
        state_path,
    )
    result = {
        "protocol": {
            "fit_cases": n_cases,
            "fit_core_cases": split,
            "fit_calibration_cases": n_cases - split,
            "test_truth_used_for_selection": False,
            "target_relative_improvement": 0.04,
            "target_test_crps": baseline_test_metrics["fast_crps"] * 0.96,
        },
        "best_trial": {
            key: value for key, value in best_trial.items() if key != "state_dict"
        },
        "test": {
            "baseline": baseline_test_metrics,
            "raw_nsr": raw_corrected_metrics,
            "hard_baseline_residual": hard_metrics,
            "conditional_gate": test_metrics,
            "relative_crps_improvement": relative_improvement,
            "target_reached": relative_improvement >= 0.04,
            "center_weight_mean": float(center_weight.mean()),
            "center_weight_std": float(center_weight.std(unbiased=False)),
            "residual_weight_mean": float(residual_weight.mean()),
            "residual_weight_std": float(residual_weight.std(unbiased=False)),
            "offset_ratio_mean": float(offset_ratio.mean()),
            "offset_ratio_std": float(offset_ratio.std(unbiased=False)),
        },
        "trials": trials,
        "gate_path": str(state_path),
    }
    out_path = out_dir / "conditional_nsr_gate.json"
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result["test"], indent=2), flush=True)
    print(f"[nsr-gate] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
