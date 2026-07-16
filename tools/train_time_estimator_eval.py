"""Train a compact temporal noise-time estimator and compare one/two-pass alignment."""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torch_timeseries.utils.reproduce import reproducible

from src.layer.continuous_time_alignment import (
    TemporalTimeEstimator,
    effective_time_from_anchor,
    temporal_time_features,
)
from src.layer.nsdiff_utils import p_sample_loop_pe
from tools.diagnose_temporal_error_sources_gx import sampler_args
from tools.paired_rclr_eval import make_exp
from tools.train_rollout_crps_adapter import prepare_batch


def reset_flags(exp):
    exp.use_continuous_time_alignment = 0
    exp.use_marginal_consistency = 0
    exp.use_trajectory_alignment = 0
    exp.use_rollout_crps_adapter = 0
    exp.use_rclr_v1 = 0
    exp.use_temporal_eps_correction = 0
    exp.use_patch_stc = 0
    exp.use_patch_nsc = 0
    exp.use_fcp_lf = 0
    exp.use_ncc = 0
    exp.use_eps_amp = 0
    exp.use_ns_correction = False


def set_mc(exp, strength):
    reset_flags(exp)
    exp.use_marginal_consistency = 1
    exp.marginal_consistency_strength = float(strength)
    exp.marginal_consistency_norm = "channel"
    exp.marginal_consistency_start_ratio = 1.0
    exp.marginal_consistency_x0_smooth = 0.0
    exp.marginal_consistency_time_power = 0.0
    exp.marginal_consistency_final_x0_smooth = 0.0
    exp.marginal_consistency_ensemble_strength = 0.0


def set_alignment(exp, mode, strength, max_shift, estimator=None):
    reset_flags(exp)
    exp.use_continuous_time_alignment = 1
    exp.continuous_time_alignment_mode = str(mode)
    exp.continuous_time_alignment_strength = float(strength)
    exp.continuous_time_alignment_max_shift = float(max_shift)
    if estimator is not None:
        exp.continuous_time_estimator = estimator


def evaluate(exp, seed):
    reproducible(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    return exp._evaluate(exp.test_loader)


def delta(metrics, reference):
    return {key: metrics[key] - reference[key] for key in reference if key in metrics}


@torch.no_grad()
def collect_time_examples(exp, num_batches, seed, max_shift):
    features_all = []
    nominal_all = []
    target_all = []
    reproducible(int(seed))
    for batch_index, batch in enumerate(exp.train_loader):
        if batch_index >= int(num_batches):
            break
        batch_x, batch_x_mark, _truth, _history, prior, gx = prepare_batch(exp, batch)
        torch.manual_seed(int(seed) + batch_index)
        torch.cuda.manual_seed_all(int(seed) + batch_index)
        sequence = p_sample_loop_pe(
            *sampler_args(exp, batch_x, batch_x_mark, prior, gx),
            terminal_adapter=exp.terminal_adapter,
            terminal_start_scale=exp._terminal_start_scale_value,
            prior_terminal_bridge=exp.prior_terminal_bridge,
        )
        # Distil the two-pass teacher: its final first-pass endpoint is the
        # stable anchor used to infer the effective time of every earlier state.
        # Using ground truth here would mix forecast error into diffusion-time
        # error and drives most labels to the positive clipping boundary.
        anchor = sequence[-1].detach()
        T = exp.model.num_timesteps
        for t in range(T):
            state = sequence[T - 1 - t]
            features = temporal_time_features(state, prior, gx, t, T)
            target = effective_time_from_anchor(
                state, anchor, prior, gx, t,
                exp.model.alphas_cumprod, exp.model.betas_bar,
                max_shift=max_shift,
            )
            nominal = torch.full_like(target, float(t))
            features_all.append(features.cpu())
            nominal_all.append(nominal.cpu())
            target_all.append(target.cpu())
        print(f"[time-estimator] collected batch {batch_index + 1}/{num_batches}", flush=True)
    return (
        torch.cat(features_all),
        torch.cat(nominal_all),
        torch.cat(target_all),
    )


def train_estimator(features, nominal, target, hidden, max_shift, epochs, lr, seed, device):
    reproducible(int(seed))
    count = features.shape[0]
    permutation = torch.randperm(count)
    split = int(round(0.8 * count))
    train_idx = permutation[:split]
    holdout_idx = permutation[split:]
    mean = features[train_idx].mean(dim=0)
    std = features[train_idx].std(dim=0, unbiased=False).clamp_min(1e-5)
    estimator = TemporalTimeEstimator(hidden=hidden, max_shift=max_shift).to(device)
    estimator.set_normalization(mean.to(device), std.to(device))
    optimizer = torch.optim.AdamW(estimator.parameters(), lr=float(lr), weight_decay=1e-4)
    best_state = None
    best_holdout = float("inf")
    history = []
    batch_size = 256
    for epoch in range(int(epochs)):
        estimator.train()
        order = train_idx[torch.randperm(train_idx.numel())]
        total_loss = 0.0
        seen = 0
        for start in range(0, order.numel(), batch_size):
            idx = order[start:start + batch_size]
            x = features[idx].to(device)
            n = nominal[idx].to(device)
            y = target[idx].to(device)
            prediction = estimator(x, n)
            loss = F.smooth_l1_loss(prediction, y, beta=0.5)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * idx.numel()
            seen += idx.numel()
        estimator.eval()
        with torch.no_grad():
            hold_prediction = estimator(
                features[holdout_idx].to(device), nominal[holdout_idx].to(device)
            )
            hold_mae = float(
                (hold_prediction - target[holdout_idx].to(device)).abs().mean()
            )
            train_mae = float(
                (
                    estimator(features[train_idx].to(device), nominal[train_idx].to(device))
                    - target[train_idx].to(device)
                ).abs().mean()
            )
        history.append({
            "epoch": epoch + 1,
            "loss": total_loss / max(seen, 1),
            "train_mae": train_mae,
            "holdout_mae": hold_mae,
        })
        if hold_mae < best_holdout:
            best_holdout = hold_mae
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in estimator.state_dict().items()
            }
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(
                f"[time-estimator] epoch {epoch + 1}/{epochs} "
                f"train_mae={train_mae:.4f} holdout_mae={hold_mae:.4f}",
                flush=True,
            )
    estimator.load_state_dict(best_state)
    estimator.eval()
    return estimator, history, best_holdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--out_dir", default="diagnostics/continuous_time_alignment")
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260717)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--minisample", type=int, default=10)
    parser.add_argument("--train_batches", type=int, default=12)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--max_shift", type=float, default=4.0)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mc_strength", type=float, default=0.5)
    parser.add_argument("--strength_grid", default="0,0.25,0.5,1.0")
    parser.add_argument(
        "--full_test", action="store_true",
        help="Evaluate every Test window instead of the 8-window fast protocol.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.fast_val = True
    args.fast_test = not args.full_test
    exp = make_exp(args)
    exp.diffusion_config.testing.minisample = int(args.minisample)
    for module in (exp.model, exp.cond_pred_model, exp.cond_pred_model_g):
        module.eval()

    features, nominal, target = collect_time_examples(
        exp, args.train_batches, args.seed + 101, args.max_shift
    )
    estimator, history, holdout_mae = train_estimator(
        features, nominal, target,
        args.hidden, args.max_shift, args.epochs, args.lr,
        args.seed + 202, exp.device,
    )
    estimator_path = out_dir / "temporal_time_estimator.pth"
    torch.save(estimator.state_dict(), estimator_path)

    strengths = [float(x) for x in args.strength_grid.split(",") if x.strip()]
    reset_flags(exp)
    baseline = evaluate(exp, args.eval_seed)
    set_mc(exp, args.mc_strength)
    mc = evaluate(exp, args.eval_seed)

    two_pass = []
    estimator_results = []
    for strength in strengths:
        set_alignment(exp, "two_pass", strength, args.max_shift)
        metrics = evaluate(exp, args.eval_seed)
        two_pass.append({
            "strength": strength,
            "metrics": metrics,
            "delta_minus_baseline": delta(metrics, baseline),
            "delta_minus_mc": delta(metrics, mc),
        })
        set_alignment(exp, "estimator", strength, args.max_shift, estimator)
        metrics = evaluate(exp, args.eval_seed)
        estimator_results.append({
            "strength": strength,
            "metrics": metrics,
            "delta_minus_baseline": delta(metrics, baseline),
            "delta_minus_mc": delta(metrics, mc),
        })

    result = {
        "protocol": {
            "checkpoint": args.ckpt_dir,
            "split": "test",
            "fast_test": bool(args.fast_test),
            "paired_eval_seed": args.eval_seed,
            "forecast_samples": 100,
            "minisample": args.minisample,
            "time_features": [
                "nominal_time", "low_frequency_energy",
                "high_frequency_energy", "lag24_periodicity",
            ],
            "max_shift": args.max_shift,
        },
        "time_label_summary": {
            "count": int(target.numel()),
            "mean_delta": float((target - nominal).mean()),
            "mae_delta": float((target - nominal).abs().mean()),
            "holdout_time_mae": holdout_mae,
        },
        "train_history": history,
        "estimator_path": str(estimator_path),
        "baseline": baseline,
        "mc": mc,
        "two_pass": two_pass,
        "one_pass_estimator": estimator_results,
        "test_oracle": {
            "two_pass": min(two_pass, key=lambda x: x["metrics"]["crps"]),
            "one_pass_estimator": min(
                estimator_results, key=lambda x: x["metrics"]["crps"]
            ),
        },
    }
    out_path = out_dir / "continuous_time_alignment_test.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[time-estimator] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
