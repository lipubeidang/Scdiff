"""Train and evaluate paired denoiser-response alignment for NsDiff.

The base NsDiff is frozen.  Training couples a free reverse trajectory and a
correct posterior trajectory with the same Gaussian innovations.  The adapter
learns the difference between the denoiser's x0 response on the two states,
which directly targets the extra response error caused by train--test state
mismatch rather than fitting the future label as a new forecaster.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torch_timeseries.utils.reproduce import reproducible

from src.layer.exposure_response_alignment import (
    ExposureResponseAdapter,
    clean_estimate,
)
from src.layer.nsdiff_utils import EPS, calc_gammas
from tools.diagnose_teacher_forced_reverse_error import (
    _residual_ratio,
    _rms,
    _true_posterior,
    forward_state,
)
from tools.paired_rclr_eval import _conditional_anchor, make_exp


def prepare_batch(exp, batch):
    batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
    batch_x = batch_x.to(exp.device).float()
    batch_y = batch_y.to(exp.device).float()
    batch_x_mark = batch_x_mark.to(exp.device).float()
    batch_y_mark = batch_y_mark.to(exp.device).float()
    prior, gx = _conditional_anchor(exp, batch_x, batch_x_mark, batch_y_mark)
    if hasattr(exp, "_diffusion_prior_mean"):
        prior = exp._diffusion_prior_mean(prior, batch_x)
    f_dim = -1 if exp.args.features == "MS" else 0
    truth = batch_y[:, -exp.pred_len:, f_dim:]
    history = batch_x[:, :, f_dim:]
    return batch_x, batch_x_mark, truth, history, prior, gx


def freeze_base(exp):
    for module in (exp.model, exp.cond_pred_model, exp.cond_pred_model_g):
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    bridge = getattr(exp, "prior_terminal_bridge", None)
    if bridge is not None:
        bridge.eval()
        for parameter in bridge.parameters():
            parameter.requires_grad_(False)


@torch.no_grad()
def paired_terminal_start(exp, truth, prior, gx, rollout_start="exact"):
    """Build a coupled terminal pair.

    ``exact`` isolates intermediate reverse-chain exposure bias after PRIDGE's
    terminal problem has already been removed. ``pridge`` additionally trains
    against residual terminal mismatch and is kept only as an ablation.
    """
    t = int(exp.model.num_timesteps) - 1
    innovation = torch.randn_like(truth)
    exact = forward_state(exp, truth, prior, gx, t, innovation)
    if str(rollout_start).strip().lower() == "exact":
        rollout = exact.clone()
    else:
        terminal_scale = float(getattr(exp, "_terminal_start_scale_value", 1.0))
        terminal_variance = terminal_scale ** 2 * gx
        prior_state = prior + terminal_variance.clamp_min(EPS).sqrt() * innovation
        bridge = getattr(exp, "prior_terminal_bridge", None)
        if bridge is not None:
            rollout = bridge(prior_state, prior, terminal_variance)
        elif getattr(exp, "terminal_adapter", None) is not None:
            rollout = prior_state + exp.terminal_adapter(prior_state, prior, gx)
        else:
            rollout = prior_state
    return exact, rollout


def learned_mean(exp, state, x0_used, prior, gx, t_tensor):
    if str(getattr(exp.model, "forward_process", "nsdiff")) == "history_decoupled":
        from src.layer.history_decoupled_bridge import (
            posterior_history_decoupled,
        )
        mean, _variance = posterior_history_decoupled(
            x0_used, state, prior, gx, t_tensor, exp.model
        )
        return mean
    gamma_0, gamma_1, gamma_2 = calc_gammas(
        exp.model.alphas,
        exp.model.alphas_cumprod,
        exp.model.alphas_cumprod_sum,
        exp.model.alphas_cumprod_prev,
        exp.model.alphas_cumprod_sum_prev,
        exp.model.betas_tilde_m_1,
        exp.model.betas_bar_m_1,
        gx,
        gx,
        t_tensor,
    )
    return gamma_0 * x0_used + gamma_1 * state + gamma_2 * prior


def response_pair(exp, batch_x, batch_x_mark, state, prior, gx, t):
    with torch.no_grad():
        return clean_estimate(
            exp.model,
            batch_x,
            batch_x_mark,
            state,
            prior,
            gx,
            t,
            exp.model.one_minus_alphas_bar_sqrt,
            exp.model.betas_bar,
        )


def adapter_update(
    exp,
    adapter,
    optimizer,
    history,
    rollout_state,
    exact_state,
    previous_rollout_x0,
    previous_exact_x0,
    prior,
    gx,
    batch_x,
    batch_x_mark,
    truth,
    t,
    identity_weight,
    target_mode,
    group_size=1,
    state_weight=0.0,
):
    rollout_x0, rollout_eps, rollout_sigma, t_tensor = response_pair(
        exp, batch_x, batch_x_mark, rollout_state, prior, gx, t
    )
    exact_x0, exact_eps, _exact_sigma, _ = response_pair(
        exp, batch_x, batch_x_mark, exact_state, prior, gx, t
    )
    scale = gx.clamp_min(EPS).sqrt()
    if str(target_mode) == "truth":
        target_error = (truth - rollout_x0) / scale
        exact_target = ((truth - exact_x0) / scale).clamp(
            -adapter.max_ratio, adapter.max_ratio
        )
    else:
        target_error = (exact_x0 - rollout_x0) / scale
        exact_target = torch.zeros_like(target_error)
    target = target_error.clamp(-adapter.max_ratio, adapter.max_ratio)
    prediction = adapter.normalized_delta(
        history,
        rollout_state.detach(),
        rollout_x0.detach(),
        rollout_eps.detach(),
        previous_rollout_x0,
        prior,
        gx,
        t,
        exp.model.num_timesteps,
    )
    identity_prediction = adapter.normalized_delta(
        history,
        exact_state.detach(),
        exact_x0.detach(),
        exact_eps.detach(),
        previous_exact_x0,
        prior,
        gx,
        t,
        exp.model.num_timesteps,
    )

    def group_center(value):
        """Pool one shared correction for each free-running trajectory group."""
        size = max(1, int(group_size))
        if size == 1:
            return value
        if value.shape[0] % size != 0:
            raise ValueError(
                f"training batch {value.shape[0]} is not divisible by "
                f"train_group_size={size}"
            )
        cases = value.shape[0] // size
        grouped = value.reshape(cases, size, *value.shape[1:])
        shared = grouped.mean(dim=1, keepdim=True)
        return shared.expand_as(grouped).reshape_as(value)

    # The deployed adapter applies one location correction to all stochastic
    # trajectories of a forecast case.  Pool the training target and prediction
    # the same way so training sees the same state distribution as inference.
    prediction = group_center(prediction)
    identity_prediction = group_center(identity_prediction)
    target = group_center(target)
    exact_target = group_center(exact_target)
    response_loss = F.smooth_l1_loss(prediction, target, beta=0.1)
    if str(target_mode) == "truth":
        identity_loss = F.smooth_l1_loss(
            identity_prediction, exact_target, beta=0.1
        )
    else:
        identity_loss = identity_prediction.square().mean()
    late_weight = 0.25 + 0.75 * (
        1.0 - float(t) / float(max(exp.model.num_timesteps - 1, 1))
    )
    corrected_x0_train = rollout_x0 + prediction * scale
    if float(state_weight) > 0.0 and int(t) > 0:
        rollout_mean = learned_mean(
            exp, rollout_state, corrected_x0_train, prior, gx, t_tensor
        )
        with torch.no_grad():
            exact_mean, _exact_variance = _true_posterior(
                exp, exact_state, truth, prior, gx, t
            )
        # This is the exposure-bias objective: after consuming a free-running
        # Y_t, align the next state Y_{t-1} with the state distribution used in
        # denoiser training.  Center pooling leaves ensemble residuals intact.
        state_error = group_center((rollout_mean - exact_mean) / scale)
        state_loss = F.smooth_l1_loss(
            state_error, torch.zeros_like(state_error), beta=0.1
        )
    else:
        state_loss = response_loss.new_zeros(())
    loss = (
        late_weight * response_loss
        + float(identity_weight) * identity_loss
        + float(state_weight) * state_loss
    )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
    optimizer.step()

    with torch.no_grad():
        corrected_prediction = adapter.normalized_delta(
            history,
            rollout_state,
            rollout_x0,
            rollout_eps,
            previous_rollout_x0,
            prior,
            gx,
            t,
            exp.model.num_timesteps,
        )
        corrected_prediction = group_center(corrected_prediction)
        corrected_x0 = rollout_x0 + corrected_prediction * scale
        target_rms = float(_rms(target))
        reference_x0 = truth if str(target_mode) == "truth" else exact_x0
        before_rms = float(_rms((reference_x0 - rollout_x0) / scale))
        after_rms = float(_rms((reference_x0 - corrected_x0) / scale))
        clipped = float(
            (target_error.abs() > adapter.max_ratio)
            .float()
            .mean()
        )
    stats = {
        "loss": float(loss.detach()),
        "response_loss": float(response_loss.detach()),
        "identity_loss": float(identity_loss.detach()),
        "state_loss": float(state_loss.detach()),
        "target_rms": target_rms,
        "response_rms_before": before_rms,
        "response_rms_after": after_rms,
        "target_clip_fraction": clipped,
    }
    return corrected_x0.detach(), exact_x0.detach(), rollout_sigma.detach(), t_tensor, stats


def train_adapter(
    exp,
    adapter,
    epochs,
    train_batches,
    lr,
    identity_weight,
    rollout_start,
    target_mode,
    train_group_size=1,
    state_weight=0.0,
):
    freeze_base(exp)
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=float(lr), weight_decay=1e-4
    )
    logs = []
    n_steps = int(exp.model.num_timesteps)
    for epoch in range(int(epochs)):
        reproducible(20260730 + epoch)
        adapter.train()
        sums = defaultdict(float)
        updates = 0
        for batch_index, batch in enumerate(exp.train_loader):
            if batch_index >= int(train_batches):
                break
            batch_x, batch_x_mark, truth, history, prior, gx = prepare_batch(exp, batch)
            size = max(1, int(train_group_size))
            if size > 1:
                batch_x = batch_x.repeat_interleave(size, dim=0)
                batch_x_mark = batch_x_mark.repeat_interleave(size, dim=0)
                truth = truth.repeat_interleave(size, dim=0)
                history = history.repeat_interleave(size, dim=0)
                prior = prior.repeat_interleave(size, dim=0)
                gx = gx.repeat_interleave(size, dim=0)
            exact_state, rollout_state = paired_terminal_start(
                exp, truth, prior, gx, rollout_start=rollout_start
            )
            previous_rollout_x0 = None
            previous_exact_x0 = None
            for t in reversed(range(1, n_steps)):
                corrected_x0, exact_x0, rollout_sigma, t_tensor, stats = adapter_update(
                    exp,
                    adapter,
                    optimizer,
                    history,
                    rollout_state,
                    exact_state,
                    previous_rollout_x0,
                    previous_exact_x0,
                    prior,
                    gx,
                    batch_x,
                    batch_x_mark,
                    truth,
                    t,
                    identity_weight,
                    target_mode,
                    size,
                    state_weight,
                )
                with torch.no_grad():
                    exact_mean, exact_variance = _true_posterior(
                        exp, exact_state, truth, prior, gx, t
                    )
                    rollout_mean = learned_mean(
                        exp, rollout_state, corrected_x0, prior, gx, t_tensor
                    )
                    innovation = torch.randn_like(truth)
                    exact_state = exact_mean + exact_variance.sqrt() * innovation
                    rollout_state = rollout_mean + rollout_sigma.clamp_min(EPS).sqrt() * innovation
                    previous_rollout_x0 = corrected_x0
                    previous_exact_x0 = exact_x0
                for key, value in stats.items():
                    sums[key] += value
                updates += 1

            _corrected, _exact, _sigma, _tt, stats = adapter_update(
                exp,
                adapter,
                optimizer,
                history,
                rollout_state,
                exact_state,
                previous_rollout_x0,
                previous_exact_x0,
                prior,
                gx,
                batch_x,
                batch_x_mark,
                truth,
                0,
                identity_weight,
                target_mode,
                size,
                state_weight,
            )
            for key, value in stats.items():
                sums[key] += value
            updates += 1
            print(
                f"[response-align] epoch {epoch + 1}/{epochs} "
                f"batch {batch_index + 1}/{train_batches} "
                f"before={sums['response_rms_before']/updates:.4f} "
                f"after={sums['response_rms_after']/updates:.4f}",
                flush=True,
            )
        row = {"epoch": epoch + 1, "updates": updates}
        row.update({key: value / max(updates, 1) for key, value in sums.items()})
        logs.append(row)
    return logs


@torch.no_grad()
def transition_from_response(
    exp, state, x0_used, sigma, prior, gx, t_tensor, innovation
):
    mean = learned_mean(exp, state, x0_used, prior, gx, t_tensor)
    return mean + sigma.clamp_min(EPS).sqrt() * innovation


@torch.no_grad()
def diagnose_chain(exp, adapter, loader, num_batches, strength):
    reproducible(20260731)
    adapter.eval()
    selected = {18, 15, 10, 5, 1, 0}
    sums = {t: defaultdict(float) for t in selected}
    final = defaultdict(float)
    count = 0
    n_steps = int(exp.model.num_timesteps)
    for batch_index, batch in enumerate(loader):
        if batch_index >= int(num_batches):
            break
        batch_x, batch_x_mark, truth, history, prior, gx = prepare_batch(exp, batch)
        innovation = torch.randn_like(truth)
        start_t = n_steps - 1
        exact_state = forward_state(
            exp, truth, prior, gx, start_t, innovation
        )
        baseline_state = exact_state.clone()
        corrected_state = exact_state.clone()
        previous_corrected_x0 = None
        bsz = int(truth.shape[0])
        for source_t in reversed(range(1, n_steps)):
            exact_mean, exact_variance = _true_posterior(
                exp, exact_state, truth, prior, gx, source_t
            )
            base_x0, _base_eps, base_sigma, base_tt = response_pair(
                exp, batch_x, batch_x_mark, baseline_state, prior, gx, source_t
            )
            corr_x0, corr_eps, corr_sigma, corr_tt = response_pair(
                exp, batch_x, batch_x_mark, corrected_state, prior, gx, source_t
            )
            delta = adapter.correction(
                history,
                corrected_state,
                corr_x0,
                corr_eps,
                previous_corrected_x0,
                prior,
                gx,
                source_t,
                n_steps,
            )
            corr_x0_used = corr_x0 + float(strength) * delta
            innovation = torch.randn_like(truth)
            exact_state = exact_mean + exact_variance.sqrt() * innovation
            baseline_state = transition_from_response(
                exp, baseline_state, base_x0, base_sigma, prior, gx,
                base_tt, innovation,
            )
            corrected_state = transition_from_response(
                exp, corrected_state, corr_x0_used, corr_sigma, prior, gx,
                corr_tt, innovation,
            )
            previous_corrected_x0 = corr_x0_used
            target_t = source_t - 1
            if target_t in selected:
                values = {
                    "exact_ratio": float(
                        _residual_ratio(
                            exp, exact_state, truth, prior, gx, target_t
                        )
                    ),
                    "baseline_ratio": float(
                        _residual_ratio(
                            exp, baseline_state, truth, prior, gx, target_t
                        )
                    ),
                    "corrected_ratio": float(
                        _residual_ratio(
                            exp, corrected_state, truth, prior, gx, target_t
                        )
                    ),
                }
                for key, value in values.items():
                    sums[target_t][key] += value * bsz
                sums[target_t]["weight"] += bsz

        base_x0, _eps, _sigma, _tt = response_pair(
            exp, batch_x, batch_x_mark, baseline_state, prior, gx, 0
        )
        corr_x0, corr_eps, _sigma, _tt = response_pair(
            exp, batch_x, batch_x_mark, corrected_state, prior, gx, 0
        )
        final_delta = adapter.correction(
            history,
            corrected_state,
            corr_x0,
            corr_eps,
            previous_corrected_x0,
            prior,
            gx,
            0,
            n_steps,
        )
        corr_final = corr_x0 + float(strength) * final_delta
        teacher_x0, _eps, _sigma, _tt = response_pair(
            exp, batch_x, batch_x_mark, exact_state, prior, gx, 0
        )
        final["baseline_rmse"] += float(_rms(base_x0 - truth)) * bsz
        final["corrected_rmse"] += float(_rms(corr_final - truth)) * bsz
        final["teacher_state_rmse"] += float(_rms(teacher_x0 - truth)) * bsz
        final["weight"] += bsz
        count += 1

    rows = []
    for t in sorted(selected, reverse=True):
        weight = max(sums[t]["weight"], 1.0)
        rows.append(
            {
                "state_t": t,
                **{
                    key: value / weight
                    for key, value in sums[t].items()
                    if key != "weight"
                },
            }
        )
    weight = max(final["weight"], 1.0)
    final_row = {
        key: value / weight for key, value in final.items() if key != "weight"
    }
    return {"num_batches": count, "trajectory": rows, "final_x0": final_row}


def set_eval_mode(
    exp, adapter, enabled, strength, center_only=False, center_blend=0.0
):
    exp.exposure_response_adapter = adapter
    exp.use_exposure_response_alignment = 1 if enabled else 0
    exp.exposure_response_strength = float(strength)
    exp.exposure_response_active_steps = ""
    exp.exposure_response_center_only = 1 if center_only else 0
    exp.exposure_response_center_blend = float(center_blend)
    exp.use_marginal_consistency = 0
    exp.use_rclr_v1 = 0
    exp.use_rollout_crps_adapter = 0
    exp.use_continuous_time_alignment = 0


def evaluate(exp, loader, seed):
    reproducible(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return exp._evaluate(loader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260731)
    parser.add_argument(
        "--out_dir", default="diagnostics/exposure_response_alignment"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train_batches", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--max_ratio", type=float, default=2.0)
    parser.add_argument("--identity_weight", type=float, default=0.05)
    parser.add_argument(
        "--train_group_size",
        type=int,
        default=1,
        help="Number of coupled free-running trajectories per training case.",
    )
    parser.add_argument(
        "--state_weight",
        type=float,
        default=0.0,
        help="Weight for direct next-state Y_(t-1) distribution alignment.",
    )
    parser.add_argument(
        "--train_start", choices=("exact", "pridge"), default="exact"
    )
    parser.add_argument(
        "--target_mode", choices=("response", "truth"), default="response"
    )
    parser.add_argument("--strength_grid", default="0,0.25,0.5,0.75,1.0")
    parser.add_argument(
        "--diagnostic_batches",
        type=int,
        default=0,
        help="Optional post-hoc test-chain diagnostics. Keep 0 for clean experiments.",
    )
    parser.add_argument(
        "--fast_eval",
        action="store_true",
        help="Use the original 8-window validation/test shortcut (diagnostics only).",
    )
    parser.add_argument("--adapter_path", default="")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--center_only", action="store_true")
    parser.add_argument(
        "--disable_pridge",
        action="store_true",
        help="Disable PriorTerminalBridge for an NSR-only ablation.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.mc_strength = 0.0
    args.fast_val = bool(args.fast_eval)
    args.fast_test = bool(args.fast_eval)
    if args.disable_pridge:
        # The experiment must be constructed without the bridge so the strict
        # loader does not demand bridge weights from a baseline checkpoint.
        args.use_prior_bridge = False
    exp = make_exp(args)
    if args.center_only and int(args.minisample) <= 1:
        print(
            "[response-align] WARNING: center_only needs minisample > 1; "
            "with minisample=1 it is an identity operation.",
            flush=True,
        )
    if args.disable_pridge:
        exp.prior_terminal_bridge = None
    adapter = ExposureResponseAdapter(
        exp.dataset.num_features,
        hidden=args.hidden,
        max_ratio=args.max_ratio,
    ).to(exp.device)

    if args.adapter_path:
        adapter.load_state_dict(
            torch.load(args.adapter_path, map_location=exp.device)
        )
    train_log = [] if args.skip_train else train_adapter(
        exp,
        adapter,
        args.epochs,
        args.train_batches,
        args.lr,
        args.identity_weight,
        args.train_start,
        args.target_mode,
        args.train_group_size,
        args.state_weight,
    )
    adapter.eval()
    adapter_path = out_dir / f"exposure_response_adapter_seed{args.seed}.pth"
    torch.save(adapter.state_dict(), adapter_path)

    validation = []
    for strength in [
        float(value) for value in args.strength_grid.split(",") if value.strip()
    ]:
        set_eval_mode(
            exp, adapter, strength > 0.0, strength,
            center_only=args.center_only,
        )
        metrics = evaluate(exp, exp.val_loader, args.eval_seed)
        validation.append({"strength": strength, "metrics": metrics})
    best = min(validation, key=lambda item: item["metrics"]["crps"])

    set_eval_mode(exp, adapter, False, 0.0, center_only=args.center_only)
    baseline_test = evaluate(exp, exp.test_loader, args.eval_seed + 1)
    set_eval_mode(
        exp, adapter, best["strength"] > 0.0, best["strength"],
        center_only=args.center_only,
    )
    corrected_test = evaluate(exp, exp.test_loader, args.eval_seed + 1)
    delta = {
        key: corrected_test[key] - baseline_test[key]
        for key in baseline_test
        if key in corrected_test
    }
    chain_diagnostics = {}
    if args.diagnostic_batches > 0:
        for item in validation:
            chain_diagnostics[str(item["strength"])] = diagnose_chain(
                exp,
                adapter,
                exp.test_loader,
                args.diagnostic_batches,
                item["strength"],
            )

    result = {
        "checkpoint": str(args.ckpt_dir),
        "seed": args.seed,
        "method": "paired denoiser-response alignment",
        "target": (
            "x0_truth-x0_response(free_state)"
            if args.target_mode == "truth"
            else "x0_response(exact_training_state)-x0_response(free_state)"
        ),
        "train_config": {
            key: value
            for key, value in vars(args).items()
            if isinstance(value, (str, int, float, bool))
        },
        "train_log": train_log,
        "adapter_path": str(adapter_path),
        "validation": validation,
        "best_strength": best["strength"],
        "baseline_test": baseline_test,
        "corrected_test": corrected_test,
        "delta_corrected_minus_baseline": delta,
        "chain_diagnostics_by_strength": chain_diagnostics,
    }
    out_path = out_dir / f"exposure_response_seed{args.seed}.json"
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[response-align] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
