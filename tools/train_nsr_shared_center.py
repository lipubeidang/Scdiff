"""Fine-tune NSR for shared ensemble-center correction on free reverse states."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torch_timeseries.utils.reproduce import reproducible

from src.layer.exposure_response_alignment import ExposureResponseAdapter, clean_estimate
from src.layer.nsdiff_utils import EPS, adapt_terminal_start, calc_gammas
from tools.paired_rclr_eval import _conditional_anchor, make_exp


def repeat_group(tensor, group_size):
    return tensor.repeat_interleave(int(group_size), dim=0)


def prepare_batch(exp, batch):
    batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
    batch_x = batch_x.to(exp.device).float()
    batch_y = batch_y.to(exp.device).float()
    batch_x_mark = batch_x_mark.to(exp.device).float()
    batch_y_mark = batch_y_mark.to(exp.device).float()
    prior, gx = _conditional_anchor(exp, batch_x, batch_x_mark, batch_y_mark)
    f_dim = -1 if exp.args.features == "MS" else 0
    truth = batch_y[:, -exp.pred_len :, f_dim:]
    history = batch_x[:, :, f_dim:]
    return batch_x, batch_x_mark, truth, history, prior, gx


def freeze_base(exp):
    for module in (exp.model, exp.cond_pred_model, exp.cond_pred_model_g):
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    if exp.prior_terminal_bridge is not None:
        exp.prior_terminal_bridge.eval()
        for parameter in exp.prior_terminal_bridge.parameters():
            parameter.requires_grad_(False)


def shared_update(
    exp,
    adapter,
    optimizer,
    history,
    state,
    x0_raw,
    eps_raw,
    previous_x0,
    prior,
    gx,
    truth,
    t,
    group_size,
    consistency_weight,
    identity_weight,
):
    batch_size = truth.shape[0]
    scale = gx.reshape(batch_size, group_size, *gx.shape[1:])[:, 0].clamp_min(EPS).sqrt()
    raw_group = x0_raw.reshape(batch_size, group_size, *x0_raw.shape[1:])
    raw_center = raw_group.mean(dim=1)
    target = ((truth - raw_center) / scale).clamp(
        -adapter.max_ratio, adapter.max_ratio
    )
    prediction = adapter.normalized_delta(
        history,
        state.detach(),
        x0_raw.detach(),
        eps_raw.detach(),
        previous_x0,
        prior,
        gx,
        t,
        exp.model.num_timesteps,
    )
    prediction_group = prediction.reshape(
        batch_size, group_size, *prediction.shape[1:]
    )
    prediction_center = prediction_group.mean(dim=1)
    center_loss = F.smooth_l1_loss(prediction_center, target, beta=0.1)
    consistency = (
        prediction_group - prediction_center.unsqueeze(1)
    ).square().mean()
    identity = prediction_center.square().mean()
    late_weight = 0.25 + 0.75 * (
        1.0 - float(t) / float(max(exp.model.num_timesteps - 1, 1))
    )
    loss = (
        late_weight * center_loss
        + float(consistency_weight) * consistency
        + float(identity_weight) * identity
    )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
    optimizer.step()

    with torch.no_grad():
        updated = adapter.normalized_delta(
            history,
            state,
            x0_raw,
            eps_raw,
            previous_x0,
            prior,
            gx,
            t,
            exp.model.num_timesteps,
        ).reshape(batch_size, group_size, *x0_raw.shape[1:])
        shared = updated.mean(dim=1)
        corrected_center = raw_center + shared * scale
        corrected = x0_raw + repeat_group(shared * scale, group_size)
        before = (raw_center - truth).square().mean().sqrt()
        after = (corrected_center - truth).square().mean().sqrt()
    return corrected.detach(), {
        "loss": float(loss.detach()),
        "center_loss": float(center_loss.detach()),
        "consistency": float(consistency.detach()),
        "center_rmse_before": float(before),
        "center_rmse_after": float(after),
    }


def reverse_mean(exp, state, x0_used, prior, gx, t_tensor):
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


def train(
    exp,
    adapter,
    epochs,
    train_batches,
    group_size,
    lr,
    consistency_weight,
    identity_weight,
):
    freeze_base(exp)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=float(lr), weight_decay=1e-4)
    logs = []
    for epoch in range(int(epochs)):
        reproducible(20260920 + epoch)
        adapter.train()
        sums = defaultdict(float)
        updates = 0
        for batch_index, batch in enumerate(exp.train_loader):
            if batch_index >= int(train_batches):
                break
            batch_x, batch_x_mark, truth, history, prior, gx = prepare_batch(exp, batch)
            x = repeat_group(batch_x, group_size)
            x_mark = repeat_group(batch_x_mark, group_size)
            history_r = repeat_group(history, group_size)
            prior_r = repeat_group(prior, group_size)
            gx_r = repeat_group(gx, group_size)
            state = adapt_terminal_start(
                prior_r,
                gx_r,
                exp.terminal_adapter,
                exp._terminal_start_scale_value,
                exp.prior_terminal_bridge,
            ).detach()
            previous_x0 = None
            for t in reversed(range(1, exp.model.num_timesteps)):
                with torch.no_grad():
                    x0_raw, eps_raw, sigma, t_tensor = clean_estimate(
                        exp.model,
                        x,
                        x_mark,
                        state,
                        prior_r,
                        gx_r,
                        t,
                        exp.model.one_minus_alphas_bar_sqrt,
                        exp.model.betas_bar,
                    )
                corrected_x0, stats = shared_update(
                    exp,
                    adapter,
                    optimizer,
                    history_r,
                    state,
                    x0_raw,
                    eps_raw,
                    previous_x0,
                    prior_r,
                    gx_r,
                    truth,
                    t,
                    group_size,
                    consistency_weight,
                    identity_weight,
                )
                with torch.no_grad():
                    mean = reverse_mean(
                        exp, state, corrected_x0, prior_r, gx_r, t_tensor
                    )
                    state = mean + sigma.clamp_min(EPS).sqrt() * torch.randn_like(state)
                    previous_x0 = corrected_x0
                for key, value in stats.items():
                    sums[key] += value
                updates += 1

            with torch.no_grad():
                x0_raw, eps_raw, _sigma, _t_tensor = clean_estimate(
                    exp.model,
                    x,
                    x_mark,
                    state,
                    prior_r,
                    gx_r,
                    0,
                    exp.model.one_minus_alphas_bar_sqrt,
                    exp.model.betas_bar,
                )
            _corrected_x0, stats = shared_update(
                exp,
                adapter,
                optimizer,
                history_r,
                state,
                x0_raw,
                eps_raw,
                previous_x0,
                prior_r,
                gx_r,
                truth,
                0,
                group_size,
                consistency_weight,
                identity_weight,
            )
            for key, value in stats.items():
                sums[key] += value
            updates += 1
            print(
                f"[nsr-shared] epoch {epoch + 1}/{epochs} "
                f"batch {batch_index + 1}/{train_batches} "
                f"before={sums['center_rmse_before']/updates:.4f} "
                f"after={sums['center_rmse_after']/updates:.4f}",
                flush=True,
            )
        logs.append(
            {
                "epoch": epoch + 1,
                "updates": updates,
                **{key: value / max(updates, 1) for key, value in sums.items()},
            }
        )
    return logs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--init_adapter", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train_batches", type=int, default=16)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--max_ratio", type=float, default=2.0)
    parser.add_argument("--consistency_weight", type=float, default=0.01)
    parser.add_argument("--identity_weight", type=float, default=0.001)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.mc_strength = 0.0
    args.fast_val = True
    args.fast_test = True
    exp = make_exp(args)
    adapter = ExposureResponseAdapter(
        exp.dataset.num_features, hidden=args.hidden, max_ratio=args.max_ratio
    ).to(exp.device)
    adapter.load_state_dict(torch.load(args.init_adapter, map_location=exp.device))
    logs = train(
        exp,
        adapter,
        args.epochs,
        args.train_batches,
        args.group_size,
        args.lr,
        args.consistency_weight,
        args.identity_weight,
    )
    adapter_path = out_dir / "nsr_shared_center_adapter_seed1.pth"
    torch.save(adapter.state_dict(), adapter_path)
    result = {
        "config": vars(args),
        "train_log": logs,
        "adapter_path": str(adapter_path),
    }
    out_path = out_dir / "nsr_shared_center_train.json"
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[nsr-shared] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
