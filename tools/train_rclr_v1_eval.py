"""Train and paired-evaluate the per-step RCLR-v1 adapter."""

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

from src.layer.marginal_consistent_sampling import p_sample_pe_marginal_consistent
from src.layer.nsdiff_utils import EPS, adapt_terminal_start
from src.layer.rclr_v1 import RCLRAdapter, _clean_estimate, late_weight, lowpass_time
from tools.paired_rclr_eval import _conditional_anchor, make_exp


class BatchListLoader:
    """Minimal DataLoader-compatible wrapper for a chronological batch slice."""

    def __init__(self, batches):
        self.batches = list(batches)
        n_examples = sum(int(batch[0].shape[0]) for batch in self.batches)
        self.dataset = range(n_examples)

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def _prepare_batch(exp, batch):
    batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
    batch_x = batch_x.to(exp.device).float()
    batch_y = batch_y.to(exp.device).float()
    batch_x_mark = batch_x_mark.to(exp.device).float()
    batch_y_mark = batch_y_mark.to(exp.device).float()
    prior, gx = _conditional_anchor(exp, batch_x, batch_x_mark, batch_y_mark)
    f_dim = -1 if exp.args.features == "MS" else 0
    truth = batch_y[:, -exp.pred_len:, f_dim:]
    history = batch_x[:, :, f_dim:]
    return batch_x, batch_x_mark, truth, history, prior, gx


def _advance_mc(exp, batch_x, batch_x_mark, cur_y, prior, gx, t, mc_strength):
    return p_sample_pe_marginal_consistent(
        exp.model, batch_x, batch_x_mark, cur_y, prior, gx, prior, t,
        exp.model.alphas, exp.model.one_minus_alphas_bar_sqrt,
        exp.model.alphas_cumprod, exp.model.alphas_cumprod_sum,
        exp.model.alphas_cumprod_prev, exp.model.alphas_cumprod_sum_prev,
        exp.model.betas_tilde, exp.model.betas_bar,
        exp.model.betas_tilde_m_1, exp.model.betas_bar_m_1,
        strength=float(mc_strength), norm_mode="channel",
    )[0]


def _adapter_loss(adapter, history, cur_y, x0_raw, truth, prior, gx, t, n_steps):
    scale = gx.clamp_min(EPS).sqrt()
    target = lowpass_time((truth - x0_raw) / scale, adapter.lowpass_kernel)
    target = target.clamp(-adapter.max_ratio, adapter.max_ratio)
    pred = adapter.normalized_delta(history, cur_y, x0_raw, prior, gx, t, n_steps)
    data_loss = F.smooth_l1_loss(pred, target, beta=0.1)
    identity = 1e-3 * pred.square().mean()
    return data_loss + identity, data_loss.detach()


def train_adapter(exp, adapter, train_loader, epochs, train_batches, lr, mc_strength, train_start_ratio):
    for module in (exp.model, exp.cond_pred_model, exp.cond_pred_model_g):
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    if getattr(exp, "prior_terminal_bridge", None) is not None:
        exp.prior_terminal_bridge.eval()
        for parameter in exp.prior_terminal_bridge.parameters():
            parameter.requires_grad_(False)

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=float(lr), weight_decay=1e-4)
    n_steps = int(exp.model.num_timesteps)
    max_train_t = max(1, int(round((n_steps - 1) * float(train_start_ratio))))
    history_log = []
    for epoch in range(int(epochs)):
        reproducible(20260710 + epoch)
        adapter.train()
        loss_sum = 0.0
        updates = 0
        for batch_index, batch in enumerate(train_loader):
            if batch_index >= int(train_batches):
                break
            batch_x, batch_x_mark, truth, history, prior, gx = _prepare_batch(exp, batch)
            with torch.no_grad():
                cur_y = adapt_terminal_start(
                    prior, gx, exp.terminal_adapter,
                    exp._terminal_start_scale_value, exp.prior_terminal_bridge,
                ).detach()
            for t in reversed(range(1, n_steps)):
                with torch.no_grad():
                    x0_raw, _sigma, _tt = _clean_estimate(
                        exp.model, batch_x, batch_x_mark, cur_y, prior, gx, prior, t,
                        exp.model.one_minus_alphas_bar_sqrt, exp.model.betas_bar,
                    )
                if t <= max_train_t:
                    optimizer.zero_grad(set_to_none=True)
                    loss, raw_loss = _adapter_loss(
                        adapter, history, cur_y.detach(), x0_raw.detach(), truth,
                        prior, gx, t, n_steps,
                    )
                    # Slightly emphasize the late steps that directly affect x0.
                    weight = 0.25 + 0.75 * late_weight(t, n_steps, power=1.0)
                    (weight * loss).backward()
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                    optimizer.step()
                    loss_sum += float(raw_loss)
                    updates += 1
                with torch.no_grad():
                    cur_y = _advance_mc(
                        exp, batch_x, batch_x_mark, cur_y, prior, gx, t, mc_strength
                    ).detach()

            with torch.no_grad():
                x0_raw, _sigma, _tt = _clean_estimate(
                    exp.model, batch_x, batch_x_mark, cur_y, prior, gx, prior, 0,
                    exp.model.one_minus_alphas_bar_sqrt, exp.model.betas_bar,
                )
            optimizer.zero_grad(set_to_none=True)
            loss, raw_loss = _adapter_loss(
                adapter, history, cur_y.detach(), x0_raw.detach(), truth,
                prior, gx, 0, n_steps,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(raw_loss)
            updates += 1
            print(
                f"[rclr-v1] epoch {epoch + 1}/{epochs} batch "
                f"{batch_index + 1}/{train_batches} avg_loss={loss_sum / max(updates, 1):.6f}",
                flush=True,
            )
        epoch_loss = loss_sum / max(updates, 1)
        history_log.append({"epoch": epoch + 1, "loss": epoch_loss, "updates": updates})
    return history_log


def set_eval_mode(exp, adapter, use_rclr, strength, mc_strength):
    exp.rclr_v1_adapter = adapter
    exp.use_rclr_v1 = 1 if use_rclr else 0
    exp.rclr_v1_strength = float(strength)
    exp.rclr_v1_time_power = 1.0
    exp.rclr_v1_time_floor = 0.0
    exp.rclr_v1_mc_strength = float(mc_strength)
    exp.use_marginal_consistency = 0 if use_rclr else 1
    exp.marginal_consistency_strength = float(mc_strength)
    exp.marginal_consistency_norm = "channel"
    exp.marginal_consistency_start_ratio = 1.0
    exp.marginal_consistency_time_power = 0.0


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
    parser.add_argument("--eval_seed", type=int, default=20260710)
    parser.add_argument("--out_dir", default="diagnostics/rclr_v1_eval")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train_batches", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lowpass_kernel", type=int, default=25)
    parser.add_argument("--max_ratio", type=float, default=1.0)
    parser.add_argument("--mc_strength", type=float, default=0.5)
    parser.add_argument("--train_start_ratio", type=float, default=0.5)
    parser.add_argument("--train_split", choices=("train", "val"), default="train")
    parser.add_argument("--val_holdout_batches", type=int, default=2)
    parser.add_argument("--strength_grid", default="0.1,0.25,0.5,0.75,1.0")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # make_exp expects these RCLR-v0 arguments as well.
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.fast_val = False if args.train_split == "val" else True
    args.fast_test = True
    exp = make_exp(args)
    channels = int(exp.dataset.num_features)
    adapter = RCLRAdapter(
        channels, hidden=args.hidden, lowpass_kernel=args.lowpass_kernel,
        max_ratio=args.max_ratio,
    ).to(exp.device)

    if args.train_split == "val":
        val_batches = list(exp.val_loader)
        holdout = min(max(int(args.val_holdout_batches), 1), len(val_batches) - 1)
        adapter_train_loader = BatchListLoader(val_batches[:-holdout])
        selection_loader = BatchListLoader(val_batches[-holdout:])
        effective_train_batches = min(int(args.train_batches), len(adapter_train_loader))
    else:
        adapter_train_loader = exp.train_loader
        selection_loader = exp.val_loader
        effective_train_batches = int(args.train_batches)

    train_log = train_adapter(
        exp, adapter, adapter_train_loader, args.epochs, effective_train_batches, args.lr,
        args.mc_strength, args.train_start_ratio,
    )
    adapter.eval()
    adapter_path = out_dir / f"rclr_v1_adapter_seed{args.seed}.pth"
    torch.save(adapter.state_dict(), adapter_path)

    print("[rclr-v1] validation MC baseline", flush=True)
    set_eval_mode(exp, adapter, False, 0.0, args.mc_strength)
    baseline_val = evaluate(exp, selection_loader, args.eval_seed)
    val_results = []
    for strength in [float(x) for x in args.strength_grid.split(",") if x.strip()]:
        print(f"[rclr-v1] validation strength={strength}", flush=True)
        set_eval_mode(exp, adapter, True, strength, args.mc_strength)
        metrics = evaluate(exp, selection_loader, args.eval_seed)
        val_results.append({"strength": strength, "metrics": metrics})
    best = min(val_results, key=lambda item: item["metrics"]["crps"])

    print("[rclr-v1] paired test MC baseline", flush=True)
    set_eval_mode(exp, adapter, False, 0.0, args.mc_strength)
    baseline_test = evaluate(exp, exp.test_loader, args.eval_seed + 1)
    print(f"[rclr-v1] paired test strength={best['strength']}", flush=True)
    set_eval_mode(exp, adapter, True, best["strength"], args.mc_strength)
    rclr_test = evaluate(exp, exp.test_loader, args.eval_seed + 1)
    delta = {key: rclr_test[key] - baseline_test[key] for key in baseline_test if key in rclr_test}

    result = {
        "checkpoint": str(args.ckpt_dir),
        "dataset_type": args.dataset_type,
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "train_config": {
            "epochs": args.epochs,
            "train_batches": args.train_batches,
            "lr": args.lr,
            "hidden": args.hidden,
            "lowpass_kernel": args.lowpass_kernel,
            "max_ratio": args.max_ratio,
            "mc_strength": args.mc_strength,
            "train_start_ratio": args.train_start_ratio,
            "train_split": args.train_split,
            "val_holdout_batches": args.val_holdout_batches,
        },
        "train_log": train_log,
        "adapter_path": str(adapter_path),
        "baseline_val": baseline_val,
        "val_results": val_results,
        "best_strength": best["strength"],
        "baseline_test": baseline_test,
        "rclr_test": rclr_test,
        "delta_rclr_minus_mc": delta,
    }
    out_path = out_dir / f"rclr_v1_seed{args.seed}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[rclr-v1] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
