import argparse
import csv
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")
if sys.platform == "win32" and "resource" not in sys.modules:
    sys.modules["resource"] = types.ModuleType("resource")

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from diagnose_reverse_error import (  # noqa: E402
    build_experiment,
    load_args_dict,
    prepare_batch,
    resolve_checkpoint_dir,
)
from src.layer.nsdiff_utils import EPS, extract, q_sample  # noqa: E402


def _schedule_from_betas(betas):
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, dim=0)
    betas_bar = 1.0 - abar

    tilde = []
    hat = []
    for t in range(alphas.shape[0]):
        slice_t = torch.flip(alphas[:t + 1], dims=[0])
        cprod = torch.cumprod(slice_t, dim=0)
        tilde.append(cprod.sum())
        hat.append((cprod * slice_t).sum())
    alphas_cumprod_sum = torch.stack(tilde)
    alphas_hat = torch.stack(hat)
    betas_tilde = alphas_cumprod_sum - alphas_hat
    betas_tilde = betas_tilde.clamp_min(EPS)
    betas_tilde = torch.minimum(betas_tilde, betas_bar.clamp_min(EPS))

    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": abar,
        "alphas_bar_sqrt": torch.sqrt(abar.clamp_min(EPS)),
        "one_minus_alphas_bar_sqrt": torch.sqrt((1.0 - abar).clamp_min(EPS)),
        "alphas_cumprod_sum": alphas_cumprod_sum,
        "alphas_cumprod_prev": torch.cat([torch.ones(1, device=betas.device), abar[:-1]], dim=0),
        "alphas_cumprod_sum_prev": torch.cat(
            [torch.ones(1, device=betas.device), alphas_cumprod_sum[:-1]], dim=0
        ),
        "betas_bar": betas_bar,
        "betas_tilde": betas_tilde,
        "betas_bar_m_1": torch.cat([torch.ones(1, device=betas.device), betas_bar[:-1]], dim=0),
        "betas_tilde_m_1": torch.cat(
            [torch.ones(1, device=betas.device), betas_tilde[:-1]], dim=0
        ),
    }


def _extract_schedule(sched, name, t_vec, y):
    return extract(sched[name], t_vec, y)


def reverse_mean_pe_from_eps(sched, y_t, t_vec, step, gx, y_t_mean, eps):
    sqrt_alpha_bar_t = _extract_schedule(sched, "alphas_bar_sqrt", t_vec, y_t).clamp_min(EPS)
    noise = (_extract_schedule(sched, "betas_bar", t_vec, y_t) * gx).clamp_min(EPS)
    y0_reparam = (
        y_t - (1.0 - sqrt_alpha_bar_t) * y_t_mean - eps * torch.sqrt(noise)
    ) / sqrt_alpha_bar_t
    if step == 0:
        return y0_reparam

    alpha_t = _extract_schedule(sched, "alphas", t_vec, y_t)
    alpha_bar_prev = _extract_schedule(sched, "alphas_cumprod_prev", t_vec, y_t)
    at_tilde_prev = _extract_schedule(sched, "alphas_cumprod_sum_prev", t_vec, y_t)
    b_tilde_m_1 = _extract_schedule(sched, "betas_tilde_m_1", t_vec, y_t)
    b_bar_m_1 = _extract_schedule(sched, "betas_bar_m_1", t_vec, y_t)

    sigma_y0_hat = gx
    sigma_1 = (1.0 - alpha_t) ** 2 * gx + alpha_t * (1.0 - alpha_t) * sigma_y0_hat
    sigma_2 = (b_bar_m_1 - b_tilde_m_1) * gx + b_tilde_m_1 * sigma_y0_hat
    denom = (alpha_t * sigma_2 + sigma_1).clamp_min(EPS)
    sqrt_alpha_t = torch.sqrt(alpha_t.clamp_min(EPS))
    sqrt_alpha_bar_prev = torch.sqrt(alpha_bar_prev.clamp_min(EPS))

    gamma_0 = sqrt_alpha_bar_prev * sigma_1 / denom
    gamma_1 = sqrt_alpha_t * sigma_2 / denom
    gamma_2 = ((sqrt_alpha_t * (alpha_t - 1.0)) * sigma_2
               + (1.0 - sqrt_alpha_bar_prev) * sigma_1) / denom
    return gamma_0 * y0_reparam + gamma_1 * y_t + gamma_2 * y_t_mean


def apply_schedule_to_model(model, betas):
    sched = _schedule_from_betas(betas.detach().to(model.device).float())
    model.betas = sched["betas"]
    model.betas_sqrt = torch.sqrt(model.betas)
    model.alphas = sched["alphas"]
    model.one_minus_betas_sqrt = torch.sqrt(model.alphas)
    model.alphas_cumprod = sched["alphas_cumprod"]
    model.alphas_bar_sqrt = sched["alphas_bar_sqrt"]
    model.one_minus_alphas_bar_sqrt = sched["one_minus_alphas_bar_sqrt"]
    model.betas_bar = sched["betas_bar"]
    model.alphas_cumprod_sum = sched["alphas_cumprod_sum"]
    model.alphas_tilde = sched["alphas_cumprod_sum"]
    model.betas_tilde = sched["betas_tilde"]
    model.betas_bar_m_1 = sched["betas_bar_m_1"]
    model.betas_tilde_m_1 = sched["betas_tilde_m_1"]
    model.alphas_cumprod_prev = sched["alphas_cumprod_prev"]
    model.alphas_cumprod_sum_prev = sched["alphas_cumprod_sum_prev"]


def _betas_from_logits(logits, total_log_noise):
    weights = torch.softmax(logits, dim=0)
    delta_s = total_log_noise * weights
    alphas = torch.exp(-delta_s)
    return (1.0 - alphas).clamp(1e-6, 0.999)


def _smoothness_loss(logits):
    weights = torch.softmax(logits, dim=0)
    if weights.numel() < 3:
        return torch.zeros((), device=weights.device)
    second = weights[2:] - 2.0 * weights[1:-1] + weights[:-2]
    return second.square().mean()


def one_step_loss_for_batch(exp, batch, sched, rng_seed=None):
    if rng_seed is not None:
        torch.manual_seed(int(rng_seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(rng_seed))

    batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
    prep = prepare_batch(exp, batch_x, batch_y, batch_x_mark, batch_y_mark)
    bx, bxm = prep["batch_x"], prep["batch_x_mark"]
    y0 = prep["Y0"]
    y0_hat = prep["y_0_hat"]
    gx = prep["gx"].clamp_min(EPS)
    y_t_mean = y0_hat

    total = torch.zeros((), device=exp.device)
    per_step = []
    B = y0.shape[0]
    for step in range(exp.model.num_timesteps):
        t_vec = torch.full((B,), step, dtype=torch.long, device=exp.device)
        eps = torch.randn_like(y0)
        noise_t = (_extract_schedule(sched, "betas_bar", t_vec, y0) * gx).clamp_min(EPS)
        y_t = q_sample(
            y0,
            y_t_mean,
            sched["alphas_bar_sqrt"],
            sched["one_minus_alphas_bar_sqrt"],
            t_vec,
            noise=eps * torch.sqrt(noise_t),
        )

        if step == 0:
            target = y0
        else:
            t_prev = torch.full((B,), step - 1, dtype=torch.long, device=exp.device)
            noise_prev = (_extract_schedule(sched, "betas_bar", t_prev, y0) * gx).clamp_min(EPS)
            target = q_sample(
                y0,
                y_t_mean,
                sched["alphas_bar_sqrt"],
                sched["one_minus_alphas_bar_sqrt"],
                t_prev,
                noise=eps * torch.sqrt(noise_prev),
            )

        eps_pred, _sigma = exp.model(bx, bxm, y_t, y0_hat, gx, t_vec)
        mean_pred = reverse_mean_pe_from_eps(sched, y_t, t_vec, step, gx, y_t_mean, eps_pred)
        loss_t = (mean_pred - target).square().mean()
        per_step.append(loss_t.detach())
        total = total + loss_t
    return total / float(exp.model.num_timesteps), torch.stack(per_step)


def evaluate_schedule_loss(exp, loader, betas, num_batches, seed):
    sched = _schedule_from_betas(betas.to(exp.device))
    sums = torch.zeros(exp.model.num_timesteps, device=exp.device)
    count = 0
    for i, batch in enumerate(loader):
        if i >= int(num_batches):
            break
        _loss, per_step = one_step_loss_for_batch(exp, batch, sched, rng_seed=int(seed) + i)
        sums += per_step
        count += 1
    if count == 0:
        raise RuntimeError("no batches evaluated")
    per_step = (sums / float(count)).detach().cpu().numpy()
    return {
        "mean_one_step_mse": float(per_step.mean()),
        "per_step_one_step_mse": [float(x) for x in per_step],
    }


def write_schedule_csv(path, baseline_betas, learned_betas):
    baseline = baseline_betas.detach().cpu().numpy()
    learned = learned_betas.detach().cpu().numpy()
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "baseline_beta", "learned_beta"])
        for t, (b0, b1) in enumerate(zip(baseline, learned)):
            writer.writerow([t, float(b0), float(b1)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data_path", default="")
    parser.add_argument("--out_dir", default="diagnostics/train_noise_schedule_curve")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--num_batches", type=int, default=40)
    parser.add_argument("--eval_batches", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--anchor_weight", type=float, default=0.05)
    parser.add_argument("--smooth_weight", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20260709)
    parser.add_argument("--eval_crps", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = resolve_checkpoint_dir(args.checkpoint)
    args_dict = load_args_dict(args.config, ckpt_dir)
    exp = build_experiment(args_dict, ckpt_dir, args.device, args.data_path, fast=True)
    if bool(getattr(exp, "use_sigma_y0", True)):
        raise NotImplementedError("schedule learner currently supports the gx-only path (use_sigma_y0=False).")

    for module in [exp.model, exp.cond_pred_model, exp.cond_pred_model_g]:
        module.eval()
        for param in module.parameters():
            param.requires_grad_(False)

    baseline_betas = exp.model.betas.detach().clone().to(exp.device)
    baseline_alphas = (1.0 - baseline_betas).clamp_min(EPS)
    total_log_noise = (-torch.log(baseline_alphas)).sum().detach()
    init_delta = (-torch.log(baseline_alphas)).clamp_min(1e-8)
    init_weights = init_delta / init_delta.sum()
    logits = torch.nn.Parameter(torch.log(init_weights))
    optimizer = torch.optim.Adam([logits], lr=float(args.lr))

    baseline_train_loss = evaluate_schedule_loss(
        exp, exp.train_loader, baseline_betas, args.eval_batches, args.seed
    )
    print(f"[schedule] baseline train one-step mse={baseline_train_loss['mean_one_step_mse']:.8f}")

    history = []
    global_step = 0
    for epoch in range(int(args.epochs)):
        for batch_idx, batch in enumerate(exp.train_loader):
            if batch_idx >= int(args.num_batches):
                break
            betas = _betas_from_logits(logits, total_log_noise)
            sched = _schedule_from_betas(betas)
            one_step_loss, _per_step = one_step_loss_for_batch(
                exp, batch, sched, rng_seed=int(args.seed) + epoch * 10000 + batch_idx
            )
            weights = torch.softmax(logits, dim=0)
            anchor = F.mse_loss(weights, init_weights)
            smooth = _smoothness_loss(logits)
            loss = one_step_loss + float(args.anchor_weight) * anchor + float(args.smooth_weight) * smooth
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            global_step += 1
            if global_step == 1 or global_step % 10 == 0:
                item = {
                    "step": global_step,
                    "epoch": epoch,
                    "batch": batch_idx,
                    "loss": float(loss.detach().cpu()),
                    "one_step_loss": float(one_step_loss.detach().cpu()),
                    "anchor_loss": float(anchor.detach().cpu()),
                    "smooth_loss": float(smooth.detach().cpu()),
                }
                history.append(item)
                print(
                    f"[schedule] step={global_step} one_step={item['one_step_loss']:.8f} "
                    f"anchor={item['anchor_loss']:.8f} smooth={item['smooth_loss']:.8f}",
                    flush=True,
                )

    learned_betas = _betas_from_logits(logits, total_log_noise).detach()
    learned_train_loss = evaluate_schedule_loss(
        exp, exp.train_loader, learned_betas, args.eval_batches, args.seed
    )
    learned_val_loss = evaluate_schedule_loss(
        exp, exp.val_loader, learned_betas, args.eval_batches, args.seed + 1
    )
    baseline_val_loss = evaluate_schedule_loss(
        exp, exp.val_loader, baseline_betas, args.eval_batches, args.seed + 1
    )

    result = {
        "checkpoint": str(ckpt_dir),
        "seed": args.seed,
        "fixed_total_log_noise": float(total_log_noise.detach().cpu()),
        "baseline_betas": [float(x) for x in baseline_betas.detach().cpu()],
        "learned_betas": [float(x) for x in learned_betas.detach().cpu()],
        "baseline_train_loss": baseline_train_loss,
        "learned_train_loss": learned_train_loss,
        "baseline_val_loss": baseline_val_loss,
        "learned_val_loss": learned_val_loss,
        "delta_learned_minus_baseline_train": (
            learned_train_loss["mean_one_step_mse"] - baseline_train_loss["mean_one_step_mse"]
        ),
        "delta_learned_minus_baseline_val": (
            learned_val_loss["mean_one_step_mse"] - baseline_val_loss["mean_one_step_mse"]
        ),
        "history": history,
    }

    apply_schedule_to_model(exp.model, learned_betas)
    if args.eval_crps:
        from torch_timeseries.utils.reproduce import reproducible
        if not hasattr(exp, "metrics"):
            exp._init_metrics()
        reproducible(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        result["learned_schedule_fast_test"] = exp._evaluate(exp.test_loader)
        apply_schedule_to_model(exp.model, baseline_betas)
        reproducible(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        result["baseline_schedule_fast_test"] = exp._evaluate(exp.test_loader)

    out_json = out_dir / "learned_noise_schedule.json"
    out_csv = out_dir / "learned_noise_schedule.csv"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    write_schedule_csv(out_csv, baseline_betas, learned_betas)
    print(json.dumps({
        "baseline_train": baseline_train_loss["mean_one_step_mse"],
        "learned_train": learned_train_loss["mean_one_step_mse"],
        "baseline_val": baseline_val_loss["mean_one_step_mse"],
        "learned_val": learned_val_loss["mean_one_step_mse"],
        "delta_val": result["delta_learned_minus_baseline_val"],
        "out_json": str(out_json),
    }, indent=2))


if __name__ == "__main__":
    main()
