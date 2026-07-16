import argparse
import csv
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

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

from src.layer.nsdiff_utils import (  # noqa: E402
    EPS,
    _lowpass_time,
    cal_forward_noise,
    extract,
    q_sample,
)
from diagnose_reverse_error import (  # noqa: E402
    build_experiment,
    load_args_dict,
    prepare_batch,
    resolve_checkpoint_dir,
)


def _linear_history_anchor(x_context, horizon):
    last = x_context[:, -1:, :]
    tail = x_context[:, -min(24, x_context.shape[1]):, :]
    if tail.shape[1] > 1:
        slope = (tail[:, -1:, :] - tail[:, :1, :]) / float(tail.shape[1] - 1)
    else:
        slope = torch.zeros_like(last)
    steps = torch.arange(1, horizon + 1, device=x_context.device, dtype=x_context.dtype)
    return last + steps.view(1, horizon, 1) * slope


def _sampler_noise_std(exp, y_t, gx, sigma_theta, t_vec):
    model = exp.model
    if not getattr(exp, "use_sigma_y0", True):
        betas_bar = extract(model.betas_bar, t_vec, y_t)
        return torch.sqrt((betas_bar * gx).clamp_min(EPS))

    alpha_t = extract(model.alphas, t_vec, y_t)
    betas_tiled_m_1 = extract(model.betas_tilde_m_1, t_vec, y_t)
    betas_bar_m_1 = extract(model.betas_bar_m_1, t_vec, y_t)
    betas_tiled = extract(model.betas_tilde, t_vec, y_t)
    betas_bar = extract(model.betas_bar, t_vec, y_t)

    lambda_0 = alpha_t * (1 - alpha_t) * betas_tiled_m_1
    lambda_1 = (
        ((1 - alpha_t) ** 2 * betas_tiled_m_1
         + alpha_t * (1 - alpha_t) * (betas_bar_m_1 - betas_tiled_m_1)) * gx
        - sigma_theta * (alpha_t * betas_tiled_m_1 + alpha_t * (1 - alpha_t))
    )
    lambda_2 = (
        gx ** 2 * (1 - alpha_t) ** 2 * (betas_bar_m_1 - betas_tiled_m_1)
        - sigma_theta * gx
        * (alpha_t * betas_bar_m_1 - alpha_t * betas_tiled_m_1 + (1 - alpha_t) ** 2)
    )
    disc = (lambda_1 ** 2 - 4 * lambda_0 * lambda_2).clamp_min(0.0)
    sigma_y0_hat = (-lambda_1 + disc.sqrt()) / (2 * lambda_0.clamp_min(EPS))
    noise = (betas_bar - betas_tiled) * gx + betas_tiled * sigma_y0_hat
    return torch.sqrt(noise.clamp_min(EPS))


def _directions(x0_raw, y_0_hat, x_context, kernel_size):
    horizon = x0_raw.shape[1]
    history_anchor = _linear_history_anchor(x_context, horizon)
    profile = torch.linspace(
        1.0, 0.0, horizon, device=x0_raw.device, dtype=x0_raw.dtype
    ).view(1, horizon, 1)
    boundary_target = history_anchor[:, :1, :].expand_as(x0_raw)
    boundary_delta = (history_anchor[:, :1, :] - x0_raw[:, :1, :]) * profile

    prior_delta = y_0_hat - x0_raw
    history_delta = history_anchor - x0_raw
    smooth_delta = _lowpass_time(x0_raw, kernel_size) - x0_raw

    return {
        "prior_to_fx": prior_delta,
        "away_from_fx": -prior_delta,
        "prior_lf": _lowpass_time(prior_delta, kernel_size),
        "history_anchor": history_delta,
        "away_from_history": -history_delta,
        "history_lf": _lowpass_time(history_delta, kernel_size),
        "boundary_first": boundary_delta,
        "boundary_lf": _lowpass_time(boundary_delta, kernel_size),
        "smooth_self": smooth_delta,
        "boundary_target_full": boundary_target - x0_raw,
    }


def _init_direction_stats(T, direction_names):
    return {
        name: {
            "dot": np.zeros(T, dtype=np.float64),
            "dir2": np.zeros(T, dtype=np.float64),
            "target2": np.zeros(T, dtype=np.float64),
            "unit_sse": np.zeros(T, dtype=np.float64),
            "unit_improved": np.zeros(T, dtype=np.float64),
            "sample_count": np.zeros(T, dtype=np.float64),
            "abs_dir": np.zeros(T, dtype=np.float64),
            "count": np.zeros(T, dtype=np.float64),
        }
        for name in direction_names
    }


def _init_combo_stats(T, direction_names):
    d = len(direction_names)
    return {
        "names": list(direction_names),
        "gram": np.zeros((T, d, d), dtype=np.float64),
        "rhs": np.zeros((T, d), dtype=np.float64),
        "target2": np.zeros(T, dtype=np.float64),
        "count": np.zeros(T, dtype=np.float64),
    }


def _update_direction_stats(stats, step, directions, target):
    target2_sample = target.square().sum(dim=(1, 2))
    for name, direction in directions.items():
        dot = direction * target
        direction2 = direction.square()
        unit_err = target - direction
        stats[name]["dot"][step] += float(dot.sum())
        stats[name]["dir2"][step] += float(direction2.sum())
        stats[name]["target2"][step] += float(target.square().sum())
        stats[name]["unit_sse"][step] += float(unit_err.square().sum())
        stats[name]["abs_dir"][step] += float(direction.abs().sum())
        stats[name]["count"][step] += target.numel()
        unit_sse_sample = unit_err.square().sum(dim=(1, 2))
        stats[name]["unit_improved"][step] += float((unit_sse_sample < target2_sample).sum())
        stats[name]["sample_count"][step] += float(target.shape[0])


def _update_combo_stats(combo, step, directions, target):
    names = combo["names"]
    dmat = torch.stack([directions[name].reshape(-1) for name in names], dim=0)
    y = target.reshape(-1)
    combo["gram"][step] += (dmat @ dmat.t()).detach().double().cpu().numpy()
    combo["rhs"][step] += (dmat @ y).detach().double().cpu().numpy()
    combo["target2"][step] += float((y * y).sum())
    combo["count"][step] += y.numel()


def _direction_rows(stats):
    rows = []
    for name, acc in stats.items():
        T = len(acc["count"])
        for t in range(T):
            cnt = max(acc["count"][t], 1.0)
            scnt = max(acc["sample_count"][t], 1.0)
            dot = acc["dot"][t]
            dir2 = acc["dir2"][t]
            target2 = acc["target2"][t]
            raw_mse = target2 / cnt
            unit_mse = acc["unit_sse"][t] / cnt
            lambda_unconstrained = dot / max(dir2, 1e-12)
            lambda_pos = max(lambda_unconstrained, 0.0)
            lambda_01 = min(max(lambda_unconstrained, 0.0), 1.0)
            opt_sse = target2 - 2.0 * lambda_unconstrained * dot + lambda_unconstrained ** 2 * dir2
            pos_sse = target2 - 2.0 * lambda_pos * dot + lambda_pos ** 2 * dir2
            clip_sse = target2 - 2.0 * lambda_01 * dot + lambda_01 ** 2 * dir2
            denom = (dir2 * target2) ** 0.5
            rows.append({
                "direction": name,
                "t": t,
                "raw_mse": raw_mse,
                "unit_mse": unit_mse,
                "unit_mse_improve_pct": (raw_mse - unit_mse) / max(raw_mse, 1e-12) * 100.0,
                "unit_sample_improve_rate": acc["unit_improved"][t] / scnt,
                "lambda_unconstrained": lambda_unconstrained,
                "lambda_positive": lambda_pos,
                "lambda_0_1": lambda_01,
                "opt_mse": opt_sse / cnt,
                "opt_mse_improve_pct": (target2 - opt_sse) / max(target2, 1e-12) * 100.0,
                "positive_mse": pos_sse / cnt,
                "positive_mse_improve_pct": (target2 - pos_sse) / max(target2, 1e-12) * 100.0,
                "clip01_mse": clip_sse / cnt,
                "clip01_mse_improve_pct": (target2 - clip_sse) / max(target2, 1e-12) * 100.0,
                "alignment_cosine": dot / max(denom, 1e-12),
                "mean_abs_direction": acc["abs_dir"][t] / cnt,
            })
    return rows


def _combo_rows(combo, ridge):
    rows = []
    names = combo["names"]
    for t in range(combo["gram"].shape[0]):
        gram = combo["gram"][t]
        rhs = combo["rhs"][t]
        target2 = combo["target2"][t]
        cnt = max(combo["count"][t], 1.0)
        reg = ridge * np.trace(gram) / max(gram.shape[0], 1)
        coef = np.linalg.solve(gram + (reg + 1e-12) * np.eye(gram.shape[0]), rhs)
        sse = target2 - 2.0 * float(coef @ rhs) + float(coef @ gram @ coef)
        raw_mse = target2 / cnt
        combo_mse = sse / cnt
        rows.append({
            "t": t,
            "raw_mse": raw_mse,
            "combo_mse": combo_mse,
            "combo_mse_improve_pct": (raw_mse - combo_mse) / max(raw_mse, 1e-12) * 100.0,
            **{f"coef__{name}": float(value) for name, value in zip(names, coef)},
        })
    return rows


def _summarize_direction_rows(rows):
    summary = {}
    for name in sorted({row["direction"] for row in rows}):
        cur = [row for row in rows if row["direction"] == name]
        summary[name] = {
            "mean_alignment_cosine": float(np.mean([r["alignment_cosine"] for r in cur])),
            "mean_lambda_unconstrained": float(np.mean([r["lambda_unconstrained"] for r in cur])),
            "mean_lambda_0_1": float(np.mean([r["lambda_0_1"] for r in cur])),
            "mean_unit_improve_pct": float(np.mean([r["unit_mse_improve_pct"] for r in cur])),
            "mean_opt_improve_pct": float(np.mean([r["opt_mse_improve_pct"] for r in cur])),
            "mean_positive_improve_pct": float(np.mean([r["positive_mse_improve_pct"] for r in cur])),
            "mean_abs_direction": float(np.mean([r["mean_abs_direction"] for r in cur])),
            "positive_lambda_steps": int(sum(r["lambda_unconstrained"] > 0.0 for r in cur)),
            "negative_lambda_steps": int(sum(r["lambda_unconstrained"] < 0.0 for r in cur)),
        }
    return summary


def _summarize_combo_rows(rows):
    return {
        "mean_combo_improve_pct": float(np.mean([r["combo_mse_improve_pct"] for r in rows])),
        "max_combo_improve_pct": float(np.max([r["combo_mse_improve_pct"] for r in rows])),
        "min_combo_improve_pct": float(np.min([r["combo_mse_improve_pct"] for r in rows])),
    }


@torch.no_grad()
def diagnose(exp, loader, num_batches, seed, kernel_size, combo_names, ridge):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = exp.model
    device = exp.device
    T = int(model.num_timesteps)

    direction_names = list(_directions(
        torch.zeros(1, exp.pred_len, exp.dataset.num_features, device=device),
        torch.zeros(1, exp.pred_len, exp.dataset.num_features, device=device),
        torch.zeros(1, exp.windows, exp.dataset.num_features, device=device),
        kernel_size,
    ).keys())
    direction_stats = _init_direction_stats(T, direction_names)
    combo_stats = _init_combo_stats(T, combo_names)

    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()

    done = 0
    for batch in loader:
        if num_batches > 0 and done >= num_batches:
            break
        batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
        prep = prepare_batch(exp, batch_x, batch_y, batch_x_mark, batch_y_mark)
        bx, bxm = prep["batch_x"], prep["batch_x_mark"]
        Y0 = prep["Y0"]
        y_sigma = prep["y_sigma"]
        y_0_hat = prep["y_0_hat"]
        gx = prep["gx"].clamp_min(EPS)
        y_sigma_used = y_sigma if getattr(exp, "use_sigma_y0", True) else gx
        B = Y0.shape[0]

        for step in range(T):
            t_vec = torch.full((B,), step, dtype=torch.long, device=device)
            true_eps = torch.randn_like(Y0)
            forward_noise = cal_forward_noise(
                model.betas_tilde, model.betas_bar, gx, y_sigma_used, t_vec
            )
            y_t = q_sample(
                Y0,
                y_0_hat,
                model.alphas_bar_sqrt,
                model.one_minus_alphas_bar_sqrt,
                t_vec,
                noise=true_eps * torch.sqrt(forward_noise.clamp_min(EPS)),
            )
            eps_pred, sigma_theta = model(bx, bxm, y_t, y_0_hat, gx, t_vec)
            sqrt_alpha = extract(model.alphas_bar_sqrt, t_vec, y_t).clamp_min(EPS)
            noise_std = _sampler_noise_std(exp, y_t, gx, sigma_theta, t_vec)
            x0_raw = (
                y_t - (1.0 - sqrt_alpha) * y_0_hat - eps_pred * noise_std
            ) / sqrt_alpha
            target = Y0 - x0_raw
            directions = _directions(x0_raw, y_0_hat, bx, kernel_size)
            _update_direction_stats(direction_stats, step, directions, target)
            _update_combo_stats(combo_stats, step, directions, target)

        done += 1
        print(f"processed batch {done} (B={B})", flush=True)

    dir_rows = _direction_rows(direction_stats)
    combo_rows = _combo_rows(combo_stats, ridge)
    return dir_rows, combo_rows, done


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default="")
    parser.add_argument("--data_path", default="")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--num_batches", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260709)
    parser.add_argument("--kernel_size", type=int, default=25)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument(
        "--combo_names",
        default="prior_to_fx,away_from_fx,history_anchor,away_from_history,boundary_first,boundary_lf,smooth_self",
    )
    parser.add_argument("--out_dir", default="diagnostics/x0_direction_bank")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    ckpt_dir = resolve_checkpoint_dir(args.checkpoint)
    config_arg = str(Path(args.config).resolve()) if args.config else ""
    data_path_override = str(Path(args.data_path).resolve()) if args.data_path else ""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    args_dict = load_args_dict(config_arg, ckpt_dir)
    exp = build_experiment(
        args_dict,
        ckpt_dir,
        args.device,
        data_path_override,
        fast=args.fast,
    )
    combo_names = [name.strip() for name in args.combo_names.split(",") if name.strip()]
    loader = {"train": exp.train_loader, "val": exp.val_loader, "test": exp.test_loader}[args.split]

    dir_rows, combo_rows, done = diagnose(
        exp, loader, args.num_batches, args.seed, args.kernel_size,
        combo_names, args.ridge,
    )

    dir_csv = out_dir / f"x0_direction_bank_{args.split}.csv"
    combo_csv = out_dir / f"x0_direction_combo_{args.split}.csv"
    _write_csv(dir_csv, dir_rows)
    _write_csv(combo_csv, combo_rows)

    result = {
        "checkpoint": str(ckpt_dir),
        "split": args.split,
        "num_batches": done,
        "seed": args.seed,
        "use_sigma_y0": bool(getattr(exp, "use_sigma_y0", True)),
        "kernel_size": int(args.kernel_size),
        "direction_summary": _summarize_direction_rows(dir_rows),
        "combo_summary": _summarize_combo_rows(combo_rows),
        "direction_csv": str(dir_csv),
        "combo_csv": str(combo_csv),
    }
    json_path = out_dir / f"x0_direction_bank_{args.split}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"[x0-direction-bank] wrote {json_path}")
    print(f"[x0-direction-bank] wrote {dir_csv}")
    print(f"[x0-direction-bank] wrote {combo_csv}")


if __name__ == "__main__":
    main()
