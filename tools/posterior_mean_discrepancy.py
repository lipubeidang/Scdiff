import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from src.experiments.NsDiff import NsDiffForecast, EPS
from src.layer.nsdiff_utils import extract, calc_gammas, q_sample


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _make_exp(args_json, device, n_batches):
    cfg = _load_json(args_json)
    keep = set(NsDiffForecast.__dataclass_fields__.keys())
    kwargs = {k: v for k, v in cfg.items() if k in keep}
    kwargs["device"] = device
    kwargs["num_worker"] = 0
    kwargs["fast_test"] = True
    kwargs["fast_val"] = True
    exp = NsDiffForecast(**kwargs)
    exp._init_data_loader(shuffle=False, fast_test=True, fast_val=True)
    exp._init_model()
    exp.model.load_state_dict(torch.load(Path(args_json).with_name("model.pth"), map_location=device))
    exp.cond_pred_model.load_state_dict(torch.load(Path(args_json).with_name("cond_pred_model.pth"), map_location=device))
    exp.cond_pred_model_g.load_state_dict(torch.load(Path(args_json).with_name("cond_pred_model_g.pth"), map_location=device))
    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()
    exp._diag_n_batches = int(n_batches)
    return exp


def _reverse_mean_pe(model, y_t, y0_hat, gx, eps_theta, t):
    betas_bar = extract(model.betas_bar, t, y_t)
    sqrt_alpha_bar_t = extract(model.alphas_bar_sqrt, t, y_t)
    noise = betas_bar * gx
    y0_reparam = (
        y_t - (1.0 - sqrt_alpha_bar_t) * y0_hat - eps_theta * torch.sqrt(noise.clamp_min(EPS))
    ) / sqrt_alpha_bar_t.clamp_min(EPS)
    gamma_0, gamma_1, gamma_2 = calc_gammas(
        model.alphas,
        model.alphas_cumprod,
        model.alphas_cumprod_sum,
        model.alphas_cumprod_prev,
        model.alphas_cumprod_sum_prev,
        model.betas_tilde_m_1,
        model.betas_bar_m_1,
        gx,
        gx,
        t,
    )
    return gamma_0 * y0_reparam + gamma_1 * y_t + gamma_2 * y0_hat


def _true_posterior_mean_pe(model, y_t, y0, y0_hat, gx, t):
    gamma_0, gamma_1, gamma_2 = calc_gammas(
        model.alphas,
        model.alphas_cumprod,
        model.alphas_cumprod_sum,
        model.alphas_cumprod_prev,
        model.alphas_cumprod_sum_prev,
        model.betas_tilde_m_1,
        model.betas_bar_m_1,
        gx,
        gx,
        t,
    )
    return gamma_0 * y0 + gamma_1 * y_t + gamma_2 * y0_hat


def _lowfreq_ratio(delta, k):
    # delta: B,H,C. Use rFFT energy along horizon; first k bins are low-frequency.
    freq = torch.fft.rfft(delta.float(), dim=1)
    energy = freq.abs().square()
    total = energy.sum(dim=1).clamp_min(1e-12)
    low = energy[:, : min(int(k), energy.shape[1]), :].sum(dim=1)
    return (low / total).mean().item()


def _corrcoef(a, b):
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    a = a - a.mean()
    b = b - b.mean()
    denom = torch.sqrt((a.square().sum() * b.square().sum()).clamp_min(1e-12))
    return (a * b).sum().div(denom).item()


def run(args):
    exp = _make_exp(Path(args.ckpt_dir) / "args.json", args.device, args.n_batches)
    model = exp.model
    dev = torch.device(args.device)
    T = int(model.num_timesteps)
    H = int(exp.pred_len)
    C = int(exp.dataset.num_features)
    low_k = int(args.low_k)

    rows = []
    global_delta_sum = 0.0
    global_delta_count = 0
    global_low_ratio_sum = 0.0
    global_low_ratio_count = 0
    horizon_energy = torch.zeros(H, device=dev)
    horizon_count = 0
    corr_pairs_mean = []
    corr_pairs_slope = []

    with torch.no_grad():
        for bi, batch in enumerate(exp.test_loader):
            if bi >= int(args.n_batches):
                break
            if len(batch) == 6:
                batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
            else:
                batch_x, batch_y, batch_x_mark, batch_y_mark = batch

            batch_x = batch_x.float().to(dev)
            batch_y = batch_y.float().to(dev)
            batch_x_mark = batch_x_mark.float().to(dev)
            batch_y_mark = batch_y_mark.float().to(dev)

            batch_y_mark_input = torch.cat([batch_x_mark[:, -exp.label_len:, :], batch_y_mark], dim=1)
            dec_inp_pred = torch.zeros(
                [batch_x.size(0), exp.pred_len, exp.dataset.num_features], device=dev
            )
            dec_inp_label = batch_x[:, -exp.label_len :, :]
            dec_inp = torch.cat([dec_inp_label, dec_inp_pred], dim=1)

            y0_hat, _ = exp.cond_pred_model(batch_x, batch_x_mark, dec_inp, batch_y_mark_input)
            gx = exp.cond_pred_model_g(batch_x).clamp_min(EPS)
            y0 = batch_y[:, -exp.pred_len :, :]

            hist_slope = batch_x[:, -1:, :] - batch_x[:, -2:-1, :]

            for t_int in range(T):
                t = torch.full((batch_x.shape[0],), t_int, device=dev, dtype=torch.long)
                betas_bar = extract(model.betas_bar, t, y0)
                noise = torch.randn_like(y0) * torch.sqrt((betas_bar * gx).clamp_min(EPS))
                y_t = q_sample(
                    y0,
                    y0_hat,
                    model.alphas_bar_sqrt,
                    model.one_minus_alphas_bar_sqrt,
                    t,
                    noise=noise,
                )
                eps_theta, _sigma_theta = model(batch_x, batch_x_mark, y_t, y0_hat, gx, t)
                mu_raw = _reverse_mean_pe(model, y_t, y0_hat, gx, eps_theta, t)
                mu_true = _true_posterior_mean_pe(model, y_t, y0, y0_hat, gx, t)
                delta = mu_true - mu_raw

                mse = delta.square().mean().item()
                abs_mean = delta.abs().mean().item()
                low_ratio = _lowfreq_ratio(delta, low_k)
                signed_bias = delta.mean().item()
                first_abs = delta[:, : max(1, H // 4), :].abs().mean().item()
                last_abs = delta[:, -max(1, H // 4) :, :].abs().mean().item()

                rows.append(
                    {
                        "t": t_int,
                        "delta_mse": mse,
                        "delta_abs_mean": abs_mean,
                        "lowfreq_ratio": low_ratio,
                        "signed_bias": signed_bias,
                        "first_quarter_abs": first_abs,
                        "last_quarter_abs": last_abs,
                        "last_over_first": last_abs / max(first_abs, 1e-12),
                    }
                )
                global_delta_sum += mse
                global_delta_count += 1
                global_low_ratio_sum += low_ratio
                global_low_ratio_count += 1
                horizon_energy += delta.square().mean(dim=(0, 2))
                horizon_count += 1

                delta_mean = delta.mean(dim=1, keepdim=True)
                corr_pairs_mean.append((delta_mean.detach(), hist_slope.detach()))

                h = torch.linspace(-1.0, 1.0, H, device=dev).view(1, H, 1)
                denom = h.square().sum().clamp_min(1e-12)
                delta_slope = (delta * h).sum(dim=1, keepdim=True) / denom
                corr_pairs_slope.append((delta_slope.detach(), hist_slope.detach()))

    if not rows:
        raise RuntimeError("no batches processed")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "posterior_mean_discrepancy_by_t.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        keys = list(rows[0].keys())
        f.write(",".join(keys) + "\n")
        for row in rows:
            f.write(",".join(str(row[k]) for k in keys) + "\n")

    horizon = (horizon_energy / max(horizon_count, 1)).detach().cpu().numpy()
    horizon_path = outdir / "posterior_mean_discrepancy_by_horizon.csv"
    with open(horizon_path, "w", encoding="utf-8") as f:
        f.write("h,delta_energy\n")
        for i, val in enumerate(horizon):
            f.write(f"{i + 1},{float(val)}\n")

    dm, hs = zip(*corr_pairs_mean)
    ds, hs2 = zip(*corr_pairs_slope)
    corr_mean = _corrcoef(torch.cat(dm), torch.cat(hs))
    corr_slope = _corrcoef(torch.cat(ds), torch.cat(hs2))

    summary = {
        "checkpoint": str(args.ckpt_dir),
        "dataset": exp.dataset_type,
        "num_batches": int(args.n_batches),
        "T": T,
        "pred_len": H,
        "num_features": C,
        "low_k": low_k,
        "mean_delta_mse": global_delta_sum / max(global_delta_count, 1),
        "mean_lowfreq_ratio": global_low_ratio_sum / max(global_low_ratio_count, 1),
        "corr_delta_mean_with_history_slope": corr_mean,
        "corr_delta_slope_with_history_slope": corr_slope,
        "horizon_last_over_first_energy": float(
            horizon[-max(1, H // 4) :].mean() / max(horizon[: max(1, H // 4)].mean(), 1e-12)
        ),
    }
    summary_path = outdir / "posterior_mean_discrepancy_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"by_t     -> {csv_path}")
    print(f"by_h     -> {horizon_path}")
    print(f"summary  -> {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n_batches", type=int, default=8)
    parser.add_argument("--low_k", type=int, default=8)
    parser.add_argument("--outdir", default="./diagnostics/posterior_mean_discrepancy")
    run(parser.parse_args())
