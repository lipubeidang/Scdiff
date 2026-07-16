import argparse
import json
import os
import random
import sys
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


def _lowpass_1d(x, kernel_size):
    kernel_size = int(kernel_size)
    if kernel_size <= 1:
        return x
    if kernel_size % 2 == 0:
        kernel_size += 1
    pad = kernel_size // 2
    x3 = x.unsqueeze(1)
    x3 = F.pad(x3, (pad, pad), mode="replicate")
    return F.avg_pool1d(x3, kernel_size=kernel_size, stride=1).squeeze(1)


def _history_anchor(cond, horizon):
    last = cond[:, -1:]
    tail = cond[:, -min(24, cond.shape[1]):]
    if tail.shape[1] > 1:
        slope = (tail[:, -1:] - tail[:, :1]) / float(tail.shape[1] - 1)
    else:
        slope = torch.zeros_like(last)
    steps = torch.arange(1, horizon + 1, device=cond.device, dtype=cond.dtype).view(1, horizon)
    return last + steps * slope


def _correct_x0_temporal_simdiff(self, x0_pred, x_t, conditioning, alpha_t, step):
    cfg = self.configs
    strength = float(getattr(cfg, "temporal_x0_strength", 0.0))
    if strength <= 0.0:
        return x0_pred

    k_steps = max(int(getattr(cfg, "s_steps", 1)), 1)
    start_ratio = float(getattr(cfg, "temporal_x0_start_ratio", 1.0))
    start_step = max(1, int(round(k_steps * start_ratio)))
    if int(step) > start_step:
        return x0_pred

    # Same late-stage emphasis as the NsDiff temporal-eps variant.
    progress = 1.0 - (float(max(int(step) - 1, 0)) / float(start_step))
    step_weight = strength * (min(1.0, max(0.0, progress)) ** float(getattr(cfg, "temporal_x0_time_power", 2.0)))
    if step_weight <= 0.0:
        return x0_pred

    kernel = int(getattr(cfg, "temporal_x0_lowpass_kernel", 25))
    boundary_weight = float(getattr(cfg, "temporal_x0_boundary_weight", 0.5))
    anchor_weight = float(getattr(cfg, "temporal_x0_anchor_weight", 0.5))
    clip_ratio = float(getattr(cfg, "temporal_x0_clip_ratio", 0.5))

    anchor = _history_anchor(conditioning, x0_pred.shape[1])
    profile = torch.linspace(1.0, 0.0, x0_pred.shape[1], device=x0_pred.device, dtype=x0_pred.dtype).view(1, -1)
    boundary_delta = (anchor[:, :1] - x0_pred[:, :1]) * profile
    boundary_delta = _lowpass_1d(boundary_delta, kernel)
    anchor_delta = _lowpass_1d(anchor - x0_pred, kernel)
    delta = boundary_weight * boundary_delta + anchor_weight * anchor_delta

    if clip_ratio > 0.0:
        hist_scale = conditioning[:, -min(48, conditioning.shape[1]):].std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
        delta = delta.clamp(-clip_ratio * hist_scale, clip_ratio * hist_scale)

    # Current-state consistency: avoid a huge change in the implied eps.
    xt_tau = float(getattr(cfg, "temporal_x0_xt_gate_tau", 1.0))
    if xt_tau >= 0.0:
        alpha_t = alpha_t.clamp(1e-5, 0.999999)
        old_eps = (x_t - alpha_t.sqrt() * x0_pred) / (1.0 - alpha_t).sqrt().clamp(min=1e-6)
        new_x0 = x0_pred + delta
        new_eps = (x_t - alpha_t.sqrt() * new_x0) / (1.0 - alpha_t).sqrt().clamp(min=1e-6)
        eps_delta_rms = (new_eps - old_eps).square().mean(dim=1, keepdim=True).sqrt()
        gate = torch.sigmoid(float(getattr(cfg, "temporal_x0_xt_gate_k", 4.0)) * (xt_tau - eps_delta_rms))
    else:
        gate = 1.0
    return x0_pred + step_weight * gate * delta


def patch_simdiff_sampler(core):
    def _sample_with_ddim_alpha_bar_patched(self, x, conditioning, x_mark_enc, alpha_bar_batch,
                                            query_alpha_bar_batch=None):
        if query_alpha_bar_batch is None:
            query_alpha_bar_batch = alpha_bar_batch
        train_alpha = self.alphas_cumprod.to(device=x.device, dtype=x.dtype)
        delta_logsnr_buffer = None
        prev_x0_pred = None
        traj_record = [] if self.use_ts_nsc else None

        for step in range(self.configs.s_steps, 0, -1):
            alpha_t_val = alpha_bar_batch[:, step].clamp(1e-5, 0.999999)
            query_t_val = query_alpha_bar_batch[:, step].clamp(1e-5, 0.999999)
            base_logsnr_t = self._logsnr_from_alpha(query_t_val)
            effective_logsnr_t = base_logsnr_t
            if self.use_ts_nsc and delta_logsnr_buffer is not None:
                effective_logsnr_t = base_logsnr_t + delta_logsnr_buffer

            t_idx = (train_alpha.unsqueeze(0) - query_t_val.unsqueeze(1)).abs().argmin(dim=1)
            t_cur = t_idx.to(x.dtype)
            alpha_t = alpha_t_val.unsqueeze(-1)
            alpha_next = alpha_bar_batch[:, step - 1].unsqueeze(-1).clamp(1e-5, 0.999999)

            ls_kwargs = {}
            if self.use_logsnr_embedding:
                ls_kwargs["logsnr"] = effective_logsnr_t

            x0_pred = self.nn(x, t_cur, conditioning, x_mark_enc, **ls_kwargs)
            x0_pred = _correct_x0_temporal_simdiff(self, x0_pred, x, conditioning, alpha_t, step)
            eps = (x - alpha_t.sqrt() * x0_pred) / (1.0 - alpha_t).sqrt().clamp(min=1e-6)

            if self.use_ts_nsc:
                delta_logsnr_buffer, info = self.ts_nsc(
                    x_t=x, x0_pred=x0_pred, eps_pred=eps,
                    prev_x0_pred=prev_x0_pred,
                    base_logsnr=base_logsnr_t,
                )
                prev_x0_pred = x0_pred.detach()
                traj_record.append({k: v.detach().cpu() for k, v in info.items()})

            eta = float(getattr(self, "_sample_eta", getattr(self.configs, "sample_eta", 0.0)))
            if eta > 0.0:
                ratio = ((1.0 - alpha_next) / (1.0 - alpha_t)).clamp(min=0.0)
                sigma = eta * (ratio * (1.0 - alpha_t / alpha_next)).clamp(min=0.0).sqrt()
                coef = (1.0 - alpha_next - sigma ** 2).clamp(min=0.0).sqrt()
                x = alpha_next.sqrt() * x0_pred + coef * eps + sigma * torch.randn_like(x)
            else:
                x = alpha_next.sqrt() * x0_pred + (1.0 - alpha_next).sqrt() * eps

        final_query = query_alpha_bar_batch[:, 0].clamp(1e-5, 0.999999)
        final_base_logsnr = self._logsnr_from_alpha(final_query)
        final_effective_ls = final_base_logsnr
        if self.use_ts_nsc and delta_logsnr_buffer is not None:
            final_effective_ls = final_base_logsnr + delta_logsnr_buffer

        t_final = (train_alpha.unsqueeze(0) - final_query.unsqueeze(1)).abs().argmin(dim=1).to(x.dtype)
        ls_kwargs = {}
        if self.use_logsnr_embedding:
            ls_kwargs["logsnr"] = final_effective_ls
        out = self.nn(x, t_final, conditioning, x_mark_enc, **ls_kwargs)
        out = _correct_x0_temporal_simdiff(
            self, out, x, conditioning, final_query.unsqueeze(-1), 1
        )

        if self.use_ts_nsc:
            self.last_ts_nsc_traj = traj_record
        return out

    core._sample_with_ddim_alpha_bar = MethodType(_sample_with_ddim_alpha_bar_patched, core)


def build_args(simdiff_root, sample_times, batch_size):
    return SimpleNamespace(
        task_name="long_term_forecast", is_training=0, model_id="ETTh1_336_168",
        model="SimDiff", data="ETTh1", root_path="./dataset/", data_path="ETTh1.csv",
        features="M", target="OT", freq="h", checkpoints="./checkpoints/",
        seq_len=336, label_len=48, pred_len=168, seasonal_patterns="Monthly", inverse=False,
        enc_in=7, dec_in=7, c_out=7, d_model=128, n_heads=8, num_heads=8,
        e_layers=1, d_layers=1, d_ff=256, moving_avg=25, factor=1, distil=True,
        dropout=0.0, skip_dropout=0.4, embed="timeF", activation="gelu", output_attention=False,
        expand=2, d_conv=4, top_k=5, num_kernels=6, channel_independence=1,
        decomp_method="moving_avg", use_norm=1, down_sampling_layers=0,
        down_sampling_window=1, down_sampling_method=None, seg_len=48,
        stride=8, patch_len=16, coss=5.0, rmom=5, n_b=5,
        sample_times=sample_times, vs_times=20, is_diff=1, s_steps=3,
        skip_type="time_quadratic", sampler_schedule="time_uniform",
        method="multistep", lower_order_final="true", order=2, diff_steps=100,
        use_mom=1, new_norm=1, use_shuffle=1, use_first=0,
        num_bands=4, g_min=0.5, g_max=2.0, lambda_calib=0.1,
        use_residual_diff=1, baseline_ma_kernel=25,
        twha_rho_near=1.5, twha_rho_far=0.7, twha_horizon_power=2.0, twha_logsnr_scale=10.0,
        use_snr_adapter=0, snr_adapter_channel_wise=0, snr_adapter_sigma_floor=0.0,
        snr_adapter_sigma_scale=0.5, snr_adapter_w_trend=0.45, snr_adapter_w_drift=0.25,
        snr_adapter_w_aper=0.20, snr_adapter_w_resid=0.10, snr_adapter_accum_ramp=1.0,
        use_tc_ans=0, tc_ans_mode="none", gamma_min=0.7, gamma_max=1.3,
        dataset_gamma=1.0, channel_gamma_list="", use_logsnr_embedding=0,
        save_snr_trajectory=0, use_ts_nsc=0, ts_nsc_delta_max=2.0, ts_nsc_k=1.0,
        ts_nsc_conf_min=0.0, ts_nsc_conf_max=1.0, ts_nsc_use_scale_health=1,
        ts_nsc_use_traj_consistency=1, ts_nsc_use_freq_health=0, ts_nsc_apply_to_next_step=1,
        adaptive_noise=0, adaptive_noise_mode="horizon", adaptive_noise_lambda=0.3,
        adaptive_noise_hidden=128, adaptive_noise_reg=0.0, adaptive_noise_var_floor=0.04,
        adaptive_patch_len=16, use_slow_perturb=0, slow_gamma=0.05, slow_prob=0.2,
        slow_lambda=0.1, slow_mode="mix", slow_posttrain_only=0,
        use_trend_head=0, trend_kernel=25, trend_individual=1,
        sample_eta=0.0, crps_spread_scale=1.0, crps_sweep=0,
        crps_sweep_batches=30, crps_eta_grid="0.0", crps_kappa_grid="1.0",
        num_workers=0, itr=1, train_epochs=100, batch_size=batch_size,
        patience=10, learning_rate=0.0001, des="Exp", loss="MSE", loss_type="MAE",
        lradj="type1", use_amp=False, use_gpu=torch.cuda.is_available(), gpu=0,
        use_multi_gpu=False, devices="0", device_ids=[0], use_dtw=False,
        augmentation_ratio=0, seed=2021, jitter=False, scaling=False, permutation=False,
        randompermutation=False, magwarp=False, timewarp=False, windowslice=False,
        windowwarp=False, rotation=False, spawner=False, dtwwarp=False, shapedtwwarp=False,
        wdba=False, discdtw=False, discsjdtw=False, discsdtw=False, extra_tag="",
        use_error_probe=0, probe_batches=20, probe_save_dir="", probe_t_sensitivity=0,
        temporal_x0_strength=0.0, temporal_x0_start_ratio=1.0,
        temporal_x0_lowpass_kernel=25, temporal_x0_boundary_weight=0.5,
        temporal_x0_anchor_weight=0.5, temporal_x0_clip_ratio=0.5,
        temporal_x0_time_power=2.0, temporal_x0_xt_gate_tau=1.0,
        temporal_x0_xt_gate_k=4.0,
    )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(exp, loader, test_data, sample_times, seed):
    from utils.metrics import metric, CRPS

    set_seed(seed)
    exp.model.eval()
    preds, trues = [], []
    crps_sum = 0.0
    crps_count = 0
    f_dim = -1 if exp.args.features == "MS" else 0
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
            batch_x = batch_x.float().to(exp.device)
            batch_y = batch_y.float().to(exp.device)
            batch_x_mark = batch_x_mark.float().to(exp.device)
            batch_y_mark = batch_y_mark.float().to(exp.device)

            dec_inp = torch.zeros_like(batch_y[:, -exp.args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :exp.args.label_len, :], dec_inp], dim=1).float().to(exp.device)
            outputs, sampless = exp.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, sample_times=sample_times)

            outputs = outputs[:, -exp.args.pred_len:, :].detach().cpu().numpy()
            true = batch_y[:, -exp.args.pred_len:, :].detach().cpu().numpy()
            sample_preds = sampless.detach().cpu().numpy()
            outputs = outputs[:, :, f_dim:]
            true = true[:, :, f_dim:]
            sample_preds = sample_preds[:, :, :, f_dim:]
            crps_sum += CRPS(sample_preds, true, sample_axis=1) * true.size
            crps_count += true.size
            preds.append(outputs)
            trues.append(true)
    preds = np.array(preds).reshape(-1, exp.args.pred_len, exp.args.enc_in)
    trues = np.array(trues).reshape(-1, exp.args.pred_len, exp.args.enc_in)
    mae, mse, rmse, mape, mspe = metric(preds, trues)
    return {
        "mse": float(mse),
        "mae": float(mae),
        "rmse": float(rmse),
        "crps": float(crps_sum / max(crps_count, 1)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simdiff_root", default=r"D:\vsproject\TIMESERIES\simdiff")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--sample_times", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--eval_seed", type=int, default=20260709)
    parser.add_argument("--strength", type=float, default=0.2)
    parser.add_argument("--xt_gate_tau", type=float, default=1.0)
    parser.add_argument("--out_dir", default="diagnostics/simdiff_temporal_x0_etth1")
    args = parser.parse_args()

    simdiff_root = Path(args.simdiff_root).resolve()
    sys.path.insert(0, str(simdiff_root))
    os.chdir(simdiff_root)

    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

    ckpt = Path(args.checkpoint) if args.checkpoint else (
        simdiff_root / "checkpoints" /
        "long_term_forecast_ETTh1_336_168_SimDiff_ETTh1_ftM_sl336_ll48_pl168_dm128_nh8_el1_dl1_df256_expand2_dc4_fc1_ebtimeF_dtTrue_Exp_0" /
        "checkpoint.pth"
    )
    exp_args = build_args(simdiff_root, args.sample_times, args.batch_size)
    exp = Exp_Long_Term_Forecast(exp_args)
    exp.model.load_state_dict(torch.load(ckpt, map_location=exp.device))
    test_data, test_loader = exp._get_data(flag="test")
    core = exp._core_model()
    patch_simdiff_sampler(core)

    core.configs.temporal_x0_strength = 0.0
    baseline = evaluate(exp, test_loader, test_data, args.sample_times, args.eval_seed)

    core.configs.temporal_x0_strength = float(args.strength)
    core.configs.temporal_x0_xt_gate_tau = float(args.xt_gate_tau)
    temporal = evaluate(exp, test_loader, test_data, args.sample_times, args.eval_seed)
    delta = {k: temporal[k] - baseline[k] for k in baseline}
    pct = {k: 100.0 * delta[k] / baseline[k] for k in baseline if baseline[k] != 0.0}

    result = {
        "checkpoint": str(ckpt),
        "sample_times": args.sample_times,
        "eval_seed": args.eval_seed,
        "strength": args.strength,
        "xt_gate_tau": args.xt_gate_tau,
        "baseline": baseline,
        "temporal_x0": temporal,
        "delta": delta,
        "delta_percent": pct,
    }
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = Path.cwd().parent / "NsDiff" / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "simdiff_etth1_temporal_x0.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"[simdiff-temporal-x0] wrote {out_path}")


if __name__ == "__main__":
    main()
