"""Record paired X_T -> X_0 trajectories on the first ETTh1 test batch.

The script produces one human-readable 21-row CSV per method and one NPZ with
all pointwise tensors.  Baseline and MC share the same checkpoint.  PRIDGE uses
its separately trained checkpoint and exposes both the raw F_X/G_X prior draw
and the bridge-transformed X_T state.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.experiments.NsDiff import NsDiffForecast  # noqa: E402
from src.layer.marginal_consistent_sampling import (  # noqa: E402
    p_sample_loop_pe_marginal_consistent,
)
from src.layer.nsdiff_utils import EPS, p_sample_loop_pe  # noqa: E402
from tools.paired_sssc_eval import (  # noqa: E402
    load_checkpoint_into_experiment,
    locate_checkpoint_files,
)


FEATURE_NAMES = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_exp(device: str, seed: int, with_pridge: bool) -> NsDiffForecast:
    exp = NsDiffForecast(
        model_type="XtTrajectoryPRIDGE" if with_pridge else "XtTrajectoryBaseline",
        dataset_type="ETTh1",
        device=device,
        batch_size=32,
        num_worker=0,
        horizon=1,
        pred_len=192,
        windows=168,
        load_pretrain=False,
        no_resume=True,
        beta_schedule="linear",
        diffusion_steps=20,
        use_sigma_y0=False,
        use_msm=False,
        msm_weight=0.0,
        use_ns_correction=False,
        use_terminal_adapter=0,
        terminal_start_scale=1.0,
        use_prior_bridge=with_pridge,
        prior_bridge_mode="distributional",
        prior_bridge_weight=0.1 if with_pridge else 0.0,
        prior_bridge_min_eta=0.2,
        prior_bridge_samples=4,
        use_marginal_consistency=0,
        fast_val=True,
        # Use the real, complete test split.  The first loader batch is then
        # the requested batch_size=32 instead of the 8-window fast-test subset.
        fast_test=False,
        metric_workers=0,
    )
    exp._setup_run(seed)
    return exp


def first_test_batch(exp: NsDiffForecast):
    batch = next(iter(exp.test_loader))
    batch_x, batch_y, origin_x, origin_y, x_mark, y_mark = batch
    return {
        "batch_x": batch_x.to(exp.device).float(),
        "batch_y": batch_y.to(exp.device).float(),
        "origin_x": origin_x.cpu().float(),
        "origin_y": origin_y.cpu().float(),
        "x_mark": x_mark.to(exp.device).float(),
        "y_mark": y_mark.to(exp.device).float(),
    }


@torch.no_grad()
def compute_prior(exp: NsDiffForecast, batch: dict[str, torch.Tensor]):
    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()
    batch_x = batch["batch_x"]
    x_mark = batch["x_mark"]
    y_mark = batch["y_mark"]
    y_mark_input = torch.cat(
        [x_mark[:, -exp.label_len :, :], y_mark], dim=1
    )
    dec_zeros = torch.zeros(
        batch_x.size(0), exp.pred_len, exp.dataset.num_features,
        device=exp.device,
    )
    dec_input = torch.cat(
        [batch_x[:, -exp.label_len :, :], dec_zeros], dim=1
    )
    fx, _ = exp.cond_pred_model(batch_x, x_mark, dec_input, y_mark_input)
    gx = exp.cond_pred_model_g(batch_x).clamp_min(EPS)
    return fx, gx


def sampler_args(exp: NsDiffForecast, batch, fx, gx):
    return (
        exp.model,
        batch["batch_x"],
        batch["x_mark"],
        fx,
        gx,
        fx,
        exp.model.num_timesteps,
        exp.model.alphas,
        exp.model.one_minus_alphas_bar_sqrt,
        exp.model.alphas_cumprod,
        exp.model.alphas_cumprod_sum,
        exp.model.alphas_cumprod_prev,
        exp.model.alphas_cumprod_sum_prev,
        exp.model.betas_tilde,
        exp.model.betas_bar,
        exp.model.betas_tilde_m_1,
        exp.model.betas_bar_m_1,
    )


@torch.no_grad()
def run_baseline(exp, batch, fx, gx, eval_seed):
    seed_all(eval_seed)
    seq = p_sample_loop_pe(*sampler_args(exp, batch, fx, gx))
    raw_prior = seq[0]
    return torch.stack(seq), raw_prior


@torch.no_grad()
def run_mc(exp, batch, fx, gx, eval_seed, strength, norm):
    seed_all(eval_seed)
    seq = p_sample_loop_pe_marginal_consistent(
        *sampler_args(exp, batch, fx, gx),
        strength=strength,
        norm_mode=norm,
        start_ratio=1.0,
        x0_smooth=0.0,
        time_power=0.0,
        final_x0_smooth=0.0,
        group_size=1,
    )
    raw_prior = seq[0]
    return torch.stack(seq), raw_prior


@torch.no_grad()
def run_pridge(exp, batch, fx, gx, eval_seed):
    # Capture the raw F_X/G_X draw using the exact RNG state consumed by the
    # sampler.  Resetting immediately afterwards makes seq[0] exactly the
    # bridge transform of this raw draw.
    seed_all(eval_seed)
    z = torch.randn_like(fx)
    raw_prior = fx + torch.sqrt(gx) * z
    seed_all(eval_seed)
    seq = p_sample_loop_pe(
        *sampler_args(exp, batch, fx, gx),
        prior_terminal_bridge=exp.prior_terminal_bridge,
    )
    expected = exp.prior_terminal_bridge(raw_prior, fx, gx)
    if not torch.allclose(seq[0], expected, atol=1e-6, rtol=1e-5):
        raise RuntimeError("PRIDGE raw prior and sampler X_T do not share RNG")
    return torch.stack(seq), raw_prior


@torch.no_grad()
def build_training_xt_trajectory(exp, truth, fx, gx, eval_seed):
    """Closed-form states used to construct denoiser inputs during training.

    A single fixed epsilon is used for every t, yielding a coherent forward
    trajectory.  It is also the exact epsilon used by the inference prior
    F_X + sqrt(G_X) * epsilon after resetting the same seed.
    """
    seed_all(eval_seed)
    epsilon = torch.randn_like(fx)
    states = []
    for state_t in range(exp.model.num_timesteps, 0, -1):
        schedule_index = state_t - 1
        sqrt_alpha_bar = exp.model.alphas_bar_sqrt[schedule_index]
        forward_noise = exp.model.betas_bar[schedule_index] * gx
        x_t = (
            sqrt_alpha_bar * truth
            + (1.0 - sqrt_alpha_bar) * fx
            + epsilon * torch.sqrt(forward_noise.clamp_min(EPS))
        )
        states.append(x_t)
    states.append(truth)
    return torch.stack(states), epsilon


def inverse(exp: NsDiffForecast, tensor: torch.Tensor) -> torch.Tensor:
    shape = tensor.shape
    flat = tensor.detach().cpu().reshape(-1, shape[-2], shape[-1])
    return exp.scaler.inverse_transform(flat).reshape(shape).cpu()


def tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def summarize(
    exp: NsDiffForecast,
    method: str,
    trajectory: torch.Tensor,
    raw_prior: torch.Tensor,
    fx: torch.Tensor,
    gx: torch.Tensor,
    truth: torch.Tensor,
):
    trajectory_cpu = trajectory.detach().cpu()
    trajectory_real = inverse(exp, trajectory_cpu)
    raw_prior_real = inverse(exp, raw_prior.detach().cpu())
    fx_real = inverse(exp, fx.detach().cpu())
    truth_cpu = truth.detach().cpu()
    truth_real = inverse(exp, truth_cpu)
    raw_prior_flat = raw_prior_real.flatten()
    fx_real_flat = fx_real.flatten()
    gx_cpu = gx.detach().cpu()

    rows = []
    n_steps = int(exp.model.num_timesteps)
    for seq_index, xt in enumerate(trajectory_cpu):
        state_t = n_steps - seq_index
        xt_real = trajectory_real[seq_index]
        err_normalized = xt - truth_cpu
        err_real = xt_real - truth_real
        if state_t > 0:
            schedule_index = state_t - 1
            sqrt_ab = torch.sqrt(exp.model.alphas_cumprod[schedule_index]).cpu()
            forward_mean = sqrt_ab * truth_cpu + (1.0 - sqrt_ab) * fx.detach().cpu()
            forward_std = torch.sqrt(
                exp.model.betas_bar[schedule_index].cpu() * gx.detach().cpu()
            ).clamp_min(EPS)
            effective_z = (xt - forward_mean) / forward_std
            marginal_rmse = torch.sqrt((xt - forward_mean).square().mean())
            z_mean = effective_z.mean()
            z_std = effective_z.std(unbiased=False)
        else:
            schedule_index = -1
            marginal_rmse = torch.tensor(float("nan"))
            z_mean = torch.tensor(float("nan"))
            z_std = torch.tensor(float("nan"))
        flat = xt_real.flatten()
        rows.append({
            "method": method,
            "state": f"X_{state_t}",
            "state_t": state_t,
            "schedule_index": schedule_index,
            "source": (
                "PRIDGE(F_X+sqrt(G_X)*z)" if state_t == n_steps and method == "pridge"
                else "F_X+sqrt(G_X)*z" if state_t == n_steps
                else "reverse_step"
            ),
            "xt_mean_normalized": float(xt.mean()),
            "xt_std_normalized": float(xt.std(unbiased=False)),
            "mae_to_true_normalized": float(err_normalized.abs().mean()),
            "rmse_to_true_normalized": float(torch.sqrt(err_normalized.square().mean())),
            "xt_mean_real": float(flat.mean()),
            "xt_std_real": float(flat.std(unbiased=False)),
            "xt_min_real": float(flat.min()),
            "xt_q05_real": float(torch.quantile(flat, 0.05)),
            "xt_median_real": float(torch.quantile(flat, 0.50)),
            "xt_q95_real": float(torch.quantile(flat, 0.95)),
            "xt_max_real": float(flat.max()),
            "mae_to_true_real": float(err_real.abs().mean()),
            "rmse_to_true_real": float(torch.sqrt(err_real.square().mean())),
            "rmse_to_training_marginal_normalized": float(marginal_rmse),
            "effective_noise_z_mean": float(z_mean),
            "effective_noise_z_std": float(z_std),
            "fx_mean_real": float(fx_real_flat.mean()),
            "fx_std_real": float(fx_real_flat.std(unbiased=False)),
            "gx_mean_normalized_variance": float(gx_cpu.mean()),
            "raw_fx_gx_prior_mean_real": float(raw_prior_flat.mean()),
            "raw_fx_gx_prior_std_real": float(raw_prior_flat.std(unbiased=False)),
            "sample0_h0_HUFL_real": float(xt_real[0, 0, 0]),
            "sample0_h0_HULL_real": float(xt_real[0, 0, 1]),
            "sample0_h0_MUFL_real": float(xt_real[0, 0, 2]),
            "sample0_h0_MULL_real": float(xt_real[0, 0, 3]),
            "sample0_h0_LUFL_real": float(xt_real[0, 0, 4]),
            "sample0_h0_LULL_real": float(xt_real[0, 0, 5]),
            "sample0_h0_OT_real": float(xt_real[0, 0, 6]),
        })
    artifacts = {
        "trajectory_normalized": trajectory_cpu.numpy(),
        "trajectory_real": trajectory_real.numpy(),
        "raw_fx_gx_prior_normalized": raw_prior.detach().cpu().numpy(),
        "raw_fx_gx_prior_real": raw_prior_real.numpy(),
        "fx_normalized": fx.detach().cpu().numpy(),
        "fx_real": fx_real.numpy(),
        "gx_normalized_variance": gx.detach().cpu().numpy(),
        "truth_normalized": truth_cpu.numpy(),
        "truth_real": truth_real.numpy(),
    }
    return rows, artifacts


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def direct_state_rows(exp, method, training_seq, inference_seq):
    """Readable 21-row table containing direct state statistics and values."""
    train_real = inverse(exp, training_seq)
    infer_real = inverse(exp, inference_seq)
    rows = []
    for seq_index in range(training_seq.shape[0]):
        state_t = int(exp.model.num_timesteps) - seq_index
        train_norm = training_seq[seq_index].detach().cpu()
        infer_norm = inference_seq[seq_index].detach().cpu()
        train_r = train_real[seq_index]
        infer_r = infer_real[seq_index]
        row = {
            "method": method,
            "state": f"X_{state_t}",
            "state_t": state_t,
            "schedule_index": state_t - 1 if state_t > 0 else -1,
            "train_xt_mean_normalized": float(train_norm.mean()),
            "train_xt_std_normalized": float(train_norm.std(unbiased=False)),
            "train_xt_min_normalized": float(train_norm.min()),
            "train_xt_max_normalized": float(train_norm.max()),
            "infer_xt_mean_normalized": float(infer_norm.mean()),
            "infer_xt_std_normalized": float(infer_norm.std(unbiased=False)),
            "infer_xt_min_normalized": float(infer_norm.min()),
            "infer_xt_max_normalized": float(infer_norm.max()),
            "train_xt_mean_real": float(train_r.mean()),
            "train_xt_std_real": float(train_r.std(unbiased=False)),
            "infer_xt_mean_real": float(infer_r.mean()),
            "infer_xt_std_real": float(infer_r.std(unbiased=False)),
        }
        for feature_index, feature_name in enumerate(FEATURE_NAMES):
            row[f"train_sample0_h0_{feature_name}_normalized"] = float(
                train_norm[0, 0, feature_index]
            )
            row[f"infer_sample0_h0_{feature_name}_normalized"] = float(
                infer_norm[0, 0, feature_index]
            )
            row[f"train_sample0_h0_{feature_name}_real"] = float(
                train_r[0, 0, feature_index]
            )
            row[f"infer_sample0_h0_{feature_name}_real"] = float(
                infer_r[0, 0, feature_index]
            )
        rows.append(row)
    return rows


def write_exact_state_table_gzip(
    path, exp, training_seq, inference_seq, truth, fx, gx
):
    """Write every train/inference X_t scalar as a tidy compressed CSV."""
    train_norm = training_seq.detach().cpu().numpy()
    infer_norm = inference_seq.detach().cpu().numpy()
    train_real = inverse(exp, training_seq).numpy()
    infer_real = inverse(exp, inference_seq).numpy()
    truth_np = truth.detach().cpu().numpy()
    fx_np = fx.detach().cpu().numpy()
    gx_np = gx.detach().cpu().numpy()
    batch_size, horizon, n_features = truth_np.shape
    batch_index, horizon_index, feature_index = np.indices(
        (batch_size, horizon, n_features)
    )
    b_flat = batch_index.reshape(-1)
    h_flat = horizon_index.reshape(-1)
    f_flat = feature_index.reshape(-1)
    feature_names = np.asarray(FEATURE_NAMES, dtype=object)[f_flat]
    truth_flat = truth_np.reshape(-1)
    fx_flat = fx_np.reshape(-1)
    gx_flat = gx_np.reshape(-1)
    with gzip.open(path, "wt", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([
            "state_t", "schedule_index", "batch_index", "horizon_index",
            "feature_index", "feature", "train_xt_normalized",
            "infer_xt_normalized", "train_xt_real", "infer_xt_real",
            "true_x0_normalized", "fx_normalized", "gx_normalized_variance",
        ])
        for seq_index in range(training_seq.shape[0]):
            state_t = int(exp.model.num_timesteps) - seq_index
            schedule_index = state_t - 1 if state_t > 0 else -1
            count = b_flat.size
            writer.writerows(zip(
                np.full(count, state_t),
                np.full(count, schedule_index),
                b_flat,
                h_flat,
                f_flat,
                feature_names,
                train_norm[seq_index].reshape(-1),
                infer_norm[seq_index].reshape(-1),
                train_real[seq_index].reshape(-1),
                infer_real[seq_index].reshape(-1),
                truth_flat,
                fx_flat,
                gx_flat,
            ))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_ckpt", required=True)
    parser.add_argument("--pridge_ckpt", required=True)
    parser.add_argument("--out_dir", default="diagnostics/xt_trajectory_etth1_seed1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260711)
    parser.add_argument("--mc_strength", type=float, default=0.5)
    parser.add_argument("--mc_norm", default="channel")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_exp = make_exp(args.device, args.seed, with_pridge=False)
    base_checkpoint_dir = Path(args.base_ckpt).resolve()
    load_checkpoint_into_experiment(
        base_exp,
        base_checkpoint_dir,
        locate_checkpoint_files(base_checkpoint_dir),
    )
    batch = first_test_batch(base_exp)
    fx_base, gx_base = compute_prior(base_exp, batch)
    truth = batch["batch_y"][:, -base_exp.pred_len :, :]

    baseline_seq, baseline_raw = run_baseline(
        base_exp, batch, fx_base, gx_base, args.eval_seed
    )
    baseline_train_seq, baseline_forward_epsilon = build_training_xt_trajectory(
        base_exp, truth, fx_base, gx_base, args.eval_seed
    )
    mc_seq, mc_raw = run_mc(
        base_exp, batch, fx_base, gx_base, args.eval_seed,
        args.mc_strength, args.mc_norm,
    )
    if not torch.equal(baseline_seq[0], mc_seq[0]):
        raise RuntimeError("Baseline and MC do not share the exact initial X_T")

    pridge_exp = make_exp(args.device, args.seed, with_pridge=True)
    pridge_checkpoint_dir = Path(args.pridge_ckpt).resolve()
    load_checkpoint_into_experiment(
        pridge_exp,
        pridge_checkpoint_dir,
        locate_checkpoint_files(pridge_checkpoint_dir),
    )
    fx_pridge, gx_pridge = compute_prior(pridge_exp, batch)
    pridge_seq, pridge_raw = run_pridge(
        pridge_exp, batch, fx_pridge, gx_pridge, args.eval_seed
    )
    pridge_train_seq, pridge_forward_epsilon = build_training_xt_trajectory(
        pridge_exp, truth, fx_pridge, gx_pridge, args.eval_seed
    )

    all_artifacts = {}
    configurations = [
        ("baseline", base_exp, baseline_train_seq, baseline_seq, baseline_raw, fx_base, gx_base),
        ("mc", base_exp, baseline_train_seq, mc_seq, mc_raw, fx_base, gx_base),
        ("pridge", pridge_exp, pridge_train_seq, pridge_seq, pridge_raw, fx_pridge, gx_pridge),
    ]
    for name, exp, train_seq, seq, raw, fx, gx in configurations:
        rows, artifacts = summarize(exp, name, seq, raw, fx, gx, truth)
        write_csv(out_dir / f"{name}_xt_summary.csv", rows)
        state_rows = direct_state_rows(exp, name, train_seq, seq)
        write_csv(out_dir / f"{name}_train_vs_infer_xt_state.csv", state_rows)
        write_exact_state_table_gzip(
            out_dir / f"{name}_train_vs_infer_xt_exact.csv.gz",
            exp, train_seq, seq, truth, fx, gx,
        )
        artifacts["training_trajectory_normalized"] = train_seq.detach().cpu().numpy()
        artifacts["training_trajectory_real"] = inverse(exp, train_seq).numpy()
        for key, value in artifacts.items():
            all_artifacts[f"{name}_{key}"] = value

    all_artifacts["baseline_forward_epsilon"] = baseline_forward_epsilon.detach().cpu().numpy()
    all_artifacts["pridge_forward_epsilon"] = pridge_forward_epsilon.detach().cpu().numpy()

    all_artifacts["origin_x_real"] = batch["origin_x"].numpy()
    all_artifacts["origin_y_real"] = batch["origin_y"].numpy()
    np.savez_compressed(out_dir / "first_test_batch_full_xt_values.npz", **all_artifacts)

    metadata = {
        "dataset": "ETTh1",
        "split": "test",
        "batch": "first batch from the deterministic test loader",
        "batch_size": int(truth.shape[0]),
        "prediction_length": int(truth.shape[1]),
        "features": FEATURE_NAMES,
        "diffusion_steps": int(base_exp.model.num_timesteps),
        "schedule": "linear",
        "training_seed": args.seed,
        "inference_seed": args.eval_seed,
        "base_checkpoint": str(Path(args.base_ckpt).resolve()),
        "pridge_checkpoint": str(Path(args.pridge_ckpt).resolve()),
        "mc": {
            "strength": args.mc_strength,
            "norm": args.mc_norm,
            "start_ratio": 1.0,
        },
        "trajectory_shape": list(baseline_seq.shape),
        "state_order": [f"X_{i}" for i in range(20, -1, -1)],
        "same_data_hash": tensor_sha256(truth),
        "baseline_mc_same_initial_xt": bool(torch.equal(baseline_seq[0], mc_seq[0])),
        "training_xt_formula": (
            "X_t=sqrt(alpha_bar_t)*X_0+(1-sqrt(alpha_bar_t))*F_X"
            "+epsilon*sqrt(beta_bar_t*G_X)"
        ),
        "inference_xt_formula": "X_{t-1}=reverse_step(X_t, predicted_X_0)",
        "forward_epsilon_policy": (
            "one fixed epsilon tensor across all t; same epsilon as the inference F_X/G_X prior"
        ),
        "npz_keys": sorted(all_artifacts),
        "notes": [
            f"All tables use the same {int(truth.shape[0])} real ETTh1 test windows.",
            "Baseline and MC use the same checkpoint and exact random stream.",
            "PRIDGE is trainable and therefore uses its seed-matched trained checkpoint.",
            "PRIDGE raw_fx_gx_prior is saved separately; trajectory X_20 is the bridge output.",
            "G_X is stored as normalized-space variance, matching the implementation.",
            "The *_train_vs_infer_xt_exact.csv.gz files are the three primary exact state tables.",
            "The 21-row *_train_vs_infer_xt_state.csv files are readable direct-state views; no RMSE is used as a substitute for X_t.",
        ],
    }
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
