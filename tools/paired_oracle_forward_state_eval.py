import argparse
import json
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")

if sys.platform == "win32" and "resource" not in sys.modules:
    sys.modules["resource"] = types.ModuleType("resource")

import torch
from torch_timeseries.utils.reproduce import reproducible
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from src.experiments.prob_forecast import update_metrics  # noqa: E402
from src.layer.nsdiff_utils import (  # noqa: E402
    cal_forward_noise,
    p_sample_t_1to0,
    p_sample_t_1to0_pe,
    q_sample,
)
from diagnose_reverse_error import (  # noqa: E402
    build_experiment,
    load_args_dict,
    prepare_batch,
    resolve_checkpoint_dir,
)

EPS = 10e-8


def _disable_optional_samplers(exp):
    for name, value in {
        "use_temporal_eps_correction": 0,
        "use_lowfreq_corrector": 0,
        "use_patch_nsc": 0,
        "use_patch_stc": 0,
        "use_fcp_lf": 0,
        "use_ncc": 0,
        "use_eps_amp": 0,
        "use_marginal_consistency": 0,
        "use_trajectory_alignment": 0,
        "use_ns_correction": False,
    }.items():
        if hasattr(exp, name):
            setattr(exp, name, value)


def _tile(tensor, repeat_n, device):
    return (
        tensor.repeat(repeat_n, 1, 1, 1)
        .transpose(0, 1)
        .flatten(0, 1)
        .to(device)
    )


@torch.no_grad()
def oracle_forward_state_predictions(exp, loader, n_samples, minisample, eval_seed):
    """Oracle teacher-forced forecast samples.

    For each sample draw, build the final denoiser input from the training
    forward formula:

        X_1^q = q_sample(Y0, t=0; F(x), G(x), Sigma_Y0)

    Then run the project's normal final reverse map p_sample_t_1to0(_pe). This
    is not deployable because it uses true Y0; it isolates how much CRPS would
    improve if the inference state were exactly on the training noise manifold.
    """
    reproducible(eval_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(eval_seed)

    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()
    if getattr(exp, "mean_corrector", None) is not None:
        exp.mean_corrector.eval()

    exp.metrics.reset()
    device = exp.device
    n_samples = int(n_samples)
    minisample = max(int(minisample), 1)
    if n_samples % minisample != 0:
        raise ValueError("--n_samples must be divisible by --minisample")

    results = []
    with tqdm(total=len(loader.dataset)) as progress_bar:
        for batch_x, batch_y, _origin_x, origin_y, batch_x_mark, batch_y_mark in loader:
            batch_x = batch_x.to(device).float()
            batch_y = batch_y.to(device).float()
            batch_x_mark = batch_x_mark.to(device).float()
            batch_y_mark = batch_y_mark.to(device).float()
            origin_y = origin_y.to(device).float()

            prep = prepare_batch(exp, batch_x, batch_y, batch_x_mark, batch_y_mark)
            x = prep["batch_x"]
            x_mark = prep["batch_x_mark"]
            y0 = prep["Y0"]
            y_0_hat = prep["y_0_hat"]
            gx = prep["gx"].clamp_min(EPS)
            y_sigma = prep["y_sigma"].clamp_min(EPS)
            y_sigma_used = y_sigma if getattr(exp, "use_sigma_y0", True) else gx

            chunks = []
            for _ in range(n_samples // minisample):
                repeat_n = minisample
                x_tile = _tile(x, repeat_n, device)
                x_mark_tile = _tile(x_mark, repeat_n, device)
                y0_tile = _tile(y0, repeat_n, device)
                y_0_hat_tile = _tile(y_0_hat, repeat_n, device)
                gx_tile = _tile(gx, repeat_n, device)
                y_sigma_tile = _tile(y_sigma_used, repeat_n, device)

                t0 = torch.zeros(
                    (y0_tile.shape[0],), dtype=torch.long, device=device
                )
                eps = torch.randn_like(y0_tile)
                forward_noise = cal_forward_noise(
                    exp.model.betas_tilde,
                    exp.model.betas_bar,
                    gx_tile,
                    y_sigma_tile,
                    t0,
                )
                y_t0 = q_sample(
                    y0_tile,
                    y_0_hat_tile,
                    exp.model.alphas_bar_sqrt,
                    exp.model.one_minus_alphas_bar_sqrt,
                    t0,
                    noise=eps * torch.sqrt(forward_noise.clamp_min(EPS)),
                )

                final_step = (
                    p_sample_t_1to0
                    if getattr(exp, "use_sigma_y0", True)
                    else p_sample_t_1to0_pe
                )
                y0_sample = final_step(
                    exp.model,
                    x_tile,
                    x_mark_tile,
                    y_t0,
                    y_0_hat_tile,
                    gx_tile,
                    y_0_hat_tile,
                    exp.model.one_minus_alphas_bar_sqrt,
                    exp.model.alphas,
                    exp.model.alphas_cumprod,
                    exp.model.alphas_cumprod_sum,
                    exp.model.alphas_cumprod_prev,
                    exp.model.alphas_cumprod_sum_prev,
                    exp.model.betas_tilde,
                    exp.model.betas_bar,
                    exp.model.betas_tilde_m_1,
                    exp.model.betas_bar_m_1,
                )
                bsz = y0.shape[0]
                y0_sample = y0_sample.reshape(
                    bsz, repeat_n, exp.pred_len, exp.dataset.num_features
                )
                chunks.append(y0_sample.detach().cpu())

            preds = torch.cat(chunks, dim=1)
            f_dim = -1 if exp.args.features == "MS" else 0
            preds = preds[:, :, :, f_dim:]
            outs = preds.permute(0, 2, 3, 1)
            truths = y0[:, :, f_dim:]

            if exp.invtrans_loss:
                outs = exp.scaler.inverse_transform(outs.to(device)).detach().cpu()
                truths = origin_y[:, -exp.pred_len:, f_dim:].detach().cpu()
            else:
                outs = outs.detach().cpu()
                truths = truths.detach().cpu()

            if exp.task_pool is None:
                update_metrics(outs.contiguous(), truths.contiguous(), exp.metrics)
            else:
                results.append(
                    exp.task_pool.apply_async(
                        update_metrics,
                        (outs.contiguous(), truths.contiguous(), exp.metrics),
                    )
                )
            progress_bar.update(batch_x.shape[0])

    for result in results:
        result.get()
    return {name: float(metric.compute()) for name, metric in exp.metrics.items()}


def evaluate_baseline(exp, loader, eval_seed):
    reproducible(eval_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(eval_seed)
    return exp._evaluate(loader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--device", default="")
    parser.add_argument("--data_path", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260709)
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--disable_optional_samplers", action="store_true")
    parser.add_argument(
        "--out_dir",
        default="diagnostics/paired_oracle_forward_state_eval",
    )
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
    exp.metric_workers = 0
    exp._init_metrics()
    exp.diffusion_config.testing.n_z_samples = int(args.n_samples)
    exp.diffusion_config.testing.minisample = int(args.minisample)
    if args.disable_optional_samplers:
        _disable_optional_samplers(exp)

    loader = {"val": exp.val_loader, "test": exp.test_loader}[args.split]

    print("[oracle-state] baseline free-running")
    baseline = evaluate_baseline(exp, loader, args.eval_seed)

    print("[oracle-state] oracle forward-state final step")
    oracle = oracle_forward_state_predictions(
        exp, loader, args.n_samples, args.minisample, args.eval_seed
    )

    delta = {key: oracle[key] - baseline[key] for key in baseline if key in oracle}
    result = {
        "checkpoint": str(ckpt_dir),
        "split": args.split,
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "n_samples": int(args.n_samples),
        "minisample": int(args.minisample),
        "use_sigma_y0": bool(getattr(exp, "use_sigma_y0", True)),
        "baseline_free_running": baseline,
        "oracle_forward_state": oracle,
        "delta_oracle_minus_baseline": delta,
        "note": (
            "oracle_forward_state uses true Y0 to build q(Y0,t=0), so it is a "
            "diagnostic upper-bound for correct inference noise state, not a "
            "deployable forecasting method."
        ),
    }
    out_path = out_dir / f"oracle_forward_state_{args.split}_seed{args.seed}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"[oracle-state] wrote {out_path}")


if __name__ == "__main__":
    main()
