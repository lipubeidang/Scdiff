import argparse
import json
import os
import sys
import types
from pathlib import Path

import torch

os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")
if sys.platform == "win32" and "resource" not in sys.modules:
    sys.modules["resource"] = types.ModuleType("resource")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torch_timeseries.utils.reproduce import reproducible  # noqa: E402

from src.experiments.NsDiff import EPS, NsDiffForecast  # noqa: E402
from src.experiments.prob_forecast import update_metrics  # noqa: E402
from tools.paired_sssc_eval import load_checkpoint  # noqa: E402


def evaluate_tensor_metrics(exp, preds, truths):
    exp.metrics.reset()
    update_metrics(preds.contiguous().cpu(), truths.contiguous().cpu(), exp.metrics)
    return {name: float(metric.compute()) for name, metric in exp.metrics.items()}


def _batch_prior_anchor(exp, batch_x, batch_y, batch_x_mark, batch_y_mark):
    batch_y_mark_input = torch.concat(
        [batch_x_mark[:, -exp.label_len:, :], batch_y_mark], dim=1
    )
    dec_inp_pred = torch.zeros(
        [batch_x.size(0), exp.pred_len, exp.dataset.num_features],
        device=exp.device,
        dtype=batch_x.dtype,
    )
    dec_inp_label = batch_x[:, -exp.label_len:, :].to(exp.device)
    dec_inp = torch.cat([dec_inp_label, dec_inp_pred], dim=1)

    y_0_hat, _ = exp.cond_pred_model(batch_x, batch_x_mark, dec_inp, batch_y_mark_input)
    gx = exp.cond_pred_model_g(batch_x)
    y_0_hat, _mean_delta = exp._apply_mean_correction(y_0_hat, gx + EPS, batch_x)
    f_dim = -1 if exp.args.features == "MS" else 0
    return y_0_hat[:, -exp.pred_len:, f_dim:].detach()


def collect_predictions_and_anchor(exp, loader, seed):
    reproducible(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()

    preds_all = []
    truths_all = []
    anchors_all = []
    with torch.no_grad():
        for batch_x, batch_y, origin_x, origin_y, batch_x_date_enc, batch_y_date_enc in loader:
            batch_x = batch_x.to(exp.device).float()
            batch_y = batch_y.to(exp.device).float()
            batch_x_date_enc = batch_x_date_enc.to(exp.device).float()
            batch_y_date_enc = batch_y_date_enc.to(exp.device).float()

            anchor = _batch_prior_anchor(exp, batch_x, batch_y, batch_x_date_enc, batch_y_date_enc)
            preds, truths = exp._process_val_batch(
                batch_x, batch_y, batch_x_date_enc, batch_y_date_enc
            )
            if exp.invtrans_loss:
                preds = exp.scaler.inverse_transform(preds)
                truths = origin_y.to(exp.device)
                anchor = exp.scaler.inverse_transform(anchor)

            preds_all.append(preds.detach().cpu())
            truths_all.append(truths.detach().cpu())
            anchors_all.append(anchor.detach().cpu())

    return (
        torch.cat(preds_all, dim=0),
        torch.cat(truths_all, dim=0),
        torch.cat(anchors_all, dim=0),
    )


def apply_anchor_mean_spread(preds, anchors, lam, rho):
    sample_mean = preds.mean(dim=-1)
    residual = preds - sample_mean.unsqueeze(-1)
    corrected_mean = sample_mean + float(lam) * (anchors - sample_mean)
    return corrected_mean.unsqueeze(-1) + float(rho) * residual


def make_exp(args):
    exp = NsDiffForecast(
        model_type=args.model_type or f"NsDiff_{args.dataset_type}_ENSEMBLE_SPREAD_CAL",
        dataset_type=args.dataset_type,
        device=args.device,
        batch_size=32,
        num_worker=0,
        horizon=1,
        pred_len=192,
        windows=168,
        load_pretrain=False,
        no_resume=True,
        use_sigma_y0=False,
        use_terminal_adapter=0,
        terminal_start_scale=1.0,
        use_prior_bridge=True,
        prior_bridge_mode="distributional",
        prior_bridge_weight=0.1,
        prior_bridge_min_eta=0.2,
        prior_bridge_samples=4,
        fast_val=True,
        fast_test=True,
        epochs=10,
        patience=5,
        metric_workers=0,
        use_temporal_eps_correction=0,
        use_patch_stc=0,
        use_patch_nsc=0,
        use_fcp_lf=0,
        use_ncc=0,
        use_eps_amp=0,
        use_marginal_consistency=0,
        use_trajectory_alignment=0,
    )
    exp._setup_run(args.seed)
    exp.diffusion_config.testing.minisample = int(args.minisample)
    exp.run_save_dir = str(Path(args.out_dir))
    load_checkpoint(exp, args.ckpt_dir)
    return exp


def _parse_grid(text, cast=float):
    return [cast(x.strip()) for x in str(text).split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260709)
    parser.add_argument("--out_dir", default="diagnostics/paired_ensemble_spread_calibration")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument(
        "--lambda_grid",
        default="0.0,0.01,0.02,0.04,0.06,0.08,0.10,0.15,0.20",
    )
    parser.add_argument(
        "--rho_grid",
        default="0.75,0.85,0.90,0.95,1.0,1.05,1.10,1.20,1.30,1.50",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = make_exp(args)

    print("[ensemble-cal] collecting validation ensemble")
    val_preds, val_truths, val_anchor = collect_predictions_and_anchor(
        exp, exp.val_loader, args.eval_seed
    )
    print("[ensemble-cal] collecting test ensemble")
    test_preds, test_truths, test_anchor = collect_predictions_and_anchor(
        exp, exp.test_loader, args.eval_seed + 1
    )

    baseline_val = evaluate_tensor_metrics(exp, val_preds, val_truths)
    baseline_test = evaluate_tensor_metrics(exp, test_preds, test_truths)

    val_results = []
    for lam in _parse_grid(args.lambda_grid):
        for rho in _parse_grid(args.rho_grid):
            name = f"lam{int(round(lam * 1000)):03d}_rho{int(round(rho * 100)):03d}"
            val_corr = apply_anchor_mean_spread(val_preds, val_anchor, lam, rho)
            metrics = evaluate_tensor_metrics(exp, val_corr, val_truths)
            val_results.append({
                "name": name,
                "lambda": lam,
                "rho": rho,
                "metrics": metrics,
                "delta_vs_baseline_val": {
                    key: metrics[key] - baseline_val[key]
                    for key in baseline_val.keys()
                    if key in metrics
                },
            })

    best = min(val_results, key=lambda item: item["metrics"]["crps"])
    test_results = []
    for item in val_results:
        test_corr = apply_anchor_mean_spread(
            test_preds, test_anchor, item["lambda"], item["rho"]
        )
        metrics = evaluate_tensor_metrics(exp, test_corr, test_truths)
        test_results.append({
            "name": item["name"],
            "lambda": item["lambda"],
            "rho": item["rho"],
            "val_metrics": item["metrics"],
            "test_metrics": metrics,
            "delta_vs_baseline_test": {
                key: metrics[key] - baseline_test[key]
                for key in baseline_test.keys()
                if key in metrics
            },
        })

    best_test = next(x for x in test_results if x["name"] == best["name"])
    result = {
        "checkpoint": str(args.ckpt_dir),
        "dataset_type": args.dataset_type,
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "baseline_val": baseline_val,
        "baseline_test": baseline_test,
        "best_by_val_crps": {
            "name": best["name"],
            "lambda": best["lambda"],
            "rho": best["rho"],
            "val_metrics": best["metrics"],
            "test_metrics": best_test["test_metrics"],
            "delta_vs_baseline_test": best_test["delta_vs_baseline_test"],
        },
        "val_results": val_results,
        "test_results": test_results,
    }
    out_path = out_dir / f"ensemble_spread_{args.dataset_type}_seed{args.seed}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["best_by_val_crps"], indent=2))
    print(f"[ensemble-cal] wrote {out_path}")


if __name__ == "__main__":
    main()
