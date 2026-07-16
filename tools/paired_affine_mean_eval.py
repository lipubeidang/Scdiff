import argparse
import json
from pathlib import Path

import torch

from torch_timeseries.utils.reproduce import reproducible

from src.experiments.NsDiff import NsDiffForecast
from src.experiments.prob_forecast import update_metrics
from tools.paired_sssc_eval import load_checkpoint, set_sampler


def evaluate_tensor_metrics(exp, preds, truths):
    exp.metrics.reset()
    update_metrics(preds.contiguous().cpu(), truths.contiguous().cpu(), exp.metrics)
    return {name: float(metric.compute()) for name, metric in exp.metrics.items()}


def collect_predictions(exp, loader, seed):
    reproducible(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    exp.model.eval()
    preds_all = []
    truths_all = []
    with torch.no_grad():
        for batch_x, batch_y, origin_x, origin_y, batch_x_date_enc, batch_y_date_enc in loader:
            batch_x = batch_x.to(exp.device).float()
            batch_y = batch_y.to(exp.device).float()
            batch_x_date_enc = batch_x_date_enc.to(exp.device).float()
            batch_y_date_enc = batch_y_date_enc.to(exp.device).float()
            preds, truths = exp._process_val_batch(
                batch_x, batch_y, batch_x_date_enc, batch_y_date_enc
            )
            if exp.invtrans_loss:
                preds = exp.scaler.inverse_transform(preds)
                truths = origin_y.to(exp.device)
            preds_all.append(preds.detach().cpu())
            truths_all.append(truths.detach().cpu())
    return torch.cat(preds_all, dim=0), torch.cat(truths_all, dim=0)


def fit_patch_affine(preds, truths, patch_len=24, ridge=1e-3, a_min=0.5, a_max=1.5):
    mean = preds.mean(dim=-1)
    bsz, horizon, channels = mean.shape
    patch_len = max(1, int(patch_len))
    n_patches = (horizon + patch_len - 1) // patch_len
    a = torch.ones(n_patches, channels)
    b = torch.zeros(n_patches, channels)
    ridge = float(ridge)
    eye = torch.eye(2)
    eye[1, 1] = 0.0

    for p in range(n_patches):
        start = p * patch_len
        end = min(horizon, start + patch_len)
        x = mean[:, start:end, :].reshape(-1, channels)
        y = truths[:, start:end, :].reshape(-1, channels)
        for c in range(channels):
            xc = x[:, c]
            yc = y[:, c]
            design = torch.stack([xc, torch.ones_like(xc)], dim=1)
            lhs = design.T @ design + ridge * eye
            rhs = design.T @ yc
            sol = torch.linalg.solve(lhs, rhs)
            a[p, c] = sol[0].clamp(float(a_min), float(a_max))
            b[p, c] = sol[1]
    return {"a": a, "b": b, "patch_len": patch_len}


def apply_patch_affine(preds, calibrator, strength=1.0):
    mean = preds.mean(dim=-1)
    centered = preds - mean.unsqueeze(-1)
    bsz, horizon, channels = mean.shape
    patch_len = int(calibrator["patch_len"])
    a = calibrator["a"]
    b = calibrator["b"]
    corrected = mean.clone()
    for p in range(a.shape[0]):
        start = p * patch_len
        end = min(horizon, start + patch_len)
        corr_patch = mean[:, start:end, :] * a[p].view(1, 1, channels) + b[p].view(1, 1, channels)
        corrected[:, start:end, :] = (1.0 - float(strength)) * mean[:, start:end, :] + float(strength) * corr_patch
    return centered + corrected.unsqueeze(-1)


def make_exp(args):
    exp = NsDiffForecast(
        model_type=args.model_type or f"NsDiff_{args.dataset_type}_AFFINE_MEAN_EVAL",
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
        use_patch_stc=0,
    )
    exp._setup_run(args.seed)
    exp.diffusion_config.testing.minisample = int(args.minisample)
    exp.run_save_dir = str(Path(args.out_dir))
    load_checkpoint(exp, args.ckpt_dir)
    return exp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260707)
    parser.add_argument("--out_dir", default="diagnostics/paired_affine_mean_eval")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--minisample", type=int, default=10)
    parser.add_argument("--sampler_name", default="center_s150")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = make_exp(args)

    sampler_cfgs = {
        "baseline": None,
        "center_s100": {"patch_len": 192, "n_bands": 3, "strength": 1.0, "center_mode": "ensemble"},
        "center_s150": {"patch_len": 192, "n_bands": 3, "strength": 1.5, "center_mode": "ensemble"},
        "center_s200": {"patch_len": 192, "n_bands": 3, "strength": 2.0, "center_mode": "ensemble"},
    }
    if args.sampler_name not in sampler_cfgs:
        raise ValueError(f"unknown --sampler_name {args.sampler_name!r}")

    set_sampler(exp, args.sampler_name != "baseline", sampler_cfgs[args.sampler_name])
    val_preds, val_truths = collect_predictions(exp, exp.val_loader, args.eval_seed)
    test_preds, test_truths = collect_predictions(exp, exp.test_loader, args.eval_seed + 1)
    baseline_val = evaluate_tensor_metrics(exp, val_preds, val_truths)
    baseline_test = evaluate_tensor_metrics(exp, test_preds, test_truths)

    candidates = []
    for patch_len in [24, 48, 96, 192]:
        calibrator = fit_patch_affine(val_preds, val_truths, patch_len=patch_len)
        for strength in [0.25, 0.5, 0.75, 1.0]:
            name = f"aff_p{patch_len}_s{int(strength * 100):03d}"
            val_corr = apply_patch_affine(val_preds, calibrator, strength=strength)
            val_metrics = evaluate_tensor_metrics(exp, val_corr, val_truths)
            candidates.append({
                "name": name,
                "patch_len": patch_len,
                "strength": strength,
                "calibrator": calibrator,
                "val_metrics": val_metrics,
            })

    best = min(candidates, key=lambda item: item["val_metrics"]["crps"])
    test_results = []
    for item in candidates:
        test_corr = apply_patch_affine(test_preds, item["calibrator"], strength=item["strength"])
        metrics = evaluate_tensor_metrics(exp, test_corr, test_truths)
        deltas = {k: metrics[k] - baseline_test[k] for k in baseline_test if k in metrics}
        test_results.append({
            "name": item["name"],
            "patch_len": item["patch_len"],
            "strength": item["strength"],
            "val_metrics": item["val_metrics"],
            "test_metrics": metrics,
            "delta_calibrated_minus_base_sampler": deltas,
        })

    best_test = next(item for item in test_results if item["name"] == best["name"])
    result = {
        "checkpoint": str(args.ckpt_dir),
        "dataset_type": args.dataset_type,
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "sampler_name": args.sampler_name,
        "baseline_val": baseline_val,
        "baseline_test": baseline_test,
        "best_by_val_crps": {
            "name": best["name"],
            "patch_len": best["patch_len"],
            "strength": best["strength"],
            "val_metrics": best["val_metrics"],
            "test_metrics": best_test["test_metrics"],
            "delta_calibrated_minus_base_sampler": best_test["delta_calibrated_minus_base_sampler"],
        },
        "test_results": test_results,
    }
    out_path = out_dir / f"affine_mean_{args.dataset_type}_seed{args.seed}_{args.sampler_name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["best_by_val_crps"], indent=2))
    print(f"[affine] wrote {out_path}")


if __name__ == "__main__":
    main()
