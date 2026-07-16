import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torch_timeseries.utils.reproduce import reproducible

from src.experiments.NsDiff import NsDiffForecast
from tools.paired_sssc_eval import load_checkpoint


def set_sampler(exp, cfg=None):
    exp.use_patch_stc = 0
    exp.use_patch_nsc = 0
    exp.use_ns_correction = False
    exp.use_temporal_eps_correction = 0
    exp.use_trajectory_alignment = 0
    exp.use_marginal_consistency = 1 if cfg is not None else 0
    exp._marginal_error_basis = None
    if cfg is None:
        return
    exp.marginal_consistency_strength = float(cfg["strength"])
    exp.marginal_consistency_norm = str(cfg["norm"])
    exp.marginal_consistency_start_ratio = float(cfg["start_ratio"])
    exp.marginal_consistency_x0_smooth = float(cfg.get("x0_smooth", 0.0))
    exp.marginal_consistency_time_power = float(cfg.get("time_power", 0.0))
    exp.marginal_consistency_final_x0_smooth = float(cfg.get("final_x0_smooth", 0.0))
    exp.marginal_consistency_struct_lowpass_strength = float(cfg.get("struct_lowpass_strength", 0.0))
    exp.marginal_consistency_struct_lowpass_kernel = int(cfg.get("struct_lowpass_kernel", 25))
    exp.marginal_consistency_struct_acf_strength = float(cfg.get("struct_acf_strength", 0.0))
    exp.marginal_consistency_struct_acf_lag = int(cfg.get("struct_acf_lag", 1))
    exp.marginal_consistency_error_subspace_strength = float(cfg.get("error_subspace_strength", 0.0))
    exp.marginal_consistency_error_subspace_topk = int(cfg.get("error_subspace_topk", 0))
    exp.marginal_consistency_error_subspace_time_gate = int(cfg.get("error_subspace_time_gate", 1))
    path = str(cfg.get("error_subspace_path", "")).strip()
    if path:
        obj = torch.load(path, map_location="cpu")
        exp._marginal_error_basis = obj["basis"] if isinstance(obj, dict) else obj


def evaluate(exp, loader, seed):
    reproducible(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return exp._evaluate(loader)


def make_exp(args):
    exp = NsDiffForecast(
        model_type=args.model_type or f"NsDiff_{args.dataset_type}_MARGINAL_CONSISTENCY_EVAL",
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
        use_marginal_consistency=0,
        use_trajectory_alignment=0,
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
    parser.add_argument("--out_dir", default="diagnostics/paired_marginal_consistency_eval")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--force_name", default="")
    parser.add_argument("--test_names", default="")
    parser.add_argument("--candidate_names", default="")
    parser.add_argument("--error_subspace_path", default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = make_exp(args)

    candidates = []
    for norm in ["channel", "sample", "none"]:
        for start_ratio in [1.0, 0.75, 0.5, 0.35]:
            for strength in [0.10, 0.25, 0.50, 0.75, 1.00]:
                candidates.append({
                    "name": f"mc_{norm}_r{int(start_ratio * 100):03d}_s{int(strength * 100):03d}",
                    "norm": norm,
                    "start_ratio": start_ratio,
                    "strength": strength,
                })
    for x0_smooth in [0.25, 0.50, 0.75]:
        for strength in [0.0, 0.25, 0.50]:
            candidates.append({
                "name": (
                    f"mcc_channel_r100_s{int(strength * 100):03d}"
                    f"_x{int(x0_smooth * 100):03d}"
                ),
                "norm": "channel",
                "start_ratio": 1.0,
                "strength": strength,
                "x0_smooth": x0_smooth,
            })
    for final_x0_smooth in [0.10, 0.25]:
        for strength in [0.25, 0.50]:
            candidates.append({
                "name": (
                    f"mc_channel_r100_s{int(strength * 100):03d}"
                    f"_finalx{int(final_x0_smooth * 100):03d}"
                ),
                "norm": "channel",
                "start_ratio": 1.0,
                "strength": strength,
                "final_x0_smooth": final_x0_smooth,
            })
    for time_power in [1.0, 2.0]:
        candidates.append({
            "name": f"mc_channel_r100_s050_p{int(time_power)}",
            "norm": "channel",
            "start_ratio": 1.0,
            "strength": 0.5,
            "time_power": time_power,
        })
    for lowpass_strength in [0.05, 0.10, 0.20]:
        candidates.append({
            "name": f"tic_lf{int(lowpass_strength * 100):02d}_acf00_s050",
            "norm": "channel",
            "start_ratio": 1.0,
            "strength": 0.5,
            "struct_lowpass_strength": lowpass_strength,
            "struct_lowpass_kernel": 25,
        })
    for acf_strength in [0.05, 0.10, 0.20]:
        candidates.append({
            "name": f"tic_lf00_acf{int(acf_strength * 100):02d}_s050",
            "norm": "channel",
            "start_ratio": 1.0,
            "strength": 0.5,
            "struct_acf_strength": acf_strength,
            "struct_acf_lag": 1,
        })
    for lowpass_strength, acf_strength in [(0.05, 0.05), (0.10, 0.05), (0.10, 0.10), (0.20, 0.10)]:
        candidates.append({
            "name": (
                f"tic_lf{int(lowpass_strength * 100):02d}"
                f"_acf{int(acf_strength * 100):02d}_s050"
            ),
            "norm": "channel",
            "start_ratio": 1.0,
            "strength": 0.5,
            "struct_lowpass_strength": lowpass_strength,
            "struct_lowpass_kernel": 25,
            "struct_acf_strength": acf_strength,
            "struct_acf_lag": 1,
        })
    if args.error_subspace_path:
        for topk in [4, 8, 16]:
            for strength in [0.05, 0.10, 0.20]:
                candidates.append({
                    "name": f"esp_only_k{topk:02d}_e{int(strength * 100):02d}",
                    "norm": "none",
                    "start_ratio": 1.0,
                    "strength": 1.0,
                    "error_subspace_path": args.error_subspace_path,
                    "error_subspace_topk": topk,
                    "error_subspace_strength": strength,
                    "error_subspace_time_gate": 1,
                })
                candidates.append({
                    "name": f"esp_k{topk:02d}_e{int(strength * 100):02d}_s050",
                    "norm": "channel",
                    "start_ratio": 1.0,
                    "strength": 0.5,
                    "error_subspace_path": args.error_subspace_path,
                    "error_subspace_topk": topk,
                    "error_subspace_strength": strength,
                    "error_subspace_time_gate": 1,
                })
    if args.candidate_names:
        keep_names = {name.strip() for name in args.candidate_names.split(",") if name.strip()}
        missing = keep_names - {cfg["name"] for cfg in candidates}
        if missing:
            raise ValueError(f"--candidate_names did not match candidates: {sorted(missing)}")
        candidates = [cfg for cfg in candidates if cfg["name"] in keep_names]

    print("[paired-mc] evaluating baseline validation")
    set_sampler(exp, None)
    baseline_val = evaluate(exp, exp.val_loader, args.eval_seed)

    val_results = []
    for cfg in candidates:
        print(f"[paired-mc] validation {cfg['name']}")
        set_sampler(exp, cfg)
        metrics = evaluate(exp, exp.val_loader, args.eval_seed)
        val_results.append({"config": cfg, "metrics": metrics})

    if args.force_name:
        matches = [item for item in val_results if item["config"]["name"] == args.force_name]
        if not matches:
            raise ValueError(f"--force_name '{args.force_name}' did not match candidates")
        best = matches[0]
    else:
        best = min(val_results, key=lambda item: item["metrics"]["crps"])
    print(f"[paired-mc] best by val crps: {best['config']}")

    print("[paired-mc] paired test baseline")
    set_sampler(exp, None)
    baseline_test = evaluate(exp, exp.test_loader, args.eval_seed + 1)

    if args.test_names:
        names = [name.strip() for name in args.test_names.split(",") if name.strip()]
        selected = []
        for name in names:
            matches = [item for item in val_results if item["config"]["name"] == name]
            if not matches:
                raise ValueError(f"--test_names entry '{name}' did not match candidates")
            selected.append(matches[0])
    else:
        selected = [best]

    test_results = []
    for item in selected:
        print(f"[paired-mc] paired test {item['config']['name']}")
        set_sampler(exp, item["config"])
        metrics = evaluate(exp, exp.test_loader, args.eval_seed + 1)
        deltas = {
            key: metrics[key] - baseline_test[key]
            for key in baseline_test.keys()
            if key in metrics
        }
        test_results.append({
            "config": item["config"],
            "metrics": metrics,
            "delta_mc_minus_baseline": deltas,
        })

    result = {
        "checkpoint": str(args.ckpt_dir),
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "baseline_val": baseline_val,
        "val_results": val_results,
        "best_config": best["config"],
        "baseline_test": baseline_test,
        "mc_test": test_results[0]["metrics"],
        "delta_mc_minus_baseline": test_results[0]["delta_mc_minus_baseline"],
        "test_results": test_results,
    }
    out_path = out_dir / f"paired_mc_seed{args.seed}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"[paired-mc] wrote {out_path}")


if __name__ == "__main__":
    main()
