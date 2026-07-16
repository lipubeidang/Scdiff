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

from torch_timeseries.utils.reproduce import reproducible

from src.experiments.NsDiff import NsDiffForecast
from tools.paired_sssc_eval import load_checkpoint


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _ckpt_args(ckpt_dir):
    args_path = Path(ckpt_dir) / "args.json"
    if not args_path.exists():
        return {}
    with open(args_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _ckpt_get(ckpt_args, key, default):
    return ckpt_args[key] if key in ckpt_args and ckpt_args[key] is not None else default


def set_temporal(exp, cfg=None):
    exp.use_patch_stc = 0
    exp.use_patch_nsc = 0
    exp.use_fcp_lf = 0
    exp.use_ncc = 0
    exp.use_eps_amp = 0
    exp.use_marginal_consistency = 0
    exp.use_temporal_eps_correction = 1 if cfg is not None else 0
    if cfg is None:
        return
    exp.temporal_eps_strength = float(cfg["strength"])
    exp.temporal_eps_start_ratio = float(cfg.get("start_ratio", 1.0))
    exp.temporal_eps_lowpass_kernel = int(cfg.get("lowpass_kernel", 25))
    exp.temporal_eps_boundary_weight = float(cfg.get("boundary_weight", 0.5))
    exp.temporal_eps_prior_weight = float(cfg.get("prior_weight", 0.5))
    exp.temporal_eps_raw_weight = float(cfg.get("raw_weight", 1.0))
    exp.temporal_eps_highfreq_weight = float(cfg.get("highfreq_weight", 0.25))
    exp.temporal_eps_smooth_weight = float(cfg.get("smooth_weight", 0.0))
    exp.temporal_eps_hf_scale_min = float(cfg.get("hf_scale_min", 0.5))
    exp.temporal_eps_hf_scale_max = float(cfg.get("hf_scale_max", 1.5))
    exp.temporal_eps_time_power = float(cfg.get("time_power", 1.0))
    exp.temporal_eps_time_mode = str(cfg.get("time_mode", "late"))
    exp.temporal_eps_correction_mode = str(cfg.get("correction_mode", "late_delta"))
    exp.temporal_eps_clip_ratio = float(cfg.get("clip_ratio", 0.5))
    exp.temporal_eps_gate_tau = float(cfg.get("gate_tau", 0.1))
    exp.temporal_eps_gate_k = float(cfg.get("gate_k", 8.0))
    exp.temporal_eps_xt_gate_tau = float(cfg.get("xt_gate_tau", 1.0))
    exp.temporal_eps_xt_gate_k = float(cfg.get("xt_gate_k", 4.0))


def evaluate(exp, loader, seed):
    reproducible(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return exp._evaluate(loader)


def make_exp(args):
    ckpt_args = _ckpt_args(args.ckpt_dir)
    use_prior_bridge = _as_bool(_ckpt_get(ckpt_args, "use_prior_bridge", False), False)
    use_sigma_y0 = _as_bool(_ckpt_get(ckpt_args, "use_sigma_y0", True), True)
    prior_bridge_mode = str(_ckpt_get(ckpt_args, "prior_bridge_mode", "interp"))
    prior_bridge_weight = float(_ckpt_get(ckpt_args, "prior_bridge_weight", 0.0))
    prior_bridge_min_eta = float(_ckpt_get(ckpt_args, "prior_bridge_min_eta", 0.2))
    prior_bridge_samples = int(_ckpt_get(ckpt_args, "prior_bridge_samples", 4))
    terminal_start_scale = float(_ckpt_get(ckpt_args, "terminal_start_scale", 1.0))
    exp = NsDiffForecast(
        model_type=args.model_type or f"NsDiff_{args.dataset_type}_TEMPORAL_X0_EVAL",
        dataset_type=args.dataset_type,
        device=args.device,
        batch_size=int(_ckpt_get(ckpt_args, "batch_size", 32)),
        num_worker=0,
        horizon=int(_ckpt_get(ckpt_args, "horizon", 1)),
        pred_len=int(_ckpt_get(ckpt_args, "pred_len", 192)),
        windows=int(_ckpt_get(ckpt_args, "windows", 168)),
        rolling_length=int(_ckpt_get(ckpt_args, "rolling_length", 96)),
        diffusion_steps=int(_ckpt_get(ckpt_args, "diffusion_steps", 20)),
        load_pretrain=False,
        no_resume=True,
        use_sigma_y0=use_sigma_y0,
        use_terminal_adapter=0,
        terminal_start_scale=terminal_start_scale,
        use_prior_bridge=use_prior_bridge,
        prior_bridge_mode=prior_bridge_mode,
        prior_bridge_weight=prior_bridge_weight,
        prior_bridge_min_eta=prior_bridge_min_eta,
        prior_bridge_samples=prior_bridge_samples,
        fast_val=True,
        fast_test=True,
        epochs=10,
        patience=5,
        metric_workers=0,
        use_temporal_eps_correction=0,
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
    parser.add_argument("--eval_seed", type=int, default=20260709)
    parser.add_argument("--out_dir", default="diagnostics/paired_temporal_x0_eval")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--candidate_names", default="")
    parser.add_argument("--force_name", default="")
    parser.add_argument("--test_names", default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = make_exp(args)

    candidates = []
    for strength in [0.05, 0.10, 0.20, 0.30]:
        for highfreq_weight in [0.0, 0.25, 0.50]:
            candidates.append({
                "name": f"tx0_s{int(strength * 100):03d}_hf{int(highfreq_weight * 100):03d}",
                "strength": strength,
                "highfreq_weight": highfreq_weight,
                "raw_weight": 1.0,
                "boundary_weight": 0.5,
                "prior_weight": 0.5,
                "time_power": 1.0,
                "time_mode": "late",
                "correction_mode": "late_delta",
                "clip_ratio": 0.5,
                "gate_tau": 0.1,
                "xt_gate_tau": 1.0,
            })
    candidates += [
        {
            "name": "shrink_s002_p2",
            "strength": 0.02,
            "time_power": 2.0,
            "time_mode": "high",
            "correction_mode": "prior_shrinkage",
            "smooth_weight": 0.0,
            "clip_ratio": 0.0,
        },
        {
            "name": "shrink_s004_p2",
            "strength": 0.04,
            "time_power": 2.0,
            "time_mode": "high",
            "correction_mode": "prior_shrinkage",
            "smooth_weight": 0.0,
            "clip_ratio": 0.0,
        },
        {
            "name": "shrink_s006_p2",
            "strength": 0.06,
            "time_power": 2.0,
            "time_mode": "high",
            "correction_mode": "prior_shrinkage",
            "smooth_weight": 0.0,
            "clip_ratio": 0.0,
        },
        {
            "name": "shrink_s008_p2",
            "strength": 0.08,
            "time_power": 2.0,
            "time_mode": "high",
            "correction_mode": "prior_shrinkage",
            "smooth_weight": 0.0,
            "clip_ratio": 0.0,
        },
        {
            "name": "shrink_s010_p2",
            "strength": 0.10,
            "time_power": 2.0,
            "time_mode": "high",
            "correction_mode": "prior_shrinkage",
            "smooth_weight": 0.0,
            "clip_ratio": 0.0,
        },
        {
            "name": "shrink_s008_p2_sm025",
            "strength": 0.08,
            "time_power": 2.0,
            "time_mode": "high",
            "correction_mode": "prior_shrinkage",
            "smooth_weight": 0.25,
            "clip_ratio": 0.0,
        },
        {
            "name": "shrink_s008_p2_sm050",
            "strength": 0.08,
            "time_power": 2.0,
            "time_mode": "high",
            "correction_mode": "prior_shrinkage",
            "smooth_weight": 0.50,
            "clip_ratio": 0.0,
        },
        {
            "name": "legacy_s020",
            "strength": 0.20,
            "highfreq_weight": 0.0,
            "time_mode": "late",
            "correction_mode": "legacy",
        },
        {
            "name": "legacy_s030",
            "strength": 0.30,
            "highfreq_weight": 0.0,
            "time_mode": "late",
            "correction_mode": "legacy",
        },
        {
            "name": "tx0_s020_hf000_xtoff",
            "strength": 0.20,
            "highfreq_weight": 0.0,
            "xt_gate_tau": -1.0,
            "time_mode": "late",
            "correction_mode": "late_delta",
        },
        {
            "name": "tx0_s020_hf025_xtoff",
            "strength": 0.20,
            "highfreq_weight": 0.25,
            "xt_gate_tau": -1.0,
            "time_mode": "late",
            "correction_mode": "late_delta",
        },
        {
            "name": "tx0_s030_hf025_xtoff",
            "strength": 0.30,
            "highfreq_weight": 0.25,
            "xt_gate_tau": -1.0,
            "time_mode": "late",
            "correction_mode": "late_delta",
        },
        {
            "name": "tx0_s020_prior075",
            "strength": 0.20,
            "highfreq_weight": 0.25,
            "raw_weight": 1.0,
            "boundary_weight": 0.25,
            "prior_weight": 0.75,
        },
        {
            "name": "tx0_s020_hist075",
            "strength": 0.20,
            "highfreq_weight": 0.25,
            "raw_weight": 1.0,
            "boundary_weight": 0.75,
            "prior_weight": 0.25,
        },
        {
            "name": "tx0_s020_clip025",
            "strength": 0.20,
            "highfreq_weight": 0.25,
            "clip_ratio": 0.25,
        },
        {
            "name": "tx0_s020_p2",
            "strength": 0.20,
            "highfreq_weight": 0.25,
            "time_power": 2.0,
        },
    ]
    if args.candidate_names:
        keep = {x.strip() for x in args.candidate_names.split(",") if x.strip()}
        missing = keep - {cfg["name"] for cfg in candidates}
        if missing:
            raise ValueError(f"--candidate_names did not match candidates: {sorted(missing)}")
        candidates = [cfg for cfg in candidates if cfg["name"] in keep]

    print("[paired-tx0] validation baseline")
    set_temporal(exp, None)
    baseline_val = evaluate(exp, exp.val_loader, args.eval_seed)

    val_results = []
    for cfg in candidates:
        print(f"[paired-tx0] validation {cfg['name']}")
        set_temporal(exp, cfg)
        metrics = evaluate(exp, exp.val_loader, args.eval_seed)
        val_results.append({"config": cfg, "metrics": metrics})

    if args.force_name:
        matches = [x for x in val_results if x["config"]["name"] == args.force_name]
        if not matches:
            raise ValueError(f"--force_name '{args.force_name}' did not match candidates")
        best = matches[0]
    else:
        best = min(val_results, key=lambda x: x["metrics"]["crps"])
    print(f"[paired-tx0] best by val crps: {best['config']}")

    print("[paired-tx0] test baseline")
    set_temporal(exp, None)
    baseline_test = evaluate(exp, exp.test_loader, args.eval_seed + 1)

    if args.test_names:
        selected = []
        for name in [x.strip() for x in args.test_names.split(",") if x.strip()]:
            matches = [x for x in val_results if x["config"]["name"] == name]
            if not matches:
                raise ValueError(f"--test_names entry '{name}' did not match candidates")
            selected.append(matches[0])
    else:
        selected = [best]

    test_results = []
    for item in selected:
        print(f"[paired-tx0] test {item['config']['name']}")
        set_temporal(exp, item["config"])
        metrics = evaluate(exp, exp.test_loader, args.eval_seed + 1)
        deltas = {
            key: metrics[key] - baseline_test[key]
            for key in baseline_test.keys()
            if key in metrics
        }
        test_results.append({
            "config": item["config"],
            "metrics": metrics,
            "delta_temporal_x0_minus_baseline": deltas,
        })

    result = {
        "checkpoint": str(args.ckpt_dir),
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "baseline_val": baseline_val,
        "val_results": val_results,
        "best_config": best["config"],
        "baseline_test": baseline_test,
        "temporal_x0_test": test_results[0]["metrics"],
        "delta_temporal_x0_minus_baseline": test_results[0]["delta_temporal_x0_minus_baseline"],
        "test_results": test_results,
    }
    out_path = out_dir / f"paired_temporal_x0_seed{args.seed}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"[paired-tx0] wrote {out_path}")


if __name__ == "__main__":
    main()
