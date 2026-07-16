"""Truth-free exposure diagnostic conditioned on each generated endpoint."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.layer.marginal_consistent_sampling import p_sample_loop_pe_marginal_consistent
from src.layer.nsdiff_utils import EPS, extract, p_sample_loop_pe, q_sample
from tools.diagnose_temporal_error_sources_gx import (
    band_energy,
    sampler_args,
    x0_estimate,
)
from tools.paired_rclr_eval import make_exp
from tools.train_rollout_crps_adapter import prepare_batch


def add(target, values):
    for key, value in values.items():
        target[key] += float(value)


def innovation_metrics(z):
    values = band_energy(z)
    values.update({
        "mean_abs": float(z.mean(dim=1).abs().mean()),
        "std_error": float((z.std(dim=1, unbiased=False) - 1.0).abs().mean()),
        "energy": float(z.square().mean()),
        "lag1": float(
            (z[:, 1:] * z[:, :-1]).mean()
            / z[:, :-1].square().mean().clamp_min(EPS)
        ),
    })
    return values


def forward_state(exp, endpoint, prior, gx, t, innovation):
    t_vec = torch.full(
        (endpoint.shape[0],), int(t), device=endpoint.device, dtype=torch.long
    )
    scale = torch.sqrt(
        (extract(exp.model.betas_bar, t_vec, endpoint) * gx).clamp_min(EPS)
    )
    return q_sample(
        endpoint, prior, exp.model.alphas_bar_sqrt,
        exp.model.one_minus_alphas_bar_sqrt, t_vec,
        noise=innovation * scale,
    )


@torch.no_grad()
def diagnose(exp, loader, num_batches, seed, mc_strength):
    T = exp.model.num_timesteps
    methods = ("baseline", "mc")
    steps = {
        method: [defaultdict(float) for _ in range(T)] for method in methods
    }
    endpoint_quality = {method: defaultdict(float) for method in methods}
    count = 0

    for batch_index, batch in enumerate(loader):
        if batch_index >= int(num_batches):
            break
        batch_x, batch_x_mark, truth, _history, prior, gx = prepare_batch(exp, batch)
        args = sampler_args(exp, batch_x, batch_x_mark, prior, gx)
        batch_seed = int(seed) + batch_index
        torch.manual_seed(batch_seed)
        torch.cuda.manual_seed_all(batch_seed)
        baseline_seq = p_sample_loop_pe(
            *args,
            terminal_adapter=exp.terminal_adapter,
            terminal_start_scale=exp._terminal_start_scale_value,
            prior_terminal_bridge=exp.prior_terminal_bridge,
        )
        torch.manual_seed(batch_seed)
        torch.cuda.manual_seed_all(batch_seed)
        mc_seq = p_sample_loop_pe_marginal_consistent(
            *args, strength=float(mc_strength), norm_mode="channel",
            start_ratio=1.0, group_size=1,
            terminal_adapter=exp.terminal_adapter,
            terminal_start_scale=exp._terminal_start_scale_value,
            prior_terminal_bridge=exp.prior_terminal_bridge,
        )
        method_seq = {"baseline": baseline_seq, "mc": mc_seq}
        teacher_innovation = torch.randn_like(truth)

        for method, sequence in method_seq.items():
            endpoint = sequence[-1]
            add(endpoint_quality[method], band_energy(endpoint - truth))
            for t in range(T):
                free_state = sequence[T - 1 - t]
                t_vec = torch.full(
                    (endpoint.shape[0],), t,
                    device=endpoint.device, dtype=torch.long,
                )
                sqrt_one_minus = extract(
                    exp.model.one_minus_alphas_bar_sqrt, t_vec, endpoint
                )
                sqrt_alpha = torch.sqrt(
                    (1.0 - sqrt_one_minus.square()).clamp_min(EPS)
                )
                scale = torch.sqrt(
                    (extract(exp.model.betas_bar, t_vec, endpoint) * gx).clamp_min(EPS)
                )
                effective_z = (
                    free_state
                    - sqrt_alpha * endpoint
                    - (1.0 - sqrt_alpha) * prior
                ) / scale
                for key, value in innovation_metrics(effective_z).items():
                    steps[method][t][f"free_z_{key}"] += value

                teacher_state = forward_state(
                    exp, endpoint, prior, gx, t, teacher_innovation
                )
                free_x0, _eps, _sigma = x0_estimate(
                    exp, batch_x, batch_x_mark, free_state, prior, gx, t
                )
                teacher_x0, _eps, _sigma = x0_estimate(
                    exp, batch_x, batch_x_mark, teacher_state, prior, gx, t
                )
                free_error = band_energy(free_x0 - endpoint)
                teacher_error = band_energy(teacher_x0 - endpoint)
                for key, value in free_error.items():
                    steps[method][t][f"free_x0_{key}"] += value
                for key, value in teacher_error.items():
                    steps[method][t][f"teacher_x0_{key}"] += value
                steps[method][t]["exposure_x0_excess"] += (
                    free_error["total"] - teacher_error["total"]
                )
        count += 1
        print(f"[self-exposure] batch {count}/{num_batches}", flush=True)

    result_steps = []
    for t in range(T):
        row = {"t": t}
        for method in methods:
            for key, value in steps[method][t].items():
                row[f"{method}_{key}"] = value / max(count, 1)
        result_steps.append(row)
    quality = {
        method: {
            key: value / max(count, 1)
            for key, value in metrics.items()
        }
        for method, metrics in endpoint_quality.items()
    }
    return {"batches": count, "endpoint_quality": quality, "steps": result_steps}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--out_dir", default="diagnostics/self_consistent_exposure_gx")
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260715)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_batches", type=int, default=10)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--mc_strength", type=float, default=0.5)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.minisample = 1
    args.fast_val = False
    args.fast_test = False
    exp = make_exp(args)
    loader = exp.val_loader if args.split == "val" else exp.test_loader
    result = diagnose(
        exp, loader, args.num_batches, args.eval_seed, args.mc_strength
    )
    result["protocol"] = {
        "checkpoint": args.ckpt_dir,
        "split": f"full_{args.split}",
        "generated_endpoint_conditioning": True,
        "truth_used_for_mismatch": False,
        "mc_strength": args.mc_strength,
    }
    json_path = out_dir / "self_consistent_exposure_gx.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    csv_path = out_dir / "self_consistent_exposure_by_t.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["steps"][0].keys()))
        writer.writeheader()
        writer.writerows(result["steps"])
    print(json.dumps(result["endpoint_quality"], indent=2), flush=True)
    print(f"[self-exposure] wrote {json_path} and {csv_path}", flush=True)


if __name__ == "__main__":
    main()
