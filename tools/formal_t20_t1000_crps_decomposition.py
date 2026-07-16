"""Formal T=20/T=1000 training and paired 100-sample CRPS decomposition."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from torch_timeseries.utils.reproduce import reproducible
from src.experiments.NsDiff import NsDiffForecast
from src.layer.marginal_consistent_sampling import p_sample_loop_pe_marginal_consistent
from src.layer.nsdiff_utils import p_sample_loop_pe
from tools.record_xt_trajectories import compute_prior, first_test_batch, sampler_args, seed_all


def make_exp(device, seed, timesteps, pridge, model_type):
    exp = NsDiffForecast(
        model_type=model_type,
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
        beta_start=0.0001,
        beta_end=0.01,
        diffusion_steps=timesteps,
        use_sigma_y0=False,
        use_msm=False,
        msm_weight=0.0,
        use_ns_correction=False,
        use_terminal_adapter=0,
        terminal_start_scale=1.0,
        use_prior_bridge=pridge,
        prior_bridge_mode="distributional",
        prior_bridge_weight=0.1 if pridge else 0.0,
        prior_bridge_min_eta=0.2,
        prior_bridge_samples=4,
        use_marginal_consistency=0,
        fast_val=True,
        fast_test=False,
        metric_workers=0,
        epochs=50,
        patience=5,
    )
    exp._setup_run(seed)
    exp.diffusion_config.testing.n_z_samples = 100
    exp.diffusion_config.testing.minisample = 10
    return exp


def component_paths(folder, pridge):
    paths = {
        "model": folder / "model.pth",
        "f": folder / "cond_pred_model.pth",
        "g": folder / "cond_pred_model_g.pth",
    }
    if pridge:
        paths["bridge"] = folder / "prior_terminal_bridge.pth"
    return paths


def save_components(exp, folder, pridge):
    folder.mkdir(parents=True, exist_ok=True)
    paths = component_paths(folder, pridge)
    torch.save(exp.model.state_dict(), paths["model"])
    torch.save(exp.cond_pred_model.state_dict(), paths["f"])
    torch.save(exp.cond_pred_model_g.state_dict(), paths["g"])
    if pridge:
        torch.save(exp.prior_terminal_bridge.state_dict(), paths["bridge"])


def load_components(exp, folder, pridge):
    paths = component_paths(folder, pridge)
    exp.model.load_state_dict(torch.load(paths["model"], map_location=exp.device))
    exp.cond_pred_model.load_state_dict(torch.load(paths["f"], map_location=exp.device))
    exp.cond_pred_model_g.load_state_dict(torch.load(paths["g"], map_location=exp.device))
    if pridge:
        exp.prior_terminal_bridge.load_state_dict(
            torch.load(paths["bridge"], map_location=exp.device)
        )


def formal_train(exp, folder, pridge, seed, max_epochs, patience):
    paths = component_paths(folder, pridge)
    history_path = folder / "training_history.json"
    if all(path.exists() for path in paths.values()) and history_path.exists():
        load_components(exp, folder, pridge)
        return json.loads(history_path.read_text(encoding="utf-8"))
    best = float("inf")
    bad_epochs = 0
    history = []
    for epoch in range(max_epochs):
        reproducible(seed + epoch)
        exp.current_epoch = epoch
        train_loss = float(np.mean(exp._train()))
        reproducible(seed + 10000 + epoch)
        val = exp._evaluate(exp.val_loader)
        record = {"epoch": epoch + 1, "train_loss": train_loss, "val": val}
        history.append(record)
        print(json.dumps({"model": exp.model_type, **record}), flush=True)
        if val["crps"] < best - 1e-12:
            best = val["crps"]
            bad_epochs = 0
            save_components(exp, folder, pridge)
        else:
            bad_epochs += 1
        folder.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        if bad_epochs >= patience:
            break
    load_components(exp, folder, pridge)
    return history


@torch.no_grad()
def sample_ensemble(exp, batch, fx, gx, method, draws, group, seed):
    all_final = []
    all_start = []
    produced = 0
    group_index = 0
    while produced < draws:
        size = min(group, draws - produced)
        y0 = fx.repeat_interleave(size, dim=0)
        gx_rep = gx.repeat_interleave(size, dim=0)
        x = batch["batch_x"].repeat_interleave(size, dim=0)
        x_mark = batch["x_mark"].repeat_interleave(size, dim=0)
        local_batch = {"batch_x": x, "x_mark": x_mark}
        seed_all(seed + group_index)
        args = sampler_args(exp, local_batch, y0, gx_rep)
        if method == "mc":
            sequence = p_sample_loop_pe_marginal_consistent(
                *args,
                strength=0.5,
                norm_mode="channel",
                start_ratio=1.0,
                x0_smooth=0.0,
                time_power=0.0,
                final_x0_smooth=0.0,
                group_size=1,
            )
        else:
            sequence = p_sample_loop_pe(
                *args,
                prior_terminal_bridge=(exp.prior_terminal_bridge if method == "pridge" else None),
            )
        batch_size = fx.shape[0]
        start = sequence[0].reshape(batch_size, size, *fx.shape[1:]).cpu()
        final = sequence[-1].reshape(batch_size, size, *fx.shape[1:]).cpu()
        all_start.append(start)
        all_final.append(final)
        del sequence
        produced += size
        group_index += 1
        print(
            f"sample {exp.model.num_timesteps} {method}: {produced}/{draws}",
            flush=True,
        )
    return torch.cat(all_start, dim=1), torch.cat(all_final, dim=1)


def decomposition(samples, starts, truth):
    samples = samples.double()
    starts = starts.double()
    truth = truth.cpu().double().unsqueeze(1)
    draws = samples.shape[1]
    accuracy = (samples - truth).abs().mean()
    sorted_samples, _ = samples.sort(dim=1)
    coefficients = (
        2.0 * torch.arange(1, draws + 1, dtype=torch.double)
        - draws
        - 1.0
    ).view(1, draws, 1, 1)
    spread = 2.0 * (sorted_samples * coefficients).sum(dim=1).mean() / (draws * draws)
    crps = accuracy - 0.5 * spread
    ensemble_mean_mae = (samples.mean(dim=1) - truth[:, 0]).abs().mean()
    sample_std = samples.std(dim=1, unbiased=False).mean()
    lower = torch.quantile(samples, 0.05, dim=1)
    upper = torch.quantile(samples, 0.95, dim=1)
    coverage90 = ((truth[:, 0] >= lower) & (truth[:, 0] <= upper)).double().mean()
    required = (truth - starts).abs().mean()
    net = (samples - starts).abs().mean()
    direction = (((samples - starts) * (truth - starts)) > 0).double().mean()
    return {
        "A_accuracy": float(accuracy),
        "D_pairwise_spread": float(spread),
        "half_D": float(0.5 * spread),
        "CRPS_decomposed": float(crps),
        "ensemble_mean_MAE": float(ensemble_mean_mae),
        "mean_sample_std": float(sample_std),
        "coverage90": float(coverage90),
        "mean_required_from_start_to_truth": float(required),
        "mean_abs_net_start_to_final": float(net),
        "direction_correct_fraction": float(direction),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="diagnostics/formal_t20_t1000_crps")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--sample_group", type=int, default=4)
    parser.add_argument("--max_epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "dataset": "ETTh1",
        "test_scope": "same first batch of 32",
        "draws": args.draws,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "models": {},
    }
    for timesteps in (20, 1000):
        for pridge in (False, True):
            tag = f"t{timesteps}_{'pridge' if pridge else 'base'}"
            reproducible(args.seed)
            exp = make_exp(args.device, args.seed, timesteps, pridge, f"FORMAL_{tag}")
            history = formal_train(
                exp, out_dir / f"{tag}_ckpt", pridge, args.seed,
                args.max_epochs, args.patience,
            )
            batch = first_test_batch(exp)
            truth = batch["batch_y"][:, -exp.pred_len :, :]
            fx, gx = compute_prior(exp, batch)
            methods = ("pridge",) if pridge else ("baseline", "mc")
            model_result = {
                "epochs_run": len(history),
                "best_val_crps": min(item["val"]["crps"] for item in history),
                "methods": {},
            }
            for method in methods:
                starts, samples = sample_ensemble(
                    exp, batch, fx, gx, method, args.draws,
                    args.sample_group, 20260711,
                )
                model_result["methods"][method] = decomposition(
                    samples, starts, truth
                )
            result["models"][tag] = model_result
            (out_dir / "formal_crps_decomposition.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            del exp
            torch.cuda.empty_cache()
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
