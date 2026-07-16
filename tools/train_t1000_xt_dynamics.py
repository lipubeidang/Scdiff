"""Train diagnostic ETTh1 T=1000 models and summarize first-batch dynamics."""

import argparse
import csv
import json
from pathlib import Path

import torch

from torch_timeseries.utils.reproduce import reproducible
from tools.record_xt_trajectories import (
    build_training_xt_trajectory,
    compute_prior,
    first_test_batch,
    make_exp,
    run_baseline,
    run_mc,
    run_pridge,
)
from tools.summarize_full_test_xt_dynamics import Accumulator


def make_t1000_exp(device, seed, with_pridge):
    exp = make_exp(device, seed, with_pridge)
    # Recreate with T=1000; make_exp is intentionally fixed to the T=20 formal
    # experiment, so overwrite by constructing the same dataclass type.
    cls = type(exp)
    del exp
    exp = cls(
        model_type="NsDiff_ETTh1_T1000_PRIDGE_DIAG" if with_pridge else "NsDiff_ETTh1_T1000_BASE_DIAG",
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
        diffusion_steps=1000,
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
        fast_test=False,
        metric_workers=0,
        epochs=10,
    )
    exp._setup_run(seed)
    return exp


def save_components(exp, folder):
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(exp.model.state_dict(), folder / "model.pth")
    torch.save(exp.cond_pred_model.state_dict(), folder / "cond_pred_model.pth")
    torch.save(exp.cond_pred_model_g.state_dict(), folder / "cond_pred_model_g.pth")
    if exp.prior_terminal_bridge is not None:
        torch.save(exp.prior_terminal_bridge.state_dict(), folder / "prior_terminal_bridge.pth")


def load_components(exp, folder):
    exp.model.load_state_dict(torch.load(folder / "model.pth", map_location=exp.device))
    exp.cond_pred_model.load_state_dict(torch.load(folder / "cond_pred_model.pth", map_location=exp.device))
    exp.cond_pred_model_g.load_state_dict(torch.load(folder / "cond_pred_model_g.pth", map_location=exp.device))
    if exp.prior_terminal_bridge is not None:
        exp.prior_terminal_bridge.load_state_dict(
            torch.load(folder / "prior_terminal_bridge.pth", map_location=exp.device)
        )


def train_or_load(exp, folder, epochs):
    required = [folder / "model.pth", folder / "cond_pred_model.pth", folder / "cond_pred_model_g.pth"]
    if exp.prior_terminal_bridge is not None:
        required.append(folder / "prior_terminal_bridge.pth")
    if all(path.exists() for path in required):
        load_components(exp, folder)
        print(f"loaded {folder}", flush=True)
        return
    for epoch in range(1, epochs + 1):
        exp.current_epoch = epoch
        losses = exp._train()
        print(
            f"{exp.model_type} epoch {epoch}/{epochs} mean_loss={sum(losses)/max(len(losses), 1):.6f}",
            flush=True,
        )
    save_components(exp, folder)


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="diagnostics/t1000_etth1_xt_dynamics")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260711)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reproducible(args.seed)
    base_exp = make_t1000_exp(args.device, args.seed, False)
    train_or_load(base_exp, out_dir / "baseline_ckpt", args.epochs)
    reproducible(args.seed)
    pridge_exp = make_t1000_exp(args.device, args.seed, True)
    train_or_load(pridge_exp, out_dir / "pridge_ckpt", args.epochs)

    batch = first_test_batch(base_exp)
    truth = batch["batch_y"][:, -base_exp.pred_len :, :]
    fx_base, gx_base = compute_prior(base_exp, batch)
    fx_pridge, gx_pridge = compute_prior(pridge_exp, batch)
    baseline_seq, _ = run_baseline(base_exp, batch, fx_base, gx_base, args.eval_seed)
    mc_seq, _ = run_mc(base_exp, batch, fx_base, gx_base, args.eval_seed, 0.5, "channel")
    pridge_seq, _ = run_pridge(pridge_exp, batch, fx_pridge, gx_pridge, args.eval_seed)
    baseline_train, _ = build_training_xt_trajectory(
        base_exp, truth, fx_base, gx_base, args.eval_seed
    )
    pridge_train, _ = build_training_xt_trajectory(
        pridge_exp, truth, fx_pridge, gx_pridge, args.eval_seed
    )

    accumulators = {
        "baseline": Accumulator(n_states=1001),
        "mc": Accumulator(n_states=1001),
        "pridge": Accumulator(n_states=1001),
    }
    accumulators["baseline"].update(baseline_train, baseline_seq, truth)
    accumulators["mc"].update(baseline_train, mc_seq, truth)
    accumulators["pridge"].update(pridge_train, pridge_seq, truth)

    result = {
        "dataset": "ETTh1",
        "split": "first complete-test-loader batch",
        "batch_size": int(truth.shape[0]),
        "timesteps": 1000,
        "epochs": args.epochs,
        "schedule": "linear",
        "alpha_bar_terminal": float(base_exp.model.alphas_cumprod[-1].detach().cpu()),
        "sqrt_alpha_bar_terminal": float(base_exp.model.alphas_bar_sqrt[-1].detach().cpu()),
        "beta_bar_terminal": float(base_exp.model.betas_bar[-1].detach().cpu()),
        "methods": {},
    }
    for name, accumulator in accumulators.items():
        rows, totals = accumulator.summary()
        write_rows(out_dir / f"{name}_t1000_xt_states.csv", rows)
        result["methods"][name] = {"totals": totals, "states": rows}
    with (out_dir / "t1000_xt_dynamics.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
