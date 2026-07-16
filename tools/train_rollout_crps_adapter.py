"""Train a last-three-step epsilon adapter with ensemble CRPS + DSM."""

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torch_timeseries.utils.reproduce import reproducible

from src.layer.marginal_consistent_sampling import p_sample_pe_marginal_consistent
from src.layer.nsdiff_utils import EPS, adapt_terminal_start, extract, q_sample
from src.layer.rollout_crps_adapter import (
    EpsResidualAdapter,
    empirical_ensemble_crps,
    final_step_pe,
    reverse_step_pe,
)
from tools.paired_rclr_eval import _conditional_anchor, make_exp


def repeat_samples(tensor, n_samples):
    return tensor.repeat_interleave(int(n_samples), dim=0)


def prepare_batch(exp, batch):
    batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
    batch_x = batch_x.to(exp.device).float()
    batch_y = batch_y.to(exp.device).float()
    batch_x_mark = batch_x_mark.to(exp.device).float()
    batch_y_mark = batch_y_mark.to(exp.device).float()
    prior, gx = _conditional_anchor(exp, batch_x, batch_x_mark, batch_y_mark)
    f_dim = -1 if exp.args.features == "MS" else 0
    truth = batch_y[:, -exp.pred_len:, f_dim:]
    history = batch_x[:, :, f_dim:]
    return batch_x, batch_x_mark, truth, history, prior, gx


@torch.no_grad()
def rollout_to_x2(exp, batch_x, batch_x_mark, history, prior, gx, n_samples, mc_strength):
    x = repeat_samples(batch_x, n_samples)
    x_mark = repeat_samples(batch_x_mark, n_samples)
    history_rep = repeat_samples(history, n_samples)
    prior_rep = repeat_samples(prior, n_samples)
    gx_rep = repeat_samples(gx, n_samples)
    cur_y = adapt_terminal_start(
        prior_rep, gx_rep, exp.terminal_adapter,
        exp._terminal_start_scale_value, exp.prior_terminal_bridge,
    ).detach()
    # Produce the actual free-running x2. The differentiable segment starts at t=2.
    for t in reversed(range(3, exp.model.num_timesteps)):
        cur_y = p_sample_pe_marginal_consistent(
            exp.model, x, x_mark, cur_y, prior_rep, gx_rep, prior_rep, t,
            exp.model.alphas, exp.model.one_minus_alphas_bar_sqrt,
            exp.model.alphas_cumprod, exp.model.alphas_cumprod_sum,
            exp.model.alphas_cumprod_prev, exp.model.alphas_cumprod_sum_prev,
            exp.model.betas_tilde, exp.model.betas_bar,
            exp.model.betas_tilde_m_1, exp.model.betas_bar_m_1,
            strength=float(mc_strength), norm_mode="channel",
        )[0]
    return x, x_mark, history_rep, prior_rep, gx_rep, cur_y


def differentiable_last3(exp, adapter, x, x_mark, history, prior, gx, x2, mc_strength):
    cur_y = x2
    identity_terms = []
    for t in (2, 1):
        cur_y, eps_delta, _x0 = reverse_step_pe(
            exp.model, adapter, history, x, x_mark, cur_y, prior, gx, t,
            exp.model.num_timesteps,
            exp.model.alphas, exp.model.one_minus_alphas_bar_sqrt,
            exp.model.alphas_cumprod, exp.model.alphas_cumprod_sum,
            exp.model.alphas_cumprod_prev, exp.model.alphas_cumprod_sum_prev,
            exp.model.betas_tilde_m_1, exp.model.betas_bar_m_1,
            exp.model.betas_bar,
            adapter_strength=1.0, active=True, mc_strength=mc_strength,
        )
        identity_terms.append(eps_delta.square().mean())
    x0, eps_delta = final_step_pe(
        exp.model, adapter, history, x, x_mark, cur_y, prior, gx,
        exp.model.num_timesteps,
        exp.model.one_minus_alphas_bar_sqrt, exp.model.betas_bar,
        adapter_strength=1.0, active=True,
    )
    identity_terms.append(eps_delta.square().mean())
    return x0, torch.stack(identity_terms).mean()


def forward_dsm_loss(exp, adapter, batch_x, batch_x_mark, truth, history, prior, gx):
    t = int(torch.randint(0, 3, (1,), device=truth.device).item())
    t_tensor = torch.full((truth.shape[0],), t, device=truth.device, dtype=torch.long)
    e = torch.randn_like(truth)
    beta_bar = extract(exp.model.betas_bar, t_tensor, truth)
    noise = e * torch.sqrt((beta_bar * gx).clamp_min(EPS))
    y_t = q_sample(
        truth, prior, exp.model.alphas_bar_sqrt,
        exp.model.one_minus_alphas_bar_sqrt, t_tensor, noise=noise,
    )
    with torch.no_grad():
        eps_theta, _sigma = exp.model(
            batch_x, batch_x_mark, y_t, prior, gx, t_tensor
        )
    eps_delta = adapter(history, y_t, eps_theta, prior, gx, t, exp.model.num_timesteps)
    return (eps_theta + eps_delta - e).square().mean(), eps_delta.square().mean()


def train(exp, adapter, epochs, train_batches, n_samples, lr, mc_strength, dsm_weight, identity_weight):
    for module in (exp.model, exp.cond_pred_model, exp.cond_pred_model_g):
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    if exp.prior_terminal_bridge is not None:
        exp.prior_terminal_bridge.eval()
        for parameter in exp.prior_terminal_bridge.parameters():
            parameter.requires_grad_(False)

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=float(lr), weight_decay=1e-4)
    logs = []
    for epoch in range(int(epochs)):
        reproducible(20260720 + epoch)
        adapter.train()
        running = {"loss": 0.0, "crps": 0.0, "dsm": 0.0, "identity": 0.0}
        count = 0
        for batch_index, batch in enumerate(exp.train_loader):
            if batch_index >= int(train_batches):
                break
            batch_x, batch_x_mark, truth, history, prior, gx = prepare_batch(exp, batch)
            x, x_mark, history_r, prior_r, gx_r, x2 = rollout_to_x2(
                exp, batch_x, batch_x_mark, history, prior, gx,
                n_samples, mc_strength,
            )
            optimizer.zero_grad(set_to_none=True)
            samples_flat, rollout_identity = differentiable_last3(
                exp, adapter, x, x_mark, history_r, prior_r, gx_r, x2,
                mc_strength,
            )
            bsz, horizon, channels = truth.shape
            samples = samples_flat.reshape(bsz, int(n_samples), horizon, channels) \
                .permute(0, 2, 3, 1)
            crps_loss = empirical_ensemble_crps(samples, truth)
            dsm_loss, dsm_identity = forward_dsm_loss(
                exp, adapter, batch_x, batch_x_mark, truth, history, prior, gx
            )
            identity = 0.5 * (rollout_identity + dsm_identity)
            loss = crps_loss + float(dsm_weight) * dsm_loss \
                + float(identity_weight) * identity
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            running["loss"] += float(loss.detach())
            running["crps"] += float(crps_loss.detach())
            running["dsm"] += float(dsm_loss.detach())
            running["identity"] += float(identity.detach())
            count += 1
            print(
                f"[rollout-crps] epoch {epoch + 1}/{epochs} batch "
                f"{batch_index + 1}/{train_batches} "
                f"loss={running['loss']/count:.5f} crps={running['crps']/count:.5f} "
                f"dsm={running['dsm']/count:.5f}",
                flush=True,
            )
        logs.append({"epoch": epoch + 1, **{k: v / max(count, 1) for k, v in running.items()}})
    return logs


def set_eval_mode(exp, adapter, enabled, strength, mc_strength):
    exp.rollout_crps_adapter = adapter
    exp.use_rollout_crps_adapter = 1 if enabled else 0
    exp.rollout_crps_adapter_strength = float(strength)
    exp.rollout_crps_active_steps = "0,1,2"
    exp.rollout_crps_mc_strength = float(mc_strength)
    exp.use_rclr_v1 = 0
    exp.use_marginal_consistency = 0 if enabled else 1
    exp.marginal_consistency_strength = float(mc_strength)
    exp.marginal_consistency_norm = "channel"
    exp.marginal_consistency_start_ratio = 1.0


def evaluate(exp, loader, seed):
    reproducible(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return exp._evaluate(loader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260710)
    parser.add_argument("--out_dir", default="diagnostics/rollout_crps_adapter")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train_batches", type=int, default=8)
    parser.add_argument("--n_samples", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--max_ratio", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mc_strength", type=float, default=0.5)
    parser.add_argument("--dsm_weight", type=float, default=0.1)
    parser.add_argument("--identity_weight", type=float, default=0.01)
    parser.add_argument("--strength_grid", default="0.0,0.25,0.5,0.75,1.0")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.fit_batches = 0
    args.clip_ratio = 0.5
    args.use_mc = 0
    args.fast_val = True
    args.fast_test = True
    exp = make_exp(args)
    adapter = EpsResidualAdapter(
        exp.dataset.num_features, hidden=args.hidden, max_ratio=args.max_ratio
    ).to(exp.device)
    train_log = train(
        exp, adapter, args.epochs, args.train_batches, args.n_samples,
        args.lr, args.mc_strength, args.dsm_weight, args.identity_weight,
    )
    adapter.eval()
    adapter_path = out_dir / f"rollout_crps_adapter_seed{args.seed}.pth"
    torch.save(adapter.state_dict(), adapter_path)

    set_eval_mode(exp, adapter, False, 0.0, args.mc_strength)
    baseline_val = evaluate(exp, exp.val_loader, args.eval_seed)
    val_results = []
    for strength in [float(x) for x in args.strength_grid.split(",") if x.strip()]:
        set_eval_mode(exp, adapter, True, strength, args.mc_strength)
        metrics = evaluate(exp, exp.val_loader, args.eval_seed)
        val_results.append({"strength": strength, "metrics": metrics})
    best = min(val_results, key=lambda item: item["metrics"]["crps"])

    set_eval_mode(exp, adapter, False, 0.0, args.mc_strength)
    baseline_test = evaluate(exp, exp.test_loader, args.eval_seed + 1)
    set_eval_mode(exp, adapter, True, best["strength"], args.mc_strength)
    adapter_test = evaluate(exp, exp.test_loader, args.eval_seed + 1)
    delta = {key: adapter_test[key] - baseline_test[key] for key in baseline_test if key in adapter_test}
    result = {
        "checkpoint": str(args.ckpt_dir),
        "seed": args.seed,
        "train_config": vars(args),
        "train_log": train_log,
        "adapter_path": str(adapter_path),
        "baseline_val": baseline_val,
        "val_results": val_results,
        "best_strength": best["strength"],
        "baseline_test": baseline_test,
        "adapter_test": adapter_test,
        "delta_adapter_minus_mc": delta,
    }
    # Remove non-serializable accidental fields if argparse changes later.
    result["train_config"] = {k: v for k, v in result["train_config"].items() if isinstance(v, (str, int, float, bool))}
    out_path = out_dir / f"rollout_crps_seed{args.seed}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[rollout-crps] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
