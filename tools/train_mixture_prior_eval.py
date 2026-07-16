import argparse
import json
import os
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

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


class MixturePriorHead(nn.Module):
    def __init__(
        self,
        seq_len,
        pred_len,
        channels,
        k=5,
        hidden=256,
        max_scale=1.0,
        learn_variance=False,
        log_scale_min=-4.0,
        log_scale_max=2.0,
        init_component_spread=0.0,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.channels = int(channels)
        self.k = int(k)
        self.max_scale = float(max_scale)
        self.learn_variance = bool(learn_variance)
        self.log_scale_min = float(log_scale_min)
        self.log_scale_max = float(log_scale_max)
        self.init_component_spread = float(init_component_spread)
        inp = self.seq_len * self.channels + 4 * self.channels
        per_component = self.k * self.pred_len * self.channels
        out = per_component + self.k
        if self.learn_variance:
            out += per_component
        self.net = nn.Sequential(
            nn.Linear(inp, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out),
        )
        # Start from the original single-prior F(x); components learn residuals.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        if self.init_component_spread > 0.0 and self.k > 1:
            offsets = torch.linspace(
                -self.init_component_spread,
                self.init_component_spread,
                steps=self.k,
            )
            resid_bias = offsets.view(self.k, 1, 1).expand(
                self.k, self.pred_len, self.channels
            )
            with torch.no_grad():
                self.net[-1].bias[:per_component].copy_(resid_bias.reshape(-1))

    def forward(self, x, base_mu):
        tail = x[:, -min(48, x.shape[1]):, :]
        stats = torch.cat(
            [
                x[:, -1, :],
                tail.mean(dim=1),
                tail.std(dim=1, unbiased=False).clamp_min(EPS),
                (x[:, -1, :] - x[:, -min(24, x.shape[1]), :]),
            ],
            dim=-1,
        )
        feat = torch.cat([x.flatten(1), stats], dim=-1)
        raw = self.net(feat)
        n_resid = self.k * self.pred_len * self.channels
        resid_raw = raw[:, :n_resid].view(-1, self.k, self.pred_len, self.channels)
        offset = n_resid
        if self.learn_variance:
            log_scale_raw = raw[:, offset:offset + n_resid].view(
                -1, self.k, self.pred_len, self.channels
            )
            offset += n_resid
            raw_bound = max(abs(self.log_scale_min), abs(self.log_scale_max))
            log_var_scale = (raw_bound * torch.tanh(log_scale_raw)).clamp(
                min=self.log_scale_min,
                max=self.log_scale_max,
            )
        else:
            log_var_scale = torch.zeros_like(resid_raw)
        logits = raw[:, offset:]

        scale = tail.std(dim=1, keepdim=True, unbiased=False).clamp_min(EPS).unsqueeze(1)
        resid = self.max_scale * torch.tanh(resid_raw) * scale
        means = base_mu.unsqueeze(1) + resid
        var_scale = torch.exp(log_var_scale).clamp_min(EPS)
        return means, logits, var_scale


def make_exp(args):
    exp = NsDiffForecast(
        model_type=args.model_type or f"NsDiff_{args.dataset_type}_MIXTURE_PRIOR_EVAL",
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
    )
    exp._setup_run(args.seed)
    exp.diffusion_config.testing.minisample = int(args.minisample)
    exp.run_save_dir = str(Path(args.out_dir))
    load_checkpoint(exp, args.ckpt_dir)
    exp._init_metrics()
    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()
    for module in [exp.model, exp.cond_pred_model, exp.cond_pred_model_g]:
        for p in module.parameters():
            p.requires_grad_(False)
    return exp


def _base_prior(exp, batch_x, batch_x_mark, batch_y_mark):
    batch_y_mark_input = torch.concat(
        [batch_x_mark[:, -exp.label_len:, :], batch_y_mark], dim=1
    )
    dec_inp_pred = torch.zeros(
        [batch_x.size(0), exp.pred_len, exp.dataset.num_features],
        device=exp.device,
        dtype=batch_x.dtype,
    )
    dec_inp_label = batch_x[:, -exp.label_len:, :]
    dec_inp = torch.cat([dec_inp_label, dec_inp_pred], dim=1)
    with torch.no_grad():
        base_mu, _ = exp.cond_pred_model(batch_x, batch_x_mark, dec_inp, batch_y_mark_input)
        base_var = exp.cond_pred_model_g(batch_x).clamp_min(EPS)
    return base_mu[:, -exp.pred_len:, :], base_var[:, -exp.pred_len:, :]


def _prepare(batch, exp):
    batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
    batch_x = batch_x.to(exp.device).float()
    batch_y = batch_y.to(exp.device).float()
    batch_x_mark = batch_x_mark.to(exp.device).float()
    batch_y_mark = batch_y_mark.to(exp.device).float()
    y = batch_y[:, -exp.pred_len:, :]
    base_mu, base_var = _base_prior(exp, batch_x, batch_x_mark, batch_y_mark)
    return batch_x, y, base_mu, base_var


def mixture_min_mse_loss(means, y, diversity_weight=0.01):
    per_comp = (means - y.unsqueeze(1)).square().mean(dim=(2, 3))
    winner = per_comp.min(dim=1).values.mean()
    comp_center = means.mean(dim=1, keepdim=True)
    diversity = (means - comp_center).square().mean()
    return winner - float(diversity_weight) * diversity, winner.detach(), diversity.detach()


def mixture_nll_loss(means, logits, var_scale, base_var, y, scale_reg_weight=0.001):
    var = (base_var.unsqueeze(1) * var_scale).clamp_min(1e-5)
    sq = (y.unsqueeze(1) - means).square()
    # Average across horizon/channels so the loss scale stays comparable across datasets.
    log_prob = -0.5 * (sq / var + torch.log(var)).mean(dim=(2, 3))
    log_mix = torch.log_softmax(logits, dim=-1) + log_prob
    nll = -torch.logsumexp(log_mix, dim=-1).mean()
    scale_reg = torch.log(var_scale).square().mean()
    return nll + float(scale_reg_weight) * scale_reg, nll.detach(), scale_reg.detach()


def mixture_sample_crps_loss(
    means,
    var_scale,
    base_var,
    y,
    noise_repeats=4,
    scale_reg_weight=0.001,
):
    var = (base_var.unsqueeze(1) * var_scale).clamp_min(EPS)
    eps = torch.randn(
        means.shape[0],
        means.shape[1],
        int(noise_repeats),
        means.shape[2],
        means.shape[3],
        device=means.device,
        dtype=means.dtype,
    )
    samples = means.unsqueeze(2) + torch.sqrt(var).unsqueeze(2) * eps
    samples = samples.reshape(means.shape[0], -1, means.shape[2], means.shape[3])
    truth = y.unsqueeze(1)
    sharpness = torch.abs(samples - truth).mean()
    spread = torch.abs(samples.unsqueeze(2) - samples.unsqueeze(1)).mean()
    crps = sharpness - 0.5 * spread
    scale_reg = torch.log(var_scale).square().mean()
    return crps + float(scale_reg_weight) * scale_reg, crps.detach(), spread.detach()


def means_to_samples(
    means,
    logits,
    base_var,
    num_samples,
    noise_scale=1.0,
    deterministic=False,
    var_scale=None,
):
    bsz, k, horizon, channels = means.shape
    num_samples = int(num_samples)
    probs = torch.softmax(logits, dim=-1)
    if deterministic:
        comp_idx = torch.arange(num_samples, device=means.device) % k
        comp_idx = comp_idx.view(1, num_samples).expand(bsz, num_samples)
    else:
        comp_idx = torch.multinomial(probs, num_samples=num_samples, replacement=True)
    gather_idx = comp_idx.view(bsz, num_samples, 1, 1).expand(bsz, num_samples, horizon, channels)
    chosen = torch.gather(means, dim=1, index=gather_idx)
    if float(noise_scale) > 0.0:
        if var_scale is None:
            chosen_var = base_var.unsqueeze(1).expand_as(means)
        else:
            chosen_var = base_var.unsqueeze(1) * var_scale
        chosen_var = torch.gather(chosen_var, dim=1, index=gather_idx).clamp_min(EPS)
        noise = torch.randn_like(chosen) * torch.sqrt(chosen_var)
        chosen = chosen + float(noise_scale) * noise
    return chosen.permute(0, 2, 3, 1)


def baseline_prior_samples(base_mu, base_var, num_samples, noise_scale=1.0):
    samples = base_mu.unsqueeze(1).repeat(1, int(num_samples), 1, 1)
    if float(noise_scale) > 0.0:
        samples = samples + float(noise_scale) * torch.randn_like(samples) * torch.sqrt(
            base_var.unsqueeze(1).clamp_min(EPS)
        )
    return samples.permute(0, 2, 3, 1)


def evaluate(exp, head, loader, seed, num_samples, noise_scale):
    reproducible(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    exp.metrics.reset()
    base_metrics = None
    mixture_metrics = None
    exp.metrics.reset()
    with torch.no_grad():
        for batch in loader:
            batch_x, y, base_mu, base_var = _prepare(batch, exp)
            preds = baseline_prior_samples(base_mu, base_var, num_samples, noise_scale)
            update_metrics(preds.contiguous().cpu(), y.contiguous().cpu(), exp.metrics)
    base_metrics = {name: float(metric.compute()) for name, metric in exp.metrics.items()}

    exp.metrics.reset()
    with torch.no_grad():
        for batch in loader:
            batch_x, y, base_mu, base_var = _prepare(batch, exp)
            means, logits, var_scale = head(batch_x, base_mu)
            preds = means_to_samples(
                means, logits, base_var, num_samples, noise_scale, var_scale=var_scale
            )
            update_metrics(preds.contiguous().cpu(), y.contiguous().cpu(), exp.metrics)
    mixture_metrics = {name: float(metric.compute()) for name, metric in exp.metrics.items()}
    return base_metrics, mixture_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260709)
    parser.add_argument("--out_dir", default="diagnostics/mixture_prior_eval")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--max_scale", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--num_batches", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--diversity_weight", type=float, default=0.02)
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--noise_scale", type=float, default=1.0)
    parser.add_argument("--loss", choices=["min_mse", "nll", "crps"], default="min_mse")
    parser.add_argument("--learn_variance", action="store_true")
    parser.add_argument("--scale_reg_weight", type=float, default=0.001)
    parser.add_argument("--crps_noise_repeats", type=int, default=4)
    parser.add_argument("--log_scale_min", type=float, default=-4.0)
    parser.add_argument("--log_scale_max", type=float, default=2.0)
    parser.add_argument("--init_component_spread", type=float, default=0.0)
    args = parser.parse_args()

    reproducible(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = make_exp(args)
    head = MixturePriorHead(
        exp.windows,
        exp.pred_len,
        exp.dataset.num_features,
        k=args.k,
        hidden=args.hidden,
        max_scale=args.max_scale,
        learn_variance=args.learn_variance,
        log_scale_min=args.log_scale_min,
        log_scale_max=args.log_scale_max,
        init_component_spread=args.init_component_spread,
    ).to(exp.device)
    opt = torch.optim.AdamW(head.parameters(), lr=float(args.lr), weight_decay=1e-4)

    history = []
    global_step = 0
    for epoch in range(int(args.epochs)):
        head.train()
        for batch_idx, batch in enumerate(exp.train_loader):
            if batch_idx >= int(args.num_batches):
                break
            batch_x, y, base_mu, _base_var = _prepare(batch, exp)
            means, logits, var_scale = head(batch_x, base_mu)
            if args.loss == "nll":
                loss, winner, diversity = mixture_nll_loss(
                    means,
                    logits,
                    var_scale,
                    _base_var,
                    y,
                    scale_reg_weight=args.scale_reg_weight,
                )
            elif args.loss == "crps":
                loss, winner, diversity = mixture_sample_crps_loss(
                    means,
                    var_scale,
                    _base_var,
                    y,
                    noise_repeats=args.crps_noise_repeats,
                    scale_reg_weight=args.scale_reg_weight,
                )
            else:
                loss, winner, diversity = mixture_min_mse_loss(
                    means, y, diversity_weight=args.diversity_weight
                )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            opt.step()
            global_step += 1
            if global_step == 1 or global_step % 50 == 0:
                item = {
                    "step": global_step,
                    "epoch": epoch,
                    "batch": batch_idx,
                    "loss": float(loss.detach().cpu()),
                    "winner_mse": float(winner.cpu()),
                    "diversity": float(diversity.cpu()),
                }
                history.append(item)
                print(
                    f"[mixture-prior] step={global_step} loss={item['loss']:.6f} "
                    f"winner_mse={item['winner_mse']:.6f} diversity={item['diversity']:.6f}",
                    flush=True,
                )

    head.eval()
    val_base, val_mix = evaluate(
        exp, head, exp.val_loader, args.eval_seed, args.num_samples, args.noise_scale
    )
    test_base, test_mix = evaluate(
        exp, head, exp.test_loader, args.eval_seed + 1, args.num_samples, args.noise_scale
    )
    result = {
        "checkpoint": str(args.ckpt_dir),
        "dataset_type": args.dataset_type,
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "k": args.k,
        "max_scale": args.max_scale,
        "diversity_weight": args.diversity_weight,
        "loss": args.loss,
        "learn_variance": args.learn_variance,
        "scale_reg_weight": args.scale_reg_weight,
        "crps_noise_repeats": args.crps_noise_repeats,
        "log_scale_min": args.log_scale_min,
        "log_scale_max": args.log_scale_max,
        "init_component_spread": args.init_component_spread,
        "num_samples": args.num_samples,
        "noise_scale": args.noise_scale,
        "val_baseline_prior": val_base,
        "val_mixture_prior": val_mix,
        "test_baseline_prior": test_base,
        "test_mixture_prior": test_mix,
        "delta_test_mixture_minus_baseline": {
            key: test_mix[key] - test_base[key] for key in test_base if key in test_mix
        },
        "history": history,
    }
    out_json = out_dir / f"mixture_prior_{args.dataset_type}_seed{args.seed}.json"
    out_pth = out_dir / f"mixture_prior_head_{args.dataset_type}_seed{args.seed}.pth"
    torch.save(head.state_dict(), out_pth)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({
        "val_baseline_crps": val_base["crps"],
        "val_mixture_crps": val_mix["crps"],
        "test_baseline_crps": test_base["crps"],
        "test_mixture_crps": test_mix["crps"],
        "delta_test_crps": result["delta_test_mixture_minus_baseline"]["crps"],
        "out_json": str(out_json),
    }, indent=2))


if __name__ == "__main__":
    main()
