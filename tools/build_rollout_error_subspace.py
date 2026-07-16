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


def make_exp(args):
    exp = NsDiffForecast(
        model_type=args.model_type or f"NsDiff_{args.dataset_type}_ERROR_SUBSPACE",
        dataset_type=args.dataset_type,
        device=args.device,
        batch_size=int(args.batch_size),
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
    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()
    if getattr(exp, "prior_terminal_bridge", None) is not None:
        exp.prior_terminal_bridge.eval()
    return exp


@torch.no_grad()
def collect_errors(exp, loader, num_batches):
    errors = []
    done = 0
    for batch in loader:
        if done >= num_batches:
            break
        batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark = batch
        batch_x = batch_x.to(exp.device).float()
        batch_y = batch_y.to(exp.device).float()
        batch_x_mark = batch_x_mark.to(exp.device).float()
        batch_y_mark = batch_y_mark.to(exp.device).float()
        preds, true = exp._process_val_batch(batch_x, batch_y, batch_x_mark, batch_y_mark)
        pred_mean = preds.mean(dim=-1)
        err = (pred_mean.to(true.device) - true).detach().cpu()
        errors.append(err.reshape(err.shape[0], -1))
        done += 1
        print(f"processed {done}/{num_batches} batches, errors={sum(x.shape[0] for x in errors)}", flush=True)
    if not errors:
        raise RuntimeError("no errors collected")
    return torch.cat(errors, dim=0), true.shape[1], true.shape[2], done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--dataset_type", default="ETTh1")
    parser.add_argument("--model_type", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=20260707)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--num_batches", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--minisample", type=int, default=1)
    parser.add_argument("--max_rank", type=int, default=32)
    parser.add_argument("--out_dir", default="diagnostics/rollout_error_subspace")
    args = parser.parse_args()

    reproducible(args.eval_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.eval_seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = make_exp(args)
    loader = {"train": exp.train_loader, "val": exp.val_loader, "test": exp.test_loader}[args.split]
    errors, horizon, channels, done = collect_errors(exp, loader, int(args.num_batches))

    mean = errors.mean(dim=0, keepdim=True)
    centered = errors - mean
    _u, s, vh = torch.linalg.svd(centered.float(), full_matrices=False)
    rank = min(int(args.max_rank), vh.shape[0])
    basis = vh[:rank].reshape(rank, horizon, channels).contiguous()
    eig = s.square()
    evr = eig / eig.sum().clamp_min(1e-12)
    payload = {
        "basis": basis,
        "mean_error": mean.reshape(horizon, channels).contiguous(),
        "singular_values": s[:rank].contiguous(),
        "explained_variance_ratio": evr[:rank].contiguous(),
        "shape": {"horizon": horizon, "channels": channels, "rank": rank},
        "metadata": {
            "checkpoint": str(args.ckpt_dir),
            "dataset_type": args.dataset_type,
            "split": args.split,
            "num_batches": done,
            "num_errors": int(errors.shape[0]),
            "eval_seed": int(args.eval_seed),
        },
    }
    out_path = out_dir / "error_subspace.pt"
    torch.save(payload, out_path)
    summary = {
        "out_path": str(out_path),
        "num_errors": int(errors.shape[0]),
        "rank": rank,
        "top_explained_variance": [float(x) for x in evr[: min(rank, 10)]],
        "cum_explained_variance": [float(x) for x in evr.cumsum(0)[: min(rank, 10)]],
    }
    with open(out_dir / "error_subspace_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
