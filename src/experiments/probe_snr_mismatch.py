"""
Exposure-bias / per-step SNR-mismatch probe for NsDiff.
=======================================================

Goal
----
Along the reverse sampling chain, check whether the *inference* iterate y_t
(generated autoregressively from y_{t+1}) carries the noise level the *forward*
schedule expects at that t. This is the train/inference inconsistency you asked
about:

  - training:  y_t = q_sample(TRUE y0, t)            -> "on-manifold" state
  - inference: y_t = reverse-step output from y_{t+1} -> drifts off-manifold

We compare, per schedule index t:
  reverse_noise_power(t) = E[(y_t^infer - forward_mean_t)^2]
  expected_noise_power(t) = forward_noise_t  (what the schedule says should be there)
  mismatch_ratio(t)       = reverse / expected

  ratio == 1  -> iterate sits exactly where the schedule expects (no mismatch)
  ratio  > 1  -> noisier than expected (drifted / prior mismatch)
  ratio  < 1  -> cleaner than expected

forward_mean_t   = sqrt(abar_t) * y0_true + (1 - sqrt(abar_t)) * y_0_hat
forward_noise_t  = (betas_bar_t - betas_tilde_t) * gx + betas_tilde_t * y_sigma
(these mirror q_sample + cal_forward_noise exactly; using true y0 is fine here,
 this is a diagnostic, not inference.)

It also reports the per reverse-step "movement" ||y_k - y_{k-1}||^2, which shows
directly where the chain does its work.

How to run (Windows cmd) -- same flags as a normal run, plus `probe` subcommand
-------------------------------------------------------------------------------
  set PYTHONPATH=.
  python ./src/experiments/probe_snr_mismatch.py ^
     --dataset_type=ETTh1 --device=cuda:0 --batch_size=32 ^
     --horizon=1 --pred_len=192 --windows=168 --load_pretrain=True ^
     probe --seed=1 --n_batches=5

Requires a trained checkpoint (run NsDiff.py first so model.pth exists in the
run_save_dir for this seed/config).
"""

import os
import json
import re
import sys
import types
import warnings
from dataclasses import dataclass

os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")
sys.modules.setdefault("wandb", types.SimpleNamespace())

import numpy as np
import torch
import fire

from src.experiments.NsDiff import NsDiffForecast
from src.layer.nsdiff_utils import p_sample_loop
from src.layer.snr_corrected_sampling import p_sample_loop_with_correction
from src.utils.sigma import wv_sigma_trailing


@dataclass
class NsDiffProbe(NsDiffForecast):
    num_worker: int = 0

    def _init_metrics(self):
        self.metrics = None
        self.task_pool = None

    def _load_probe_ckpt(self, ckpt_dir=None):
        """Load model + f + g, robust to the config-hash folder name.

        The harness keys run_save_dir by a hash of ALL hyperparams, so a probe
        launched with slightly different flags (e.g. omitting --epochs/--patience)
        computes a DIFFERENT hash than the training run. We therefore search:
          1) an explicit --ckpt_dir, if given
          2) the harness' own run_save_dir (works if flags match exactly)
          3) ANY trained run folder under results/runs/<model>/<ds>/w<W>h1s<P>/
        and load the first folder that has all three .pth files.
        """
        import glob
        dev = self.device
        base_parts = [
            os.path.join(
                "./results/runs", str(self.model_type), str(self.dataset_type),
                f"w{self.windows}h1s{self.pred_len}",
            )
        ]
        fallback_root = os.path.join("./results/runs", "*", str(self.dataset_type), f"w{self.windows}h1s{self.pred_len}")
        import glob
        base_parts += sorted(glob.glob(fallback_root))
        candidates = []
        if ckpt_dir:
            candidates.append(ckpt_dir)
        hashed = getattr(self, "run_save_dir", None)
        if hashed:
            candidates.append(hashed)
        for base in base_parts:
            candidates += sorted(glob.glob(os.path.join(base, "*")))

        seen = set()
        for d in candidates:
            if not d or d in seen:
                continue
            seen.add(d)
            mp = os.path.join(d, "model.pth")
            fp = os.path.join(d, "cond_pred_model.pth")
            gp = os.path.join(d, "cond_pred_model_g.pth")
            if os.path.isfile(mp) and os.path.isfile(fp) and os.path.isfile(gp):
                args_path = os.path.join(d, "args.json")
                if os.path.isfile(args_path):
                    with open(args_path, "r", encoding="utf-8") as f:
                        args = json.load(f)
                    trained_T = int(args.get("diffusion_steps", -1))
                    if trained_T != int(self.diffusion_steps):
                        print(f"[probe] skipped T-mismatch checkpoint: {d} (trained T={trained_T}, requested T={self.diffusion_steps})")
                        continue
                    # old checkpoints predate the beta_schedule field -> assume linear
                    trained_sched = str(args.get("beta_schedule", "linear"))
                    if trained_sched != str(self.beta_schedule):
                        print(f"[probe] skipped schedule-mismatch checkpoint: {d} "
                              f"(trained {trained_sched}, requested {self.beta_schedule})")
                        continue
                try:
                    self.model.load_state_dict(torch.load(mp, map_location=dev))
                    self.cond_pred_model.load_state_dict(torch.load(fp, map_location=dev))
                    self.cond_pred_model_g.load_state_dict(torch.load(gp, map_location=dev))
                except RuntimeError as exc:
                    print(f"[probe] skipped incompatible checkpoint: {d}")
                    print(f"[probe] reason: {exc}")
                    continue
                print(f"[probe] loaded checkpoint from: {d}")
                return True
        print("[probe] ERROR: no (model.pth + cond_pred_model.pth + cond_pred_model_g.pth) found.")
        print(f"[probe] searched under: {base_parts}")
        print(f"[probe] and: {[c for c in candidates if c]}")
        print(f"[probe] requested diffusion_steps/T={self.diffusion_steps}; train a matching checkpoint before probing this T.")
        return False

    def probe(
        self,
        seed: int = 1,
        n_batches: int = 5,
        save: bool = True,
        ckpt_dir: str = None,
        correction_strength: float = 0.0,
        snr_mode: str = "residual",
        plot: bool = True,
    ):
        """Run the probe.

        correction_strength : float in [0,1]
            0.0  -> baseline reverse sampling (no correction; identical to p_sample_loop)
            >0   -> apply per-step moment-matching correction toward q(y_{t-1}|y0_proxy,x).
                    1.0 fully matches the empirical noise variance to the schedule's target.
        snr_mode : {"raw", "residual", "scale_norm"}
            raw        -> compare iterate second moments against forward-state second moments.
            residual   -> compare residual noise power against the scheduled noise power.
            scale_norm -> same as residual, after normalizing by local target scale.
        """
        if snr_mode not in {"raw", "residual", "scale_norm"}:
            raise ValueError("snr_mode must be one of: raw, residual, scale_norm")

        # --- reuse the normal harness: builds dataset / loaders / model + ckpt paths ---
        self.num_worker = 0
        self._setup_run(seed)
        if not self._load_probe_ckpt(ckpt_dir):
            print("[probe] make sure you trained this (dataset, windows, pred_len) first.")
            return

        self.model.eval()
        self.cond_pred_model.eval()
        self.cond_pred_model_g.eval()

        # robustly locate the test loader (name may differ across harness versions)
        test_loader = getattr(self, "test_loader", None) or getattr(self, "test_dataloader", None)
        if test_loader is None:
            print("[probe] ERROR: could not find self.test_loader / self.test_dataloader.")
            print(f"[probe] available attrs: {[a for a in dir(self) if 'load' in a.lower()]}")
            return

        m = self.model
        T = int(m.num_timesteps)
        dev = self.device
        EPS = 1e-6

        def buf(x):
            return x.detach().float().to(dev)

        abar = buf(m.alphas_cumprod)            # ᾱ_t            [T]
        sqrt_abar = torch.sqrt(abar)            # sqrt(ᾱ_t)
        betas_bar = buf(m.betas_bar)            # 1 - ᾱ_t        [T]
        betas_tilde = buf(m.betas_tilde)        # β̃_t           [T]
        rolling = int(self.rolling_length)

        # accumulators indexed by schedule t = 0..T-1
        rev_pow = np.zeros(T)
        exp_pow = np.zeros(T)
        step_move = np.zeros(T + 1)             # k = 1..T  (reverse-step movement)
        cnt = 0

        with torch.no_grad():
            for bi, batch in enumerate(test_loader):
                if bi >= n_batches:
                    break
                if len(batch) == 6:
                    bx, by, _origin_x, _origin_y, bxm, bym = batch
                else:
                    bx, by, bxm, bym = batch
                bx = bx.float().to(dev)
                by = by.float().to(dev)
                bxm = bxm.float().to(dev)
                bym = bym.float().to(dev)

                # conditioning, built exactly like _process_val_batch
                bym_in = torch.cat([bxm[:, -self.label_len:, :], bym], dim=1)
                dec_lab = bx[:, -self.label_len:, :]
                dec_pred = torch.zeros(
                    [bx.size(0), self.pred_len, self.dataset.num_features], device=dev
                )
                dec_inp = torch.cat([dec_lab, dec_pred], dim=1)

                y_0_hat, _ = self.cond_pred_model(bx, bxm, dec_inp, bym_in)   # (B,O,N)
                gx = self.cond_pred_model_g(bx)                              # (B,O,N)
                y0 = by[:, -self.pred_len:, :]                               # TRUE future (B,O,N)
                y_T_mean = y_0_hat

                # local rolling variance target (same definition as training)
                y_sigma = wv_sigma_trailing(torch.cat([bx, by], dim=1), rolling)
                y_sigma = y_sigma[:, -self.pred_len:, :] + EPS               # (B,O,N)

                # one reverse trajectory: baseline or corrected, depending on flag
                if correction_strength > 0:
                    seq = p_sample_loop_with_correction(
                        m, bx, bxm, y_0_hat, gx, y_T_mean,
                        T, m.alphas, m.one_minus_alphas_bar_sqrt,
                        m.alphas_cumprod, m.alphas_cumprod_sum,
                        m.alphas_cumprod_prev, m.alphas_cumprod_sum_prev,
                        m.betas_tilde, m.betas_bar,
                        m.betas_tilde_m_1, m.betas_bar_m_1,
                        correction_strength=correction_strength,
                    )
                else:
                    seq = p_sample_loop(
                        m, bx, bxm, y_0_hat, gx, y_T_mean,
                        T, m.alphas, m.one_minus_alphas_bar_sqrt,
                        m.alphas_cumprod, m.alphas_cumprod_sum,
                        m.alphas_cumprod_prev, m.alphas_cumprod_sum_prev,
                        m.betas_tilde, m.betas_bar,
                        m.betas_tilde_m_1, m.betas_bar_m_1,
                    )
                # seq has length T+1.  seq[k] sits at schedule index t = (T-1) - k
                # for k = 0..T-1 ; seq[T] is the final clean readout (t=0 output).

                # per reverse-step movement (how much each step changes the iterate)
                for k in range(1, len(seq)):
                    step_move[k] += ((seq[k] - seq[k - 1]) ** 2).mean().item()

                # exposure-bias / SNR mismatch per schedule t
                for k in range(0, T):
                    t = (T - 1) - k
                    sa = sqrt_abar[t]
                    forward_mean = sa * y0 + (1.0 - sa) * y_0_hat            # (B,O,N)
                    fwd_noise = (betas_bar[t] - betas_tilde[t]) * gx + betas_tilde[t] * y_sigma
                    if snr_mode == "raw":
                        rev_pow[t] += (seq[k] ** 2).mean().item()
                        exp_pow[t] += (forward_mean ** 2 + fwd_noise).mean().item()
                    elif snr_mode == "residual":
                        resid = seq[k] - forward_mean
                        rev_pow[t] += (resid ** 2).mean().item()
                        exp_pow[t] += fwd_noise.mean().item()
                    else:
                        resid = seq[k] - forward_mean
                        scale = torch.clamp(fwd_noise, min=EPS)
                        rev_pow[t] += ((resid ** 2) / scale).mean().item()
                        exp_pow[t] += torch.ones_like(scale).mean().item()
                cnt += 1

        if cnt == 0:
            print("[probe] no batches processed.")
            return

        rev_pow /= cnt
        exp_pow /= cnt
        step_move /= cnt
        ratio = rev_pow / np.clip(exp_pow, 1e-12, None)
        log_ratio = np.log(np.clip(ratio, 1e-12, None))

        mode = f"corrected(alpha={correction_strength})" if correction_strength > 0 else "baseline"
        print(f"\n==== NsDiff exposure-bias / SNR-mismatch probe [{mode}, snr_mode={snr_mode}] ====")
        print(f"batches={cnt}  T={T}  (t=0 is cleanest/output end, t={T-1} is noisiest/prior end)")
        print(f"{'t':>3} {'rev_pow':>11} {'exp_pow':>11} {'ratio':>8} {'|log ratio|':>11}")
        for t in range(T - 1, -1, -1):   # print noisiest -> cleanest (sampling order)
            print(f"{t:>3} {rev_pow[t]:>11.4f} {exp_pow[t]:>11.4f} {ratio[t]:>8.3f} {abs(log_ratio[t]):>11.3f}")

        print("\nReading it:")
        print("  ratio==1 : iterate on the forward manifold (no mismatch).")
        print("  ratio >1 : NOISIER than schedule expects (drift / prior mismatch).")
        print("  ratio <1 : cleaner than expected.")
        print("  Big |log ratio| near t=0  -> exposure bias piles up at the clean end.")
        print("  Big |log ratio| near t=T-1 -> prior mismatch (forward never reaches the prior).")

        print(f"\nper reverse-step movement ||y_k - y_(k-1)||^2  (k=1..T; k=T is final readout):")
        for k in range(1, T + 1):
            t_from = T - k
            t_to = max(T - k - 1, 0)
            print(f"  step k={k:>2}  (t={t_from:>2} -> {t_to:>2}): {step_move[k]:.6f}")

        if save:
            outdir = os.path.join(
                "./results/probe", str(self.dataset_type),
                f"w{self.windows}h1s{self.pred_len}",
            )
            os.makedirs(outdir, exist_ok=True)
            tag = "baseline" if correction_strength <= 0 else f"corr{correction_strength:g}"
            out_stem = f"snr_mismatch_T{T}_b{cnt}_{snr_mode}_{tag}"
            out_path = os.path.join(outdir, f"{out_stem}.npz")
            np.savez(
                out_path,
                rev_pow=rev_pow, exp_pow=exp_pow, ratio=ratio,
                log_ratio=log_ratio, step_move=step_move,
                correction_strength=correction_strength,
                snr_mode=snr_mode,
                T=T,
                n_batches=cnt,
            )
            print(f"\nsaved -> {out_path}")

            if plot:
                try:
                    import matplotlib
                    matplotlib.use("Agg")
                    import matplotlib.pyplot as plt

                    ts = np.arange(T)
                    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
                    axes[0].plot(ts, ratio, marker="o", linewidth=1.5)
                    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1)
                    axes[0].set_ylabel("ratio")
                    axes[0].set_title(
                        f"{self.dataset_type} SNR mismatch | T={T}, batches={cnt}, mode={snr_mode}"
                    )
                    axes[0].grid(True, alpha=0.3)
                    axes[1].plot(ts, np.abs(log_ratio), marker="o", linewidth=1.5, color="tab:red")
                    axes[1].set_xlabel("schedule t (0=clean, T-1=noisy)")
                    axes[1].set_ylabel("|log ratio|")
                    axes[1].grid(True, alpha=0.3)
                    fig.tight_layout()
                    png_path = os.path.join(outdir, f"{out_stem}.png")
                    fig.savefig(png_path, dpi=160)
                    plt.close(fig)
                    print(f"plot  -> {png_path}")
                except Exception as exc:
                    warnings.warn(f"failed to write plot: {exc}")

    def effective_noise_probes(
        self,
        seed: int = 1,
        n_batches: int = 5,
        save: bool = True,
        ckpt_dir: str = None,
        correction_strength: float = 0.0,
        self_sigma_mode: str = "gx",
    ):
        """Run the three effective-noise-level probes.

        probe 1: forward-manifold reference, q(x_t | true y0)
        probe 2: reverse rollout vs q(x_t | true y0)
        probe 3: self-consistency, reverse state vs q(x_t | generated x0)

        t_eff is estimated by asking which forward timestep tau gives the
        closest normalized residual power for the observed state.
        """
        if self_sigma_mode != "gx":
            raise ValueError("only self_sigma_mode='gx' is currently supported")

        self.num_worker = 0
        self._setup_run(seed)
        if not self._load_probe_ckpt(ckpt_dir):
            print("[effective_noise_probes] make sure you trained this T/config first.")
            return

        self.model.eval()
        self.cond_pred_model.eval()
        self.cond_pred_model_g.eval()

        test_loader = getattr(self, "test_loader", None) or getattr(self, "test_dataloader", None)
        if test_loader is None:
            print("[effective_noise_probes] ERROR: could not find test loader.")
            return

        m = self.model
        T = int(m.num_timesteps)
        dev = self.device
        eps = 1e-6

        def buf(x):
            return x.detach().float().to(dev)

        sqrt_abar = torch.sqrt(buf(m.alphas_cumprod))
        betas_bar = buf(m.betas_bar)
        betas_tilde = buf(m.betas_tilde)
        rolling = int(self.rolling_length)

        probes = ("forward", "reverse", "self")
        power = {p: np.zeros(T) for p in probes}
        ref_power = {p: np.zeros(T) for p in probes}
        ratio = {p: np.zeros(T) for p in probes}
        t_eff = {p: np.zeros(T) for p in probes}
        t_eff_abs_err = {p: np.zeros(T) for p in probes}
        forward_snr = np.zeros(T)
        forward_mean_value = np.zeros(T)
        forward_std_value = np.zeros(T)
        cnt = 0

        def forward_mean_var(endpoint, endpoint_sigma, y_0_hat, gx, tau):
            mean = sqrt_abar[tau] * endpoint + (1.0 - sqrt_abar[tau]) * y_0_hat
            var = (betas_bar[tau] - betas_tilde[tau]) * gx + betas_tilde[tau] * endpoint_sigma
            return mean, torch.clamp(var, min=eps)

        def effective_t_for_state(state, endpoint, endpoint_sigma, y_0_hat, gx):
            scores = []
            ratios = []
            powers = []
            refs = []
            for tau in range(T):
                mean_tau, var_tau = forward_mean_var(endpoint, endpoint_sigma, y_0_hat, gx, tau)
                pow_tau = ((state - mean_tau) ** 2).mean().item()
                ref_tau = var_tau.mean().item()
                r_tau = pow_tau / max(ref_tau, 1e-12)
                scores.append(abs(np.log(max(r_tau, 1e-12))))
                ratios.append(r_tau)
                powers.append(pow_tau)
                refs.append(ref_tau)
            best = int(np.argmin(scores))
            return best, ratios, powers, refs

        def add_observation(name, actual_t, state, endpoint, endpoint_sigma, y_0_hat, gx):
            best, ratios_all, powers_all, refs_all = effective_t_for_state(
                state, endpoint, endpoint_sigma, y_0_hat, gx
            )
            power[name][actual_t] += powers_all[actual_t]
            ref_power[name][actual_t] += refs_all[actual_t]
            ratio[name][actual_t] += ratios_all[actual_t]
            t_eff[name][actual_t] += best
            t_eff_abs_err[name][actual_t] += abs(best - actual_t)

        with torch.no_grad():
            for bi, batch in enumerate(test_loader):
                if bi >= n_batches:
                    break
                if len(batch) == 6:
                    bx, by, _origin_x, _origin_y, bxm, bym = batch
                else:
                    bx, by, bxm, bym = batch
                bx = bx.float().to(dev)
                by = by.float().to(dev)
                bxm = bxm.float().to(dev)
                bym = bym.float().to(dev)

                bym_in = torch.cat([bxm[:, -self.label_len:, :], bym], dim=1)
                dec_lab = bx[:, -self.label_len:, :]
                dec_pred = torch.zeros(
                    [bx.size(0), self.pred_len, self.dataset.num_features], device=dev
                )
                dec_inp = torch.cat([dec_lab, dec_pred], dim=1)

                y_0_hat, _ = self.cond_pred_model(bx, bxm, dec_inp, bym_in)
                gx = self.cond_pred_model_g(bx) + eps
                y0 = by[:, -self.pred_len:, :]
                y_T_mean = y_0_hat

                y_sigma = wv_sigma_trailing(torch.cat([bx, by], dim=1), rolling)
                y_sigma = y_sigma[:, -self.pred_len:, :] + eps

                if correction_strength > 0:
                    seq = p_sample_loop_with_correction(
                        m, bx, bxm, y_0_hat, gx, y_T_mean,
                        T, m.alphas, m.one_minus_alphas_bar_sqrt,
                        m.alphas_cumprod, m.alphas_cumprod_sum,
                        m.alphas_cumprod_prev, m.alphas_cumprod_sum_prev,
                        m.betas_tilde, m.betas_bar,
                        m.betas_tilde_m_1, m.betas_bar_m_1,
                        correction_strength=correction_strength,
                    )
                else:
                    seq = p_sample_loop(
                        m, bx, bxm, y_0_hat, gx, y_T_mean,
                        T, m.alphas, m.one_minus_alphas_bar_sqrt,
                        m.alphas_cumprod, m.alphas_cumprod_sum,
                        m.alphas_cumprod_prev, m.alphas_cumprod_sum_prev,
                        m.betas_tilde, m.betas_bar,
                        m.betas_tilde_m_1, m.betas_bar_m_1,
                    )
                x0_gen = seq[-1]
                self_sigma = gx

                for actual_t in range(T):
                    mean_t, var_t = forward_mean_var(y0, y_sigma, y_0_hat, gx, actual_t)
                    x_fwd = mean_t + torch.sqrt(var_t) * torch.randn_like(y0)
                    add_observation("forward", actual_t, x_fwd, y0, y_sigma, y_0_hat, gx)

                    signal = ((mean_t - y_0_hat) ** 2).mean().item()
                    noise = var_t.mean().item()
                    forward_snr[actual_t] += signal / max(noise, 1e-12)
                    forward_mean_value[actual_t] += x_fwd.mean().item()
                    forward_std_value[actual_t] += x_fwd.std(unbiased=False).item()

                    k = (T - 1) - actual_t
                    x_rev = seq[k]
                    add_observation("reverse", actual_t, x_rev, y0, y_sigma, y_0_hat, gx)
                    add_observation("self", actual_t, x_rev, x0_gen, self_sigma, y_0_hat, gx)
                cnt += 1

        if cnt == 0:
            print("[effective_noise_probes] no batches processed.")
            return

        for name in probes:
            power[name] /= cnt
            ref_power[name] /= cnt
            ratio[name] /= cnt
            t_eff[name] /= cnt
            t_eff_abs_err[name] /= cnt
        forward_snr /= cnt
        forward_mean_value /= cnt
        forward_std_value /= cnt

        tag = "baseline" if correction_strength <= 0 else f"corr{correction_strength:g}"
        print(f"\n==== Effective noise level probes [{tag}] ====")
        print(f"batches={cnt}  T={T}  self_sigma_mode={self_sigma_mode}")
        print("t_eff ~= t means matched; t_eff > t means noisier; t_eff < t means cleaner.")

        print("\nProbe 1: forward-manifold reference")
        print(f"{'t':>3} {'fwd_power':>11} {'ref_power':>11} {'ratio':>8} {'snr':>10} {'t_eff':>8} {'dt':>8} {'x_mean':>10} {'x_std':>10}")
        for t in range(T - 1, -1, -1):
            dt = t_eff["forward"][t] - t
            print(
                f"{t:>3} {power['forward'][t]:>11.4f} {ref_power['forward'][t]:>11.4f} "
                f"{ratio['forward'][t]:>8.3f} {forward_snr[t]:>10.3f} "
                f"{t_eff['forward'][t]:>8.2f} {dt:>8.2f} "
                f"{forward_mean_value[t]:>10.4f} {forward_std_value[t]:>10.4f}"
            )

        for name, title in (
            ("reverse", "Probe 2: reverse-rollout vs true y0"),
            ("self", "Probe 3: self-consistency vs generated x0"),
        ):
            print(f"\n{title}")
            print(f"{'t':>3} {'obs_power':>11} {'ref_power':>11} {'ratio':>8} {'t_eff':>8} {'dt':>8} {'|dt|':>8}")
            for t in range(T - 1, -1, -1):
                dt = t_eff[name][t] - t
                print(
                    f"{t:>3} {power[name][t]:>11.4f} {ref_power[name][t]:>11.4f} "
                    f"{ratio[name][t]:>8.3f} {t_eff[name][t]:>8.2f} "
                    f"{dt:>8.2f} {t_eff_abs_err[name][t]:>8.2f}"
                )

        if save:
            outdir = os.path.join(
                "./results/probe", str(self.dataset_type),
                f"w{self.windows}h1s{self.pred_len}",
            )
            os.makedirs(outdir, exist_ok=True)
            out_path = os.path.join(outdir, f"effective_noise_T{T}_b{cnt}_{tag}.npz")
            np.savez(
                out_path,
                T=T,
                n_batches=cnt,
                correction_strength=correction_strength,
                forward_power=power["forward"],
                forward_ref_power=ref_power["forward"],
                forward_ratio=ratio["forward"],
                forward_snr=forward_snr,
                forward_t_eff=t_eff["forward"],
                forward_t_eff_abs_err=t_eff_abs_err["forward"],
                reverse_power=power["reverse"],
                reverse_ref_power=ref_power["reverse"],
                reverse_ratio=ratio["reverse"],
                reverse_t_eff=t_eff["reverse"],
                reverse_t_eff_abs_err=t_eff_abs_err["reverse"],
                self_power=power["self"],
                self_ref_power=ref_power["self"],
                self_ratio=ratio["self"],
                self_t_eff=t_eff["self"],
                self_t_eff_abs_err=t_eff_abs_err["self"],
            )
            print(f"\nsaved -> {out_path}")

    def noise_state_formula(
        self,
        seed: int = 1,
        n_batches: int = 5,
        save: bool = True,
        ckpt_dir: str = None,
        noise_scale: float = 1.0,
    ):
        """Validate the FORMULA-based noise-state estimator on the forward manifold.

        For each true schedule index t we build the gx-only forward state

            x_fwd = sqrt(abar_t)*y0 + (1-sqrt(abar_t))*f_phi + sqrt((1-abar_t)*gx)*z

        (this is the gx-only marginal; matches p_sample_pe), run the estimator

            v_hat = noise_floor( (x_fwd - f_phi)/sqrt(gx) ),   t_hat = invert(v_hat),

        and report, PER DATASET:
          - calibration curve  v_hat(t)   vs scheduled (1 - abar_t)
          - Spearman(v_hat, t)             monotonicity == is it usable here at all
          - mean |t_hat - t|               per-sample/channel inversion error

        The denoiser is NOT used here -- only f_phi (cond_pred_model) and gx
        (cond_pred_model_g) -- so this works on any trained NsDiff checkpoint and
        isolates the estimator from sampler/model error.
        """
        from src.layer.noise_state_estimator import estimate_noise_floor, invert_to_t

        self.num_worker = 0
        self._setup_run(seed)
        if not self._load_probe_ckpt(ckpt_dir):
            print("[noise_state_formula] train this (dataset, windows, pred_len, T) first.")
            return

        self.cond_pred_model.eval()
        self.cond_pred_model_g.eval()

        test_loader = getattr(self, "test_loader", None) or getattr(self, "test_dataloader", None)
        if test_loader is None:
            print("[noise_state_formula] ERROR: no test loader found.")
            return

        m = self.model
        T = int(m.num_timesteps)
        dev = self.device
        eps = 1e-6
        sqrt_abar = torch.sqrt(m.alphas_cumprod.float().to(dev))   # sqrt(abar_t)  [T]
        betas_bar = m.betas_bar.float().to(dev)                    # 1 - abar_t    [T]

        vhat_store = [[] for _ in range(T)]   # per-t pooled v_hat samples (for calibration)
        t_abs_err_sum = np.zeros(T)
        cnt = np.zeros(T)

        with torch.no_grad():
            for bi, batch in enumerate(test_loader):
                if bi >= n_batches:
                    break
                if len(batch) == 6:
                    bx, by, _ox, _oy, bxm, bym = batch
                else:
                    bx, by, bxm, bym = batch
                bx = bx.float().to(dev)
                by = by.float().to(dev)
                bxm = bxm.float().to(dev)
                bym = bym.float().to(dev)

                bym_in = torch.cat([bxm[:, -self.label_len:, :], bym], dim=1)
                dec_lab = bx[:, -self.label_len:, :]
                dec_pred = torch.zeros(
                    [bx.size(0), self.pred_len, self.dataset.num_features], device=dev
                )
                dec_inp = torch.cat([dec_lab, dec_pred], dim=1)

                y_0_hat, _ = self.cond_pred_model(bx, bxm, dec_inp, bym_in)   # f_phi (B,O,N)
                gx = self.cond_pred_model_g(bx) + eps                        # g_psi(X) variance
                y0 = by[:, -self.pred_len:, :]                               # true future (B,O,N)

                for t in range(T):
                    sa = sqrt_abar[t]
                    mean_t = sa * y0 + (1.0 - sa) * y_0_hat
                    var_t = noise_scale * betas_bar[t] * gx                   # gx-only noise (what-if scaled)
                    x_fwd = mean_t + torch.sqrt(var_t) * torch.randn_like(y0)

                    v_hat = estimate_noise_floor(x_fwd, y_0_hat, gx)         # (B,N)
                    t_hat = invert_to_t(v_hat, betas_bar)                    # raw, vs schedule
                    vhat_store[t].append(v_hat.flatten().detach().cpu())
                    t_abs_err_sum[t] += (t_hat.float() - t).abs().mean().item()
                    cnt[t] += 1

        if cnt.sum() == 0:
            print("[noise_state_formula] no batches processed.")
            return

        v_hat_mean = np.array([torch.cat(s).mean().item() for s in vhat_store])
        t_abs_err = t_abs_err_sum / np.clip(cnt, 1, None)   # raw inversion vs schedule
        sched = betas_bar.cpu().numpy()

        # ---- per-dataset calibration: invert against the v_hat(t) curve, not schedule ----
        # absorbs the constant high-freq SIGNAL contamination; only monotonicity matters.
        cal = torch.tensor(v_hat_mean, dtype=torch.float32)
        cal_mono = torch.cummax(cal, dim=0).values          # enforce non-decreasing curve
        t_cal_err = np.zeros(T)
        for t in range(T):
            samples = torch.cat(vhat_store[t])
            t_hat_cal = invert_to_t(samples, cal_mono)
            t_cal_err[t] = (t_hat_cal.float() - t).abs().mean().item()

        def spearman(a, b):
            ra = np.argsort(np.argsort(a)).astype(float)
            rb = np.argsort(np.argsort(b)).astype(float)
            ra -= ra.mean()
            rb -= rb.mean()
            denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum()) + 1e-12
            return float((ra * rb).sum() / denom)

        rho = spearman(v_hat_mean, np.arange(T))

        print(f"\n==== formula noise-state estimator (gx-only) | {self.dataset_type} ====")
        print(f"batches/t={int(cnt[0])}  T={T}  noise_scale={noise_scale}  "
              f"(samples/t={int(cnt[0])}*B*N)")
        print(f"Spearman(v_hat, t) = {rho:+.4f}   (closer to +1 -> monotone -> usable here)")
        print(f"mean |t_hat - t|:  raw(vs schedule) = {t_abs_err.mean():.2f}   "
              f"calibrated(vs v_hat curve) = {t_cal_err.mean():.2f}   (out of T={T})")
        print(f"{'t':>3} {'sched(1-abar)':>14} {'v_hat':>12} {'|dt|raw':>9} {'|dt|cal':>9}")
        for t in range(T):
            print(f"{t:>3} {sched[t]:>14.5f} {v_hat_mean[t]:>12.5f} "
                  f"{t_abs_err[t]:>9.2f} {t_cal_err[t]:>9.2f}")
        print("\nReading it:")
        print("  Spearman near +1 -> v_hat is monotone in t (the estimator works in principle).")
        print("  gap (v_hat - sched) at small t == high-freq SIGNAL contamination (constant offset).")
        print("  |dt|cal is the number that matters: error AFTER absorbing that offset by calibration.")
        print("  small |dt|cal -> deployable (invert against v_hat curve, not schedule).")
        print("  |dt|cal still large despite high Spearman -> low estimator SNR; need more bands / q_omega.")

        if save:
            outdir = os.path.join(
                "./results/probe", str(self.dataset_type),
                f"w{self.windows}h1s{self.pred_len}",
            )
            os.makedirs(outdir, exist_ok=True)
            out = os.path.join(outdir, f"noise_state_formula_T{T}_ns{noise_scale:g}.npz")
            np.savez(
                out, T=T, sched=sched, v_hat=v_hat_mean,
                t_abs_err=t_abs_err, t_cal_err=t_cal_err,
                spearman=rho, n_batches=int(cnt[0]), noise_scale=noise_scale,
            )
            print(f"\nsaved -> {out}")
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                ts = np.arange(T)
                fig, ax = plt.subplots(1, 2, figsize=(11, 4))
                ax[0].plot(ts, sched, "k--", linewidth=1.5, label="scheduled 1-abar_t")
                ax[0].plot(ts, v_hat_mean, "o-", linewidth=1.4, label="v_hat (estimated)")
                ax[0].set_xlabel("true t (0=clean, T-1=noisy)")
                ax[0].set_ylabel("noise floor")
                ax[0].set_title(f"{self.dataset_type} calibration (rho={rho:+.3f})")
                ax[0].legend()
                ax[0].grid(True, alpha=0.3)
                ax[1].plot(ts, t_abs_err, "o-", linewidth=1.4, color="tab:gray", label="raw (vs schedule)")
                ax[1].plot(ts, t_cal_err, "o-", linewidth=1.4, color="tab:red", label="calibrated (vs v_hat curve)")
                ax[1].set_xlabel("true t")
                ax[1].set_ylabel("|t_hat - t|")
                ax[1].set_title("inversion error: raw vs calibrated")
                ax[1].legend()
                ax[1].grid(True, alpha=0.3)
                fig.tight_layout()
                png = os.path.join(outdir, f"noise_state_formula_T{T}_ns{noise_scale:g}.png")
                fig.savefig(png, dpi=160)
                plt.close(fig)
                print(f"plot  -> {png}")
            except Exception as exc:
                warnings.warn(f"failed to write plot: {exc}")

    def plot_sweep(self):
        """Make overlay plots from saved probe .npz files."""
        outdir = os.path.join(
            "./results/probe", str(self.dataset_type),
            f"w{self.windows}h1s{self.pred_len}",
        )
        if not os.path.isdir(outdir):
            print(f"[plot_sweep] no probe output dir: {outdir}")
            return

        pattern = re.compile(
            r"snr_mismatch_T(?P<T>\d+)_b(?P<b>\d+)_(?P<mode>raw|residual|scale_norm)_(?P<tag>.+)\.npz$"
        )
        runs = []
        for name in os.listdir(outdir):
            match = pattern.match(name)
            if not match:
                continue
            data = np.load(os.path.join(outdir, name), allow_pickle=True)
            runs.append(
                {
                    "path": os.path.join(outdir, name),
                    "T": int(match.group("T")),
                    "b": int(match.group("b")),
                    "mode": match.group("mode"),
                    "tag": match.group("tag"),
                    "ratio": data["ratio"],
                }
            )

        if not runs:
            print(f"[plot_sweep] no saved probe npz files found in: {outdir}")
            return

        print("\n==== Saved probe result summary ====")
        print(f"source: {outdir}")
        print(
            f"{'tag':>10} {'mode':>10} {'T':>5} {'batches':>7} "
            f"{'mean_ratio':>12} {'median':>10} {'max':>10} {'max|log|':>10}"
        )
        for r in sorted(runs, key=lambda x: (x["tag"], x["mode"], x["T"], x["b"])):
            ratio = np.asarray(r["ratio"], dtype=float)
            log_ratio = np.log(np.clip(ratio, 1e-12, None))
            print(
                f"{r['tag']:>10} {r['mode']:>10} {r['T']:>5} {r['b']:>7} "
                f"{np.mean(ratio):>12.3f} {np.median(ratio):>10.3f} "
                f"{np.max(ratio):>10.3f} {np.max(np.abs(log_ratio)):>10.3f}"
            )

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:
            warnings.warn(f"failed to import matplotlib for sweep plots: {exc}")
            return

        def finish(fig, path):
            fig.tight_layout()
            fig.savefig(path, dpi=160)
            plt.close(fig)
            print(f"plot  -> {path}")

        tags = sorted({r["tag"] for r in runs})
        for tag in tags:
            tag_runs = [r for r in runs if r["tag"] == tag]

            for T in sorted({r["T"] for r in tag_runs}):
                for mode in sorted({r["mode"] for r in tag_runs}):
                    group = sorted(
                        [r for r in tag_runs if r["T"] == T and r["mode"] == mode],
                        key=lambda r: r["b"],
                    )
                    if len(group) < 2:
                        continue
                    print(f"\n[batch stability] tag={tag} mode={mode} T={T}")
                    base = group[0]["ratio"]
                    for r in group:
                        ratio = np.asarray(r["ratio"], dtype=float)
                        if len(ratio) == len(base):
                            delta = float(np.mean(np.abs(ratio - base)))
                            print(
                                f"  batches={r['b']:>2}: mean={np.mean(ratio):.3f}, "
                                f"median={np.median(ratio):.3f}, max={np.max(ratio):.3f}, "
                                f"mean_abs_delta_vs_b{group[0]['b']}={delta:.3f}"
                            )
                        else:
                            print(
                                f"  batches={r['b']:>2}: mean={np.mean(ratio):.3f}, "
                                f"median={np.median(ratio):.3f}, max={np.max(ratio):.3f}"
                            )
                    fig, ax = plt.subplots(figsize=(8, 4.5))
                    for r in group:
                        x = np.arange(len(r["ratio"]))
                        ax.plot(x, r["ratio"], marker="o", linewidth=1.4, label=f"b={r['b']}")
                    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
                    ax.set_title(f"{self.dataset_type} ratio stability | T={T}, mode={mode}, {tag}")
                    ax.set_xlabel("schedule t (0=clean, T-1=noisy)")
                    ax.set_ylabel("ratio")
                    ax.grid(True, alpha=0.3)
                    ax.legend()
                    finish(fig, os.path.join(outdir, f"sweep_batches_T{T}_{mode}_{tag}.png"))

            for b in sorted({r["b"] for r in tag_runs}):
                for mode in sorted({r["mode"] for r in tag_runs}):
                    group = sorted(
                        [r for r in tag_runs if r["b"] == b and r["mode"] == mode],
                        key=lambda r: r["T"],
                    )
                    if len(group) < 2:
                        continue
                    print(f"\n[T comparison] tag={tag} mode={mode} batches={b}")
                    for r in group:
                        ratio = np.asarray(r["ratio"], dtype=float)
                        clean_end = ratio[: max(1, len(ratio) // 4)]
                        noisy_end = ratio[-max(1, len(ratio) // 4):]
                        print(
                            f"  T={r['T']:>3}: mean={np.mean(ratio):.3f}, "
                            f"median={np.median(ratio):.3f}, max={np.max(ratio):.3f}, "
                            f"clean_q_mean={np.mean(clean_end):.3f}, noisy_q_mean={np.mean(noisy_end):.3f}"
                        )
                    fig, ax = plt.subplots(figsize=(8, 4.5))
                    for r in group:
                        x = np.linspace(0.0, 1.0, len(r["ratio"]))
                        ax.plot(x, r["ratio"], marker="o", linewidth=1.4, label=f"T={r['T']}")
                    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
                    ax.set_title(f"{self.dataset_type} T comparison | batches={b}, mode={mode}, {tag}")
                    ax.set_xlabel("normalized schedule position (0=clean, 1=noisy)")
                    ax.set_ylabel("ratio")
                    ax.grid(True, alpha=0.3)
                    ax.legend()
                    finish(fig, os.path.join(outdir, f"sweep_T_b{b}_{mode}_{tag}.png"))


if __name__ == "__main__":
    import multiprocessing as multiprocessing
    multiprocessing.freeze_support()
    fire.Fire(NsDiffProbe)
