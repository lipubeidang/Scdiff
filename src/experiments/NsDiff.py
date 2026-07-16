from dataclasses import dataclass, field
import sys
from typing import List, Dict
import os
import wandb
import torch
import torch.nn.functional as F
from dataclasses import dataclass, asdict, field
from torch_timeseries.nn.embedding import freq_map
from src.models.NsDiff import NsDiff
import src.layer.mu_backbone as ns_Transformer
import argparse
import src.layer.g_backbone as G
from src.experiments.prob_forecast import ProbForecastExp
from torchmetrics import MeanAbsoluteError, MeanSquaredError, MetricCollection
from torch.optim import *
from tqdm import tqdm
from torch_timeseries.utils.model_stats import count_parameters
from torch_timeseries.utils.reproduce import reproducible
import time
# import multiprocessing
import torch.multiprocessing as mp
from torch_timeseries.utils.parse_type import parse_type

from torch_timeseries.utils.early_stop import EarlyStopping
from src.layer.nsdiff_utils import q_sample, p_sample_loop, p_sample_loop_pe, cal_sigma12, cal_sigma_tilde, cal_forward_noise, extract
from src.layer.terminal_adapter import TerminalAdapter, PriorTerminalBridge, MeanCorrector
from src.layer.msm import MSMConfig, compute_msm_loss, perturb_x_t as msm_perturb_x_t
import yaml
import numpy as np
import torch.distributed as dist
import torch
from tqdm import tqdm
import concurrent.futures
from types import SimpleNamespace
from src.utils.sigma import wv_sigma, wv_sigma_trailing
def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace


EPS= 10e-8
class NSDiffEarlyStopping(EarlyStopping):
    def save_checkpoint(self, val_loss, model):
        """Saves model when validation loss decrease."""
        if self.verbose:
            self.trace_func(
                f"Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ..."
            )
        torch.save(model['model'].state_dict(), os.path.join(self.path, 'model.pth'))
        torch.save(model['cond_pred_model'].state_dict(),os.path.join(self.path, 'cond_pred_model.pth'))
        torch.save(model['cond_pred_model_g'].state_dict(),os.path.join(self.path, 'cond_pred_model_g.pth'))
        if model.get('terminal_adapter') is not None:
            torch.save(model['terminal_adapter'].state_dict(), os.path.join(self.path, 'terminal_adapter.pth'))
        if model.get('prior_terminal_bridge') is not None:
            torch.save(model['prior_terminal_bridge'].state_dict(), os.path.join(self.path, 'prior_terminal_bridge.pth'))
        if model.get('mean_corrector') is not None:
            torch.save(model['mean_corrector'].state_dict(), os.path.join(self.path, 'mean_corrector.pth'))
        self.val_loss_min = val_loss
        
        
        
def log_normal(x, mu, var):
    """Logarithm of normal distribution with mean=mu and variance=var
       log(x|μ, σ^2) = loss = -0.5 * Σ log(2π) + log(σ^2) + ((x - μ)/σ)^2

    Args:
       x: (array) corresponding array containing the input
       mu: (array) corresponding array containing the mean
       var: (array) corresponding array containing the variance

    Returns:
       output: (array/float) depending on average parameters the result will be the mean
                            of all the sample losses or an array with the losses per sample
    """
    eps = 1e-8
    if eps > 0.0:
        var = var + eps
    # return -0.5 * torch.sum(
    #     np.log(2.0 * np.pi) + torch.log(var) + torch.pow(x - mu, 2) / var)
    return 0.5 * torch.mean(
        np.log(2.0 * np.pi) + torch.log(var) + torch.pow(x - mu, 2) / var)



@dataclass
class NsDiffParameters:
    num_samples : int = 100
    beta_start: float =  0.0001
    beta_end: float =  0.01
    # beta_schedule: "linear" (original; with T=20 abar_T~=0.90, forward stops far
    #   from the prior) | "cosine" (abar_T~=0: forward terminal matches the prior
    #   N(f_x, gx) in BOTH mean and variance; fixes prior mismatch + widens the
    #   noise axis so noise-state estimation has signal). Default keeps baseline.
    beta_schedule: str = "linear"
    d_model: int =  512
    n_heads: int =  8
    e_layers: int =  2
    d_layers: int =  1
    d_ff: int =  1024
    diffusion_steps :int = 20 # 20
    moving_avg: int =  25
    factor: int =  3
    distil: bool =  True
    dropout: float =  0.05
    activation: str = 'gelu'
    k_z: float =  1e-2
    k_cond: int =  1
    d_z: int =  8
    CART_input_x_embed_dim : int= 32
    p_hidden_layers : int = 2
    rolling_length : int = 96
    load_pretrain : bool = False

    # --- MSM (Marginal Score Matching) auxiliary loss; OFF by default ---
    # L_total = L_DSM + msm_weight * L_MSM. With use_msm=False / msm_weight=0.0
    # the training is bit-identical to the original NsDiff. See src/layer/msm.py.
    use_msm : bool = False
    msm_weight : float = 0.0         # coefficient of L_MSM; try 0.05 / 0.1 / 0.2 / 0.5
    msm_mode : str = "prior_sample"  # only 'prior_sample' implemented
    msm_detach_prior : bool = True   # detach f_phi/g_psi so MSM trains only the denoiser
    msm_min_var : float = 1e-5       # variance floor for numerical stability

    # --- training control ---
    # no_resume=True  -> ALWAYS train from scratch, never load an existing checkpoint.
    #   Use this while iterating on code: the run folder is keyed by hyperparameters,
    #   NOT by source code, so a code-only change would otherwise silently resume the
    #   old (pre-change) weights and skip training. False = original resume behavior.
    no_resume : bool = False

    # --- ablation: dual-variance design (Sigma_Y0 + g(x)) -------------------
    # use_sigma_y0=True  -> original NsDiff: forward/posterior/sampling blend the
    #   true rolling variance Sigma_Y0 (data end) with g(x) (prior end).
    # use_sigma_y0=False -> drop Sigma_Y0 from the diffusion math and use g(x) as
    #   the SOLE variance. forward_noise collapses to betas_bar*gx, and sampling
    #   switches to the *_pe path (sigma_y0_hat := g(x), no quadratic solve).
    #   loss2 still supervises g(x) with the rolling variance so g(x) stays
    #   meaningful; only its role inside the diffusion process is removed.
    use_sigma_y0 : bool = True

    # --- minimal local-variance refinement ---------------------------------
    # Keep the complete NsDiff process, but replace g_x(h,c) by a bounded
    # blend with its short temporal neighborhood.  With strength=0 this is
    # exactly NsDiff; the selected small setting changes variance by <=5%.
    use_local_variance_refinement : bool = False
    local_variance_strength : float = 0.10
    local_variance_kernel : int = 3
    local_variance_max_change : float = 0.05

    # --- history-anchored signal/noise-decoupled bridge --------------------
    # Unlike NsDiff, retained signal kappa_t and marginal noise nu_t are
    # independently scheduled.  The terminal mean is a boundary-continuous
    # history tilt of f_phi(H), and the terminal variance is nu_T*g_psi(H).
    forward_process : str = "nsdiff"  # nsdiff | history_decoupled
    hdb_kappa_terminal : float = 0.35
    hdb_variance_terminal : float = 0.80
    hdb_signal_power : float = 1.5
    hdb_variance_power : float = 1.0
    hdb_history_strength : float = 0.15
    hdb_history_decay : float = 48.0
    hdb_seasonal_strength : float = 0.0
    hdb_seasonal_period : int = 24
    # The new linear-Gaussian process has an exact reverse posterior variance.
    # "analytic" uses it directly; "learned" retains the legacy NsDiff head
    # as an ablation.
    hdb_reverse_variance_mode : str = "analytic"

    # --- noise-state-conditioned sampling (Time-Shift style, gx-only path) ----
    # use_ns_correction=False -> baseline: denoiser sees the fixed nominal step t.
    # use_ns_correction=True  -> at each reverse step, estimate the effective noise
    #   state t_hat from the current iterate (gx-whitened high-freq floor + a 1-D
    #   calibration curve) and condition the denoiser on t_hat instead of t. Only
    #   the network's timestep input changes; schedule coefficients stay at t.
    #   Inference-only, no retraining. Currently wired for the gx-only path
    #   (use_sigma_y0=False); ignored with a warning if use_sigma_y0=True.
    # ns_clamp: <0 -> use t_hat as-is; >=0 -> restrict |t_hat - t| <= ns_clamp
    #   (small-shift safety when the estimator is noisy).
    # ns_continuous: True -> t_hat enters the denoiser as a REAL-VALUED noise state
    #   (linear interpolation between neighboring timestep embeddings) instead of
    #   being rounded to one of T discrete steps. No retraining needed; ablation
    #   knob for discrete-vs-continuous conditioning.
    use_ns_correction : bool = False
    ns_clamp : int = -1
    ns_continuous : bool = True

    # --- terminal adapter ----------------------------------------------------
    # int flag: 0 keeps the original NsDiff path; 1 enables a separate terminal
    # start adapter trained with detached f/g/denoiser inputs.
    use_terminal_adapter : int = 0

    # --- inference-only terminal start scale --------------------------------
    # p(y_T) start becomes f(x) + terminal_start_scale * sqrt(g(x)) * z.
    # 1.0 keeps the original NsDiff prior. A negative value uses the training
    # terminal noise scale sqrt(1 - alpha_bar_T), e.g. about 0.31 for linear T=20.
    terminal_start_scale : float = 1.0

    # --- prior-anchored bridge auxiliary loss -------------------------------
    # Train the denoiser on states sampled from the inference prior
    # f(x)+sqrt(g(x))*z, with a timestep-dependent target between that prior
    # state and the true future. This teaches the missing first stage:
    # f(x)-region -> y-region. Inference is unchanged.
    use_prior_bridge : bool = False
    # "interp"         : V1, denoiser sees prior states and reconstructs an interpolation toward Y.
    # "terminal"       : V2, separate bridge network maps prior endpoint to finite training terminal.
    # "virtual"        : V3, denoiser uses an extra virtual step t=T to map prior endpoint to x_T.
    # "distributional" : V4, separate bridge maps prior samples to the x_T terminal distribution.
    prior_bridge_mode : str = "interp"
    prior_bridge_weight : float = 0.0
    prior_bridge_min_eta : float = 0.2
    prior_bridge_samples : int = 4
    prior_bridge_detach_prior : bool = True

    # --- diagnostic: oracle prior quality sweep ----------------------------
    # Diagnostic only, not a valid forecasting setting. Replace part of the
    # learned prior with ground-truth future statistics to test whether weak
    # f(x)/g(x) is the bottleneck when the forward process reaches the prior.
    # oracle_prior: "none" | "mean" | "var" | "both"
    # oracle_prior_mix: 0.0 keeps learned prior, 1.0 uses the selected oracle part.
    oracle_prior : str = "none"
    oracle_prior_mix : float = 1.0

    # --- prior mean correction ---------------------------------------------
    # Non-oracle experiment: use f_corr(x)=f(x)+delta(x) as the terminal prior
    # mean while keeping g(x) unchanged. The residual module is zero-initialized,
    # so enabling it starts from the original f(x) prior.
    use_mean_correction : int = 0
    mean_correction_weight : float = 1.0
    mean_correction_hidden : int = 64
    mean_correction_max_scale : float = 1.0

    # --- inference-only structured posterior corrector ---------------------
    # Corrects each late reverse step x_t -> x_{t-1} by adding only the
    # low-frequency part of f(x)-x_{t-1}. This targets accumulated drift while
    # preserving high-frequency stochastic detail. weight=0 keeps baseline.
    use_lowfreq_corrector : int = 0
    lowfreq_corrector_weight : float = 0.15
    lowfreq_corrector_kernel : int = 25
    lowfreq_corrector_start_ratio : float = 0.35
    lowfreq_corrector_anchor : str = "prior"

    # --- inference-only patch-wise temporal noise-state calibration ---------
    # Keeps the nominal discrete timestep t unchanged. During late reverse
    # steps, estimate patch-wise high-frequency noise-state mismatch and use it
    # to continuously scale eps_theta within a small bounded range.
    use_patch_nsc : int = 0
    patch_nsc_gain : float = 0.1
    patch_nsc_max_scale : float = 0.2
    patch_nsc_patch_len : int = 24
    patch_nsc_highpass_kernel : int = 9
    patch_nsc_start_ratio : float = 0.5
    patch_nsc_ref_draws : int = 4

    # --- strict SSSC: spectral-shape SNR correction -------------------------
    # Inference-only correction of the gx-only reverse kernel. F identifies
    # frequency-band state mismatch, T controls when it is corrected, and V
    # constrains the fresh reverse innovation against the analytic kernel.
    use_patch_stc : int = 0
    patch_stc_mode : str = "both"  # "spectral" | "mean" | "both"
    patch_stc_strategy : str = "differential"
    patch_stc_differential_reference : str = "forward"
    patch_stc_band_layout : str = "log"
    patch_stc_patch_len : int = 24
    patch_stc_n_bands : int = 3
    patch_stc_spectral_strength : float = 0.5
    patch_stc_high_frequency_ratio : float = 0.25
    patch_stc_mean_strength : float = 0.0
    patch_stc_gamma_min : float = 0.5
    patch_stc_gamma_max : float = 2.0
    patch_stc_time_min : float = 0.0
    patch_stc_time_max : float = 1.0
    patch_stc_time_power : float = 1.0
    patch_stc_time_adaptive : bool = True
    patch_stc_time_normalize : bool = False
    patch_stc_var_beta : float = 0.5
    patch_stc_var_min : float = 0.2
    patch_stc_variance_adaptive : bool = True
    patch_stc_variance_normalize : bool = True
    patch_stc_snr_trigger_mode : str = "snr_once"
    patch_stc_snr_pool : str = "trajectory"
    patch_stc_snr_bias_threshold : float = 0.2
    patch_stc_snr_bias_scale : float = 5.0
    patch_stc_snr_trigger_sidedness : str = "two_sided"
    patch_stc_snr_route_mode : str = "legacy"
    patch_stc_snr_route_max_gain : float = 1.0
    patch_stc_snr_route_min_coherence : float = 0.0
    patch_stc_snr_route_coherence_power : float = 0.0
    patch_stc_var_ratio_cap : float = 0.0
    patch_stc_mean_max_ratio : float = 0.5
    patch_stc_energy_norm : str = "weighted_bin"
    patch_stc_center_mode : str = "none"
    patch_stc_preserve_dc : bool = True
    patch_stc_preserve_residual_energy : bool = True
    patch_stc_gamma_pool : str = "group_patch"
    patch_stc_gamma_log_deadband : float = 0.1
    patch_stc_gamma_confidence_prior : float = 32.0
    patch_stc_gamma_confidence_z : float = 1.0
    patch_stc_output_spread_rho : float = 1.0
    patch_stc_output_anchor_lambda : float = 0.0
    patch_stc_distributional_anchor_lambda : float = 0.0
    patch_stc_output_calibration_path : str = ""

    # --- forward-consistency projection with low-frequency anchor ----------
    # Inference-only correction for train/inference noise-state mismatch.
    # Keeps the nominal discrete t fixed, but moves eps_theta toward the
    # effective noise implied by the current x_t and a smooth x0 estimate.
    use_fcp_lf : int = 0
    fcp_lf_patch_len : int = 48
    fcp_lf_lowpass_kernel : int = 25
    fcp_lf_strength : float = 0.1
    fcp_lf_time_power : float = 1.0
    fcp_lf_clip_ratio : float = 0.5
    fcp_lf_gate_tau : float = 0.2
    fcp_lf_gate_k : float = 8.0

    # --- patch-wise adjacent-step noise-code consistency -------------------
    use_ncc : int = 0
    ncc_patch_len : int = 48
    ncc_strength : float = 0.1
    ncc_start_ratio : float = 0.75
    ncc_time_power : float = 1.0
    ncc_lowpass_kernel : int = 25
    ncc_clip_ratio : float = 0.5
    ncc_gate_tau : float = 0.1
    ncc_gate_k : float = 8.0

    # --- patch-wise effective-noise amplitude rescale ----------------------
    use_eps_amp : int = 0
    eps_amp_patch_len : int = 48
    eps_amp_lowpass_kernel : int = 25
    eps_amp_strength : float = 0.5
    eps_amp_start_ratio : float = 1.0
    eps_amp_time_power : float = 1.0
    eps_amp_scale_min : float = 0.5
    eps_amp_scale_max : float = 1.5
    eps_amp_gate_tau : float = 0.05
    eps_amp_gate_k : float = 8.0

    output_recenter_strength : float = 0.0
    output_recenter_kernel : int = 25
    output_recenter_max_ratio : float = 0.5
    use_ensemble_spread_calibration : int = 0
    ensemble_spread_rho : float = 1.2
    ensemble_anchor_lambda : float = 0.0

    # --- inference-only temporal epsilon correction -----------------------
    # Correct eps_theta before x0 reparameterization using time-series
    # structure in x0 space: boundary continuity from history and low-frequency
    # prior trend. This targets A_t * (x0_hat - x0), not the noise residual term.
    use_temporal_eps_correction : int = 0
    temporal_eps_strength : float = 0.2
    temporal_eps_start_ratio : float = 1.0
    temporal_eps_lowpass_kernel : int = 25
    temporal_eps_boundary_weight : float = 0.5
    temporal_eps_prior_weight : float = 0.5
    temporal_eps_raw_weight : float = 1.0
    temporal_eps_highfreq_weight : float = 0.25
    temporal_eps_smooth_weight : float = 0.0
    temporal_eps_hf_scale_min : float = 0.5
    temporal_eps_hf_scale_max : float = 1.5
    temporal_eps_time_power : float = 1.0
    temporal_eps_time_mode : str = "late"
    temporal_eps_correction_mode : str = "legacy"
    temporal_eps_clip_ratio : float = 0.5
    temporal_eps_gate_tau : float = 0.1
    temporal_eps_gate_k : float = 8.0
    temporal_eps_xt_gate_tau : float = 1.0
    temporal_eps_xt_gate_k : float = 4.0

    # --- inference-only marginal consistency projection --------------------
    # Project each gx-only reverse state toward q(x_{t-1}|x0_reparam), where
    # x0_reparam is the model's own clean-state estimate at that step.
    use_marginal_consistency : int = 0
    marginal_consistency_strength : float = 0.0
    marginal_consistency_ensemble_strength : float = 0.0
    marginal_consistency_ensemble_mode : str = "ensemble"
    marginal_consistency_norm : str = "channel"
    marginal_consistency_start_ratio : float = 1.0
    marginal_consistency_x0_smooth : float = 0.0
    marginal_consistency_time_power : float = 0.0
    marginal_consistency_final_x0_smooth : float = 0.0
    marginal_consistency_struct_lowpass_strength : float = 0.0
    marginal_consistency_struct_lowpass_kernel : int = 25
    marginal_consistency_struct_acf_strength : float = 0.0
    marginal_consistency_struct_acf_lag : int = 1
    marginal_consistency_error_subspace_strength : float = 0.0
    marginal_consistency_error_subspace_topk : int = 0
    marginal_consistency_error_subspace_time_gate : int = 1

    # --- rollout-conditioned clean-state rectifier (RCLR-v1) --------------
    # The adapter itself is trained/loaded by the dedicated rollout script and
    # attached as ``self.rclr_v1_adapter``.  The base NsDiff remains frozen.
    use_rclr_v1 : int = 0
    rclr_v1_strength : float = 0.5
    rclr_v1_time_power : float = 1.0
    rclr_v1_time_floor : float = 0.0
    rclr_v1_mc_strength : float = 0.5
    # Empty string means all steps; otherwise comma-separated diffusion indices.
    rclr_v1_active_steps : str = ""

    # --- differentiable-rollout CRPS epsilon adapter -----------------------
    use_rollout_crps_adapter : int = 0
    rollout_crps_adapter_strength : float = 1.0
    rollout_crps_active_steps : str = "0,1,2"
    rollout_crps_mc_strength : float = 0.5

    # --- paired train-state response alignment -----------------------------
    # The frozen base denoiser is retained.  A separately trained adapter
    # corrects the x0 response on free-running states toward the response the
    # same denoiser produces on correctly distributed training states.
    use_exposure_response_alignment : int = 0
    exposure_response_strength : float = 1.0
    exposure_response_active_steps : str = ""
    exposure_response_center_only : int = 0
    exposure_response_center_blend : float = 0.0
    # Optional sparse history/prior center intervention inside the NSR chain.
    exposure_response_context_anchor_steps : str = ""
    exposure_response_context_anchor_weight_last : float = 0.0
    exposure_response_context_anchor_weight_prior : float = 0.0
    exposure_response_context_anchor_strength : float = 0.0

    # --- continuous effective-noise-time alignment -------------------------
    use_continuous_time_alignment : int = 0
    continuous_time_alignment_mode : str = "two_pass"  # two_pass | estimator
    continuous_time_alignment_strength : float = 1.0
    continuous_time_alignment_max_shift : float = 4.0

    # Same sampler as marginal_consistency, named by intent: align the whole
    # X_T -> ... -> X_0 denoising trajectory to the training forward states.
    use_trajectory_alignment : int = 0
    trajectory_alignment_strength : float = 0.5
    trajectory_alignment_norm : str = "channel"
    trajectory_alignment_start_ratio : float = 1.0
    trajectory_alignment_x0_smooth : float = 0.0
    trajectory_alignment_time_power : float = 0.0
    trajectory_alignment_final_x0_smooth : float = 0.0

@dataclass
class NsDiffForecast(ProbForecastExp, NsDiffParameters):
    model_type: str = "NsDiff4"

    def _accumulate_patch_stc_runtime(self):
        """Accumulate label-free event statistics from the latest trajectory."""

        state = getattr(self.model, "_last_patch_stc_trigger_state", None)
        if not state or "used" not in state:
            return
        used = state["used"].detach().to(device="cpu", dtype=torch.bool)
        if used.ndim != 2:
            return
        steps = state.get("step", torch.full_like(used, -1, dtype=torch.long))
        scores = state.get("score", torch.zeros_like(used, dtype=torch.float32))
        post_scores = state.get(
            "post_score", torch.zeros_like(used, dtype=torch.float32)
        )
        after_scores = state.get(
            "after_score", torch.zeros_like(used, dtype=torch.float32)
        )
        variance_scores = state.get(
            "variance_score", torch.zeros_like(used, dtype=torch.float32)
        )
        variance_after_scores = state.get(
            "variance_after_score", torch.zeros_like(used, dtype=torch.float32)
        )
        directions = state.get(
            "direction", torch.zeros_like(used, dtype=torch.float32)
        )
        gates = state.get("gate", torch.zeros_like(used, dtype=torch.float32))
        steps = steps.detach().to(device="cpu", dtype=torch.float64)
        scores = scores.detach().to(device="cpu", dtype=torch.float64)
        post_scores = post_scores.detach().to(device="cpu", dtype=torch.float64)
        after_scores = after_scores.detach().to(device="cpu", dtype=torch.float64)
        variance_scores = variance_scores.detach().to(
            device="cpu", dtype=torch.float64
        )
        variance_after_scores = variance_after_scores.detach().to(
            device="cpu", dtype=torch.float64
        )
        directions = directions.detach().to(device="cpu", dtype=torch.float64)
        gates = gates.detach().to(device="cpu", dtype=torch.float64)
        snr_pool = str(self.patch_stc_snr_pool).strip().lower()
        group_size = (
            int(self.diffusion_config.testing.n_z_samples)
            if snr_pool == "case"
            else 1
        )
        if group_size < 1 or used.shape[0] % group_size != 0:
            raise RuntimeError(
                "patch SSSC trigger-state batch is incompatible with its "
                f"pooling group: rows={used.shape[0]}, group_size={group_size}"
            )
        decision_case_count = int(used.shape[0] // group_size)
        if not hasattr(self, "_patch_stc_runtime_accumulator"):
            bands = used.shape[1]
            self._patch_stc_runtime_accumulator = {
                "snr_pool": snr_pool,
                "group_size": group_size,
                "decision_case_count": 0,
                "trajectory_count": 0,
                "used_sum": torch.zeros(bands, dtype=torch.float64),
                "step_sum": torch.zeros(bands, dtype=torch.float64),
                "score_sum": torch.zeros(bands, dtype=torch.float64),
                "post_score_sum": torch.zeros(bands, dtype=torch.float64),
                "after_score_sum": torch.zeros(bands, dtype=torch.float64),
                "variance_score_sum": torch.zeros(bands, dtype=torch.float64),
                "variance_after_score_sum": torch.zeros(
                    bands, dtype=torch.float64
                ),
                "expand_sum": torch.zeros(bands, dtype=torch.float64),
                "contract_sum": torch.zeros(bands, dtype=torch.float64),
                "gate_sum": torch.zeros(bands, dtype=torch.float64),
            }
        accumulator = self._patch_stc_runtime_accumulator
        if accumulator["used_sum"].numel() != used.shape[1]:
            raise RuntimeError("patch SSSC band count changed during one evaluation")
        if (
            accumulator["snr_pool"] != snr_pool
            or int(accumulator["group_size"]) != group_size
        ):
            raise RuntimeError("patch SSSC pooling mode changed during one evaluation")
        used_float = used.to(torch.float64)
        accumulator["decision_case_count"] += decision_case_count
        accumulator["trajectory_count"] += int(used.shape[0])
        accumulator["used_sum"] += used_float.sum(dim=0)
        accumulator["step_sum"] += (steps * used_float).sum(dim=0)
        accumulator["score_sum"] += (scores * used_float).sum(dim=0)
        accumulator["post_score_sum"] += (
            post_scores * used_float
        ).sum(dim=0)
        accumulator["after_score_sum"] += (
            after_scores * used_float
        ).sum(dim=0)
        accumulator["variance_score_sum"] += (
            variance_scores * used_float
        ).sum(dim=0)
        accumulator["variance_after_score_sum"] += (
            variance_after_scores * used_float
        ).sum(dim=0)
        accumulator["expand_sum"] += (
            (directions > 0.0) & used
        ).to(torch.float64).sum(dim=0)
        accumulator["contract_sum"] += (
            (directions < 0.0) & used
        ).to(torch.float64).sum(dim=0)
        accumulator["gate_sum"] += (gates * used_float).sum(dim=0)

    def patch_stc_runtime_summary(self):
        accumulator = getattr(self, "_patch_stc_runtime_accumulator", None)
        if not accumulator:
            return None
        used = accumulator["used_sum"]
        safe_used = used.clamp_min(1.0)
        trajectory_count = max(int(accumulator["trajectory_count"]), 1)
        return {
            "snr_pool": str(accumulator["snr_pool"]),
            "group_size": int(accumulator["group_size"]),
            "decision_case_count": int(accumulator["decision_case_count"]),
            "trajectory_count": int(accumulator["trajectory_count"]),
            "trigger_rate_per_band": (used / trajectory_count).tolist(),
            "mean_trigger_step_per_band": (
                accumulator["step_sum"] / safe_used
            ).tolist(),
            "mean_signed_score_at_trigger_per_band": (
                accumulator["score_sum"] / safe_used
            ).tolist(),
            "mean_post_score_at_trigger_per_band": (
                accumulator["post_score_sum"] / safe_used
            ).tolist(),
            "mean_after_score_at_trigger_per_band": (
                accumulator["after_score_sum"] / safe_used
            ).tolist(),
            "mean_variance_score_at_trigger_per_band": (
                accumulator["variance_score_sum"] / safe_used
            ).tolist(),
            "mean_variance_after_score_at_trigger_per_band": (
                accumulator["variance_after_score_sum"] / safe_used
            ).tolist(),
            "expand_fraction_per_band": (
                accumulator["expand_sum"] / safe_used
            ).tolist(),
            "contract_fraction_per_band": (
                accumulator["contract_sum"] / safe_used
            ).tolist(),
            "mean_event_gate_per_band": (
                accumulator["gate_sum"] / safe_used
            ).tolist(),
        }

    def _init_model(self):
        snr_pool = str(self.patch_stc_snr_pool).strip().lower()
        if snr_pool not in {"trajectory", "case"}:
            raise ValueError(
                "patch_stc_snr_pool must be 'trajectory' or 'case', got "
                f"{self.patch_stc_snr_pool!r}"
            )
        self.patch_stc_snr_pool = snr_pool
        calibration_path = str(self.patch_stc_output_calibration_path).strip()
        if calibration_path and int(self.use_patch_stc) != 1:
            raise ValueError(
                "patch_stc_output_calibration_path requires use_patch_stc=1"
            )
        self._patch_stc_output_calibration = None
        if calibration_path:
            from src.layer.sssc_calibration import load_sssc_calibration

            self._patch_stc_output_calibration = load_sssc_calibration(
                calibration_path
            )
        if int(self.use_patch_stc) == 1:
            if bool(self.use_sigma_y0):
                raise ValueError(
                    "use_patch_stc=1 requires use_sigma_y0=False; refusing a "
                    "partially active SSSC path"
                )
            conflicting_flags = (
                "use_ns_correction",
                "use_fcp_lf",
                "use_ncc",
                "use_eps_amp",
                "use_patch_nsc",
                "use_continuous_time_alignment",
                "use_rollout_crps_adapter",
                "use_rclr_v1",
                "use_exposure_response_alignment",
                "use_marginal_consistency",
                "use_trajectory_alignment",
                "use_lowfreq_corrector",
                "use_temporal_eps_correction",
            )
            enabled_conflicts = [
                name for name in conflicting_flags
                if bool(getattr(self, name, 0))
            ]
            if enabled_conflicts:
                raise ValueError(
                    "SSSC owns the reverse-kernel branch and cannot be combined "
                    "silently with: " + ", ".join(enabled_conflicts)
                )
        self.label_len = self.windows // 2
        args_dict = {
            "seq_len": self.windows,
            "device": self.device,
            "pred_len": self.pred_len,
            "label_len": self.label_len,
            "features" : 'M',
            "beta_start": self.beta_start,
            "beta_end": self.beta_end,
            "enc_in" : self.dataset.num_features,
            "dec_in" : self.dataset.num_features,
            "c_out" : self.dataset.num_features,
            "d_model" : self.d_model,
            "n_heads" : self.n_heads,
            "e_layers" : self.e_layers,
            "d_layers" : self.d_layers,
            "d_ff" : self.d_ff,
            "moving_avg" : self.moving_avg,
            "timesteps" : self.diffusion_steps,
            "factor" : self.factor,
            "distil" : self.distil,
            "beta_schedule": self.beta_schedule,
            "embed" : 'timeF',
            "dropout" :self.dropout,
            "activation" :self.activation,
            "output_attention" : False,
            "do_predict" :True,
            "k_z" :self.k_z,
            "k_cond" :self.k_cond,
            "p_hidden_dims" : [64, 64],
            "freq" :self.dataset.freq,
            "CART_input_x_embed_dim" : self.CART_input_x_embed_dim,
            "p_hidden_layers" : self.p_hidden_layers,
            "d_z" :self.d_z,
            "diffusion_config_dir" : "./configs/nsdiff.yml",
        }

        with open("./configs/nsdiff.yml", "r") as f:
            config = yaml.unsafe_load(f)
            self.diffusion_config = dict2namespace(config)


        self.args = SimpleNamespace(**args_dict)
        
        self.model = NsDiff(self.args, self.device).to(self.device)
        process_name = str(self.forward_process).strip().lower()
        if process_name in {"history_decoupled", "hdb", "decoupled"}:
            if bool(self.use_sigma_y0):
                raise ValueError(
                    "history_decoupled currently requires use_sigma_y0=False"
                )
            from src.layer.history_decoupled_bridge import (
                attach_decoupled_bridge_schedule,
            )
            schedule = attach_decoupled_bridge_schedule(
                self.model,
                kappa_terminal=float(self.hdb_kappa_terminal),
                variance_terminal=float(self.hdb_variance_terminal),
                signal_power=float(self.hdb_signal_power),
                variance_power=float(self.hdb_variance_power),
            )
            self.forward_process = "history_decoupled"
            reverse_variance_mode = str(
                self.hdb_reverse_variance_mode
            ).strip().lower()
            if reverse_variance_mode not in {"analytic", "learned"}:
                raise ValueError(
                    "hdb_reverse_variance_mode must be 'analytic' or 'learned'"
                )
            self.hdb_reverse_variance_mode = reverse_variance_mode
            self.model.bridge_reverse_variance_mode = reverse_variance_mode
            self._terminal_start_scale_value = float(
                schedule.marginal_variance[-1].sqrt().detach().cpu()
            )
            print(
                "[history_decoupled] enabled: "
                f"kappa_T={float(schedule.kappa[-1]):.4f}, "
                f"nu_T={float(schedule.marginal_variance[-1]):.4f}, "
                f"reverse_variance={reverse_variance_mode}, "
                f"history_strength={self.hdb_history_strength}, "
                f"history_decay={self.hdb_history_decay}, "
                f"seasonal_strength={self.hdb_seasonal_strength}, "
                f"seasonal_period={self.hdb_seasonal_period}"
            )
        elif process_name == "nsdiff":
            self.forward_process = "nsdiff"
            if float(self.terminal_start_scale) < 0:
                self._terminal_start_scale_value = float(torch.sqrt(self.model.betas_bar[-1]).detach().cpu())
            else:
                self._terminal_start_scale_value = float(self.terminal_start_scale)
        else:
            raise ValueError(
                f"unknown forward_process={self.forward_process!r}; expected "
                "'nsdiff' or 'history_decoupled'"
            )
        if bool(self.use_local_variance_refinement):
            if self.forward_process != "nsdiff":
                raise ValueError(
                    "local variance refinement is the minimal NsDiff variant "
                    "and cannot be combined with history_decoupled"
                )
            if not 0.0 <= float(self.local_variance_strength) <= 1.0:
                raise ValueError("local_variance_strength must lie in [0, 1]")
            if int(self.local_variance_kernel) < 1 or int(self.local_variance_kernel) % 2 == 0:
                raise ValueError("local_variance_kernel must be a positive odd integer")
            if not 0.0 <= float(self.local_variance_max_change) < 1.0:
                raise ValueError("local_variance_max_change must lie in [0, 1)")
            print(
                "[local_variance] enabled: "
                f"strength={self.local_variance_strength}, "
                f"kernel={self.local_variance_kernel}, "
                f"max_change={self.local_variance_max_change}"
            )
        if abs(self._terminal_start_scale_value - 1.0) > 1e-12:
            print(f"[terminal_start] inference start noise scale={self._terminal_start_scale_value:.6f}")

        # MSM config (auxiliary loss). Off by default -> identical to baseline NsDiff.
        self.msm = MSMConfig.from_flags(
            self.use_msm, self.msm_weight, self.msm_mode,
            self.msm_detach_prior, self.msm_min_var,
        )
        if self.msm.enabled and self.msm.weight > 0:
            print(f"[MSM] enabled: weight={self.msm.weight}, mode='{self.msm.mode}', "
                  f"detach_prior={self.msm.detach_prior}, min_var={self.msm.min_var} "
                  f"(auxiliary L_MSM added to L_DSM; inference unchanged)")
        if self.forward_process == "history_decoupled":
            if self.msm.enabled and self.msm.weight > 0:
                raise ValueError(
                    "history_decoupled does not yet support the legacy MSM loss"
                )
            if int(self.use_terminal_adapter) == 1:
                raise ValueError(
                    "history_decoupled uses distributional PRIDGE; the legacy "
                    "terminal adapter is not supported"
                )
            if (
                self.use_prior_bridge
                and self.prior_bridge_weight > 0
                and str(self.prior_bridge_mode).strip().lower()
                not in {"distributional", "dist"}
            ):
                raise ValueError(
                    "history_decoupled currently supports prior_bridge_mode="
                    "'distributional' only"
                )
        if self.use_prior_bridge and self.prior_bridge_weight > 0:
            print(f"[prior_bridge] enabled: weight={self.prior_bridge_weight}, "
                  f"mode={self.prior_bridge_mode}, min_eta={self.prior_bridge_min_eta}, "
                  f"samples={self.prior_bridge_samples}, detach_prior={self.prior_bridge_detach_prior}")

        self.cond_pred_model = ns_Transformer.Model(self.args).float().to(self.device)
        self.cond_pred_model_g = G.SigmaEstimation(self.windows, self.pred_len, self.dataset.num_features, 512, self.rolling_length).float().to(self.device)
        if int(self.use_terminal_adapter) == 1:
            self.terminal_adapter = TerminalAdapter(
                channels=self.dataset.num_features,
                hidden_dim=64,
            ).float().to(self.device)
            self.terminal_adapter_weight = 1.0
            print("[terminal_adapter] enabled: weight=1.0, optimizer=Adam(lr=1e-4)")
        else:
            self.terminal_adapter = None
            self.terminal_adapter_weight = 0.0
        if self.use_prior_bridge and self.prior_bridge_mode in ("terminal", "distributional", "dist") and self.prior_bridge_weight > 0:
            self.prior_terminal_bridge = PriorTerminalBridge(
                channels=self.dataset.num_features,
                hidden_dim=64,
            ).float().to(self.device)
            print("[prior_terminal_bridge] enabled: optimizer=Adam(lr=1e-4)")
        else:
            self.prior_terminal_bridge = None
        if int(self.use_mean_correction) == 1:
            self.mean_corrector = MeanCorrector(
                channels=self.dataset.num_features,
                hidden_dim=int(self.mean_correction_hidden),
                max_scale=float(self.mean_correction_max_scale),
            ).float().to(self.device)
            print(
                f"[mean_correction] enabled: weight={self.mean_correction_weight}, "
                f"hidden={self.mean_correction_hidden}, max_scale={self.mean_correction_max_scale}"
            )
        else:
            self.mean_corrector = None

        if int(self.use_lowfreq_corrector) == 1 and float(self.lowfreq_corrector_weight) > 0.0:
            print(
                f"[lowfreq_corrector] inference-only enabled: "
                f"weight={self.lowfreq_corrector_weight}, "
                f"kernel={self.lowfreq_corrector_kernel}, "
                f"start_ratio={self.lowfreq_corrector_start_ratio}, "
                f"anchor={self.lowfreq_corrector_anchor}"
            )
        if int(self.use_patch_nsc) == 1:
            print(
                f"[patch_nsc] inference-only enabled: gain={self.patch_nsc_gain}, "
                f"max_scale={self.patch_nsc_max_scale}, patch_len={self.patch_nsc_patch_len}, "
                f"highpass_kernel={self.patch_nsc_highpass_kernel}, "
                f"start_ratio={self.patch_nsc_start_ratio}, ref_draws={self.patch_nsc_ref_draws}"
            )
        if int(self.use_patch_stc) == 1:
            print(
                f"[patch_stc] inference-only enabled: mode={self.patch_stc_mode}, "
                f"strategy={self.patch_stc_strategy}, "
                f"reference={self.patch_stc_differential_reference}, "
                f"bands={self.patch_stc_band_layout}, "
                f"patch_len={self.patch_stc_patch_len}, n_bands={self.patch_stc_n_bands}, "
                f"spectral_strength={self.patch_stc_spectral_strength}, "
                f"high_ratio={self.patch_stc_high_frequency_ratio}, "
                f"snr_trigger={self.patch_stc_snr_trigger_mode}, "
                f"snr_pool={self.patch_stc_snr_pool}, "
                f"snr_threshold={self.patch_stc_snr_bias_threshold}, "
                f"snr_route={self.patch_stc_snr_route_mode}, "
                f"var_ratio_cap={self.patch_stc_var_ratio_cap}, "
                f"mean_strength={self.patch_stc_mean_strength}"
            )
        if int(self.use_marginal_consistency) == 1:
            print(
                f"[marginal_consistency] inference-only enabled: "
                f"strength={self.marginal_consistency_strength}, "
                f"norm={self.marginal_consistency_norm}, "
                f"start_ratio={self.marginal_consistency_start_ratio}, "
                f"x0_smooth={self.marginal_consistency_x0_smooth}, "
                f"time_power={self.marginal_consistency_time_power}, "
                f"final_x0_smooth={self.marginal_consistency_final_x0_smooth}, "
                f"struct_lowpass={self.marginal_consistency_struct_lowpass_strength}, "
                f"struct_acf={self.marginal_consistency_struct_acf_strength}, "
                f"error_subspace={self.marginal_consistency_error_subspace_strength}, "
                f"error_topk={self.marginal_consistency_error_subspace_topk}"
            )
        if int(self.use_trajectory_alignment) == 1:
            print(
                f"[trajectory_alignment] inference-only enabled: "
                f"strength={self.trajectory_alignment_strength}, "
                f"norm={self.trajectory_alignment_norm}, "
                f"start_ratio={self.trajectory_alignment_start_ratio}, "
                f"x0_smooth={self.trajectory_alignment_x0_smooth}, "
                f"time_power={self.trajectory_alignment_time_power}, "
                f"final_x0_smooth={self.trajectory_alignment_final_x0_smooth}"
            )
        if int(self.use_temporal_eps_correction) == 1:
            print(
                f"[temporal_eps] inference-only enabled: "
                f"strength={self.temporal_eps_strength}, "
                f"start_ratio={self.temporal_eps_start_ratio}, "
                f"kernel={self.temporal_eps_lowpass_kernel}, "
                f"boundary={self.temporal_eps_boundary_weight}, "
                f"prior={self.temporal_eps_prior_weight}, "
                f"raw={self.temporal_eps_raw_weight}, "
                f"hf={self.temporal_eps_highfreq_weight}, "
                f"smooth={self.temporal_eps_smooth_weight}"
            )
        if int(self.use_ensemble_spread_calibration) == 1:
            print(
                f"[ensemble_spread] inference-only enabled: "
                f"rho={self.ensemble_spread_rho}, "
                f"anchor_lambda={self.ensemble_anchor_lambda}"
            )

        if self._oracle_prior_enabled():
            print(
                f"[oracle_prior] DIAGNOSTIC ONLY: mode={self.oracle_prior}, "
                f"mix={float(self.oracle_prior_mix):.3f}. Metrics from this run "
                "use future labels inside the prior and are not valid forecasts."
            )
        
        if self.load_pretrain:
            model_f_path = f"./results/runs/F/{self.dataset_type}/w{self.windows}h1s{self.pred_len}/1/best_model.pth"
            model_g_path = f"./results/runs/G/{self.dataset_type}/w{self.windows}h1s{self.pred_len}/1/best_model.pth"
            print("using pretrained model...")
            print(f"f(x): {model_f_path}")
            print(f"g(x): {model_g_path}")
            self.cond_pred_model.load_state_dict(torch.load(model_f_path, map_location=self.device, weights_only=True))
            self.cond_pred_model_g.load_state_dict(torch.load(model_g_path, map_location=self.device, weights_only=True))

    def _oracle_prior_mode(self):
        mode = str(getattr(self, "oracle_prior", "none")).strip().lower()
        if mode in ("", "0", "false", "off"):
            mode = "none"
        return mode

    def _oracle_prior_enabled(self):
        return self._oracle_prior_mode() != "none" and float(getattr(self, "oracle_prior_mix", 1.0)) > 0.0

    def _apply_oracle_prior(self, y_0_hat, gx, batch_y, y_sigma):
        """Diagnostic-only prior replacement used to test prior quality."""
        mode = self._oracle_prior_mode()
        mix = max(0.0, min(1.0, float(getattr(self, "oracle_prior_mix", 1.0))))
        if mode == "none" or mix <= 0.0:
            return y_0_hat, gx

        valid = {"mean", "var", "variance", "gx", "both"}
        if mode not in valid:
            raise ValueError(
                f"unknown oracle_prior={self.oracle_prior!r}; "
                "expected one of: none, mean, var, both"
            )

        if mode in {"mean", "both"}:
            y_0_hat = (1.0 - mix) * y_0_hat + mix * batch_y.detach()
        if mode in {"var", "variance", "gx", "both"}:
            gx = (1.0 - mix) * gx + mix * y_sigma.detach()
        return y_0_hat, gx.clamp_min(EPS)

    def _apply_mean_correction(self, y_0_hat, gx, batch_x):
        if self.mean_corrector is None:
            return y_0_hat, torch.zeros_like(y_0_hat)
        return self.mean_corrector(y_0_hat, gx, batch_x)

    def _diffusion_local_variance(self, gx):
        gx = gx.clamp_min(EPS)
        if not bool(self.use_local_variance_refinement):
            return gx
        from src.layer.local_variance_refinement import refine_local_variance
        return refine_local_variance(
            gx,
            strength=float(self.local_variance_strength),
            kernel_size=int(self.local_variance_kernel),
            max_relative_change=float(self.local_variance_max_change),
            eps=EPS,
        )

    def _diffusion_prior_mean(self, base_prior, batch_x):
        if str(self.forward_process).strip().lower() != "history_decoupled":
            return base_prior
        from src.layer.history_decoupled_bridge import history_boundary_prior
        return history_boundary_prior(
            base_prior,
            batch_x,
            strength=float(self.hdb_history_strength),
            decay=float(self.hdb_history_decay),
            seasonal_strength=float(self.hdb_seasonal_strength),
            seasonal_period=int(self.hdb_seasonal_period),
        )



    def _init_optimizer(self):
        param_groups = [
            {'params': self.model.parameters()},
            {'params': self.cond_pred_model.parameters()},
            {'params': self.cond_pred_model_g.parameters()},
        ]
        if self.mean_corrector is not None:
            param_groups.append({'params': self.mean_corrector.parameters()})
        self.model_optim = parse_type(self.optm_type, globals=globals())(
            param_groups,
            lr=self.lr, 
            # weight_decay=self.l2_weight_decay
        )
        if int(self.use_terminal_adapter) == 1 and self.terminal_adapter is not None:
            self.terminal_adapter_optimizer = torch.optim.Adam(
                self.terminal_adapter.parameters(),
                lr=1e-4,
            )
        else:
            self.terminal_adapter_optimizer = None
        if self.prior_terminal_bridge is not None:
            self.prior_terminal_bridge_optimizer = torch.optim.Adam(
                self.prior_terminal_bridge.parameters(),
                lr=1e-4,
            )
        else:
            self.prior_terminal_bridge_optimizer = None
        # self.model_optim = parse_type(self.optm_type, globals=globals())(
        #     [{'params': self.model.parameters()}], 
        #     lr=self.lr, 
        #     # weight_decay=self.l2_weight_decay
        # )



    # def _load_best_model(self):
    #     self.model.load_state_dict(
    #         torch.load(os.path.join(self.run_save_dir, 'model.pth'), map_location=self.device)
    #     )
    #     self.cond_pred_model.load_state_dict(
    #         torch.load(os.path.join(self.run_save_dir, 'cond_pred_model.pth'), map_location=self.device)
    #     )
    #     self.cond_pred_model_g.load_state_dict(
    #         torch.load(os.path.join(self.run_save_dir, 'cond_pred_model_g.pth'), map_location=self.device)
    #     )

    def _setup_early_stopper(self):
        self.best_checkpoint_filepath = os.path.join(
            self.run_save_dir, "model.pth"
        )
        self.best_cond_checkpoint_filepath = os.path.join(
            self.run_save_dir, "cond_pred_model.pth"
        )
        self.best_cond_g_checkpoint_filepath = os.path.join(
            self.run_save_dir, "cond_pred_model_g.pth"
        )
        self.best_terminal_adapter_checkpoint_filepath = os.path.join(
            self.run_save_dir, "terminal_adapter.pth"
        )
        self.best_prior_terminal_bridge_checkpoint_filepath = os.path.join(
            self.run_save_dir, "prior_terminal_bridge.pth"
        )
        self.best_mean_corrector_checkpoint_filepath = os.path.join(
            self.run_save_dir, "mean_corrector.pth"
        )
        self.early_stopper = NSDiffEarlyStopping(
            self.patience, verbose=True, path=self.run_save_dir
        )


    def _save_run_check_point(self, seed):


        if not os.path.exists(self.run_save_dir):
            os.makedirs(self.run_save_dir)
        
        
        print(f"Saving run checkpoint to '{self.run_save_dir}'.")

        self.run_state = {
            "model": self.model.state_dict(),
            "cond_pred_model": self.cond_pred_model.state_dict(),
            "cond_pred_model_g": self.cond_pred_model_g.state_dict(),
            "current_epoch": self.current_epoch,
            "optimizer": self.model_optim.state_dict(),
            "rng_state": torch.get_rng_state(),
            "early_stopping": self.early_stopper.get_state(),
        }
        if int(self.use_terminal_adapter) == 1 and self.terminal_adapter is not None:
            self.run_state["terminal_adapter"] = self.terminal_adapter.state_dict()
            if self.terminal_adapter_optimizer is not None:
                self.run_state["terminal_adapter_optimizer"] = self.terminal_adapter_optimizer.state_dict()
        if self.prior_terminal_bridge is not None:
            self.run_state["prior_terminal_bridge"] = self.prior_terminal_bridge.state_dict()
            if self.prior_terminal_bridge_optimizer is not None:
                self.run_state["prior_terminal_bridge_optimizer"] = self.prior_terminal_bridge_optimizer.state_dict()
        if self.mean_corrector is not None:
            self.run_state["mean_corrector"] = self.mean_corrector.state_dict()

        torch.save(self.run_state, f"{self.run_checkpoint_filepath}")
        print("Run state saved ... ")

    def _load_best_model(self):
        self.model.load_state_dict(
            torch.load(self.best_checkpoint_filepath, map_location=self.device)
        )
        self.cond_pred_model.load_state_dict(
            torch.load(self.best_cond_checkpoint_filepath, map_location=self.device)
        )
        self.cond_pred_model_g.load_state_dict(
            torch.load(self.best_cond_g_checkpoint_filepath, map_location=self.device)
        )
        if int(self.use_terminal_adapter) == 1 and self.terminal_adapter is not None:
            if os.path.exists(self.best_terminal_adapter_checkpoint_filepath):
                self.terminal_adapter.load_state_dict(
                    torch.load(self.best_terminal_adapter_checkpoint_filepath, map_location=self.device)
                )
            else:
                self._run_print("[terminal_adapter] best checkpoint missing; keeping zero-initialized adapter.")
        if self.prior_terminal_bridge is not None:
            if os.path.exists(self.best_prior_terminal_bridge_checkpoint_filepath):
                self.prior_terminal_bridge.load_state_dict(
                    torch.load(self.best_prior_terminal_bridge_checkpoint_filepath, map_location=self.device)
                )
            else:
                self._run_print("[prior_terminal_bridge] best checkpoint missing; keeping initialized bridge.")
        if self.mean_corrector is not None:
            if os.path.exists(self.best_mean_corrector_checkpoint_filepath):
                self.mean_corrector.load_state_dict(
                    torch.load(self.best_mean_corrector_checkpoint_filepath, map_location=self.device)
                )
            else:
                self._run_print("[mean_correction] best checkpoint missing; keeping current initialization.")


    def _resume_run(self, seed):
        # only train loader rshould be checkedpoint to keep the validation and test consistency
        check_point = torch.load(self.run_checkpoint_filepath, map_location=self.device)

        self.model.load_state_dict(check_point["model"])
        self.cond_pred_model.load_state_dict(check_point["cond_pred_model"])
        self.cond_pred_model_g.load_state_dict(check_point["cond_pred_model_g"])
        self.model_optim.load_state_dict(check_point["optimizer"])
        if int(self.use_terminal_adapter) == 1 and self.terminal_adapter is not None:
            if "terminal_adapter" in check_point:
                self.terminal_adapter.load_state_dict(check_point["terminal_adapter"])
            else:
                self._run_print("[terminal_adapter] run checkpoint missing adapter weights; keeping current initialization.")
            if self.terminal_adapter_optimizer is not None and "terminal_adapter_optimizer" in check_point:
                self.terminal_adapter_optimizer.load_state_dict(check_point["terminal_adapter_optimizer"])
            elif self.terminal_adapter_optimizer is not None:
                self._run_print("[terminal_adapter] run checkpoint missing adapter optimizer; using fresh optimizer.")
        if self.prior_terminal_bridge is not None:
            if "prior_terminal_bridge" in check_point:
                self.prior_terminal_bridge.load_state_dict(check_point["prior_terminal_bridge"])
            else:
                self._run_print("[prior_terminal_bridge] run checkpoint missing weights; keeping current initialization.")
            if self.prior_terminal_bridge_optimizer is not None and "prior_terminal_bridge_optimizer" in check_point:
                self.prior_terminal_bridge_optimizer.load_state_dict(check_point["prior_terminal_bridge_optimizer"])
            elif self.prior_terminal_bridge_optimizer is not None:
                self._run_print("[prior_terminal_bridge] run checkpoint missing optimizer; using fresh optimizer.")
        if self.mean_corrector is not None:
            if "mean_corrector" in check_point:
                self.mean_corrector.load_state_dict(check_point["mean_corrector"])
            else:
                self._run_print("[mean_correction] run checkpoint missing weights; keeping current initialization.")
        self.current_epoch = check_point["current_epoch"]

        self.early_stopper.set_state(check_point["early_stopping"])

    def _train(self):
        self.model.train()
        self.cond_pred_model.train()
        self.cond_pred_model_g.train()
        if self.terminal_adapter is not None:
            self.terminal_adapter.train()
        if self.prior_terminal_bridge is not None:
            self.prior_terminal_bridge.train()
        if self.mean_corrector is not None:
            self.mean_corrector.train()

        with torch.enable_grad(), tqdm(total=len(self.train_loader.dataset)) as progress_bar:
            train_loss = []
            for i, (
                batch_x,
                batch_y,
                origin_x,
                origin_y,
                batch_x_date_enc,
                batch_y_date_enc,
            ) in enumerate(self.train_loader):
                origin_y = origin_y.to(self.device).float()
                batch_x = batch_x.to(self.device).float()
                batch_y = batch_y.to(self.device).float()
                batch_x_date_enc = batch_x_date_enc.to(self.device).float()
                batch_y_date_enc = batch_y_date_enc.to(self.device).float()
                loss = self._process_train_batch(
                    batch_x, batch_y, batch_x_date_enc, batch_y_date_enc
                )
                if self.invtrans_loss:
                    pred = self.scaler.inverse_transform(pred)
                    true = origin_y
                if self.terminal_adapter_optimizer is not None:
                    self.terminal_adapter_optimizer.zero_grad()
                if self.prior_terminal_bridge_optimizer is not None:
                    self.prior_terminal_bridge_optimizer.zero_grad()
                loss.backward()

                progress_bar.update(batch_x.size(0))
                
                train_loss.append(loss.item())
                postfix = dict(
                    loss=loss.item(),
                    lr=self.model_optim.param_groups[0]["lr"],
                    epoch=self.current_epoch,
                )
                # show DSM/MSM breakdown when MSM is active
                terms = getattr(self, "_last_loss_terms", None)
                if terms is not None and getattr(self, "msm", None) is not None and self.msm.enabled:
                    postfix["dsm"] = round(terms["loss/dsm"], 4)
                    postfix["msm"] = round(terms["loss/msm"], 4)
                if terms is not None and self.use_prior_bridge:
                    postfix["dsm"] = round(terms["loss/dsm"], 4)
                    postfix["bridge"] = round(terms["loss/prior_bridge"], 4)
                    postfix["total"] = round(terms["loss/total"], 4)
                if terms is not None and self.terminal_adapter is not None:
                    postfix["dsm"] = round(terms["loss/dsm"], 4)
                    postfix["terminal"] = round(terms["loss/terminal_adapter"], 4)
                    postfix["total"] = round(terms["loss/total"], 4)
                progress_bar.set_postfix(refresh=True, **postfix)
                self.model_optim.step()
                if self.terminal_adapter_optimizer is not None:
                    self.terminal_adapter_optimizer.step()
                if self.prior_terminal_bridge_optimizer is not None:
                    self.prior_terminal_bridge_optimizer.step()
                self.model_optim.zero_grad()
                if self.terminal_adapter_optimizer is not None:
                    self.terminal_adapter_optimizer.zero_grad()
                if self.prior_terminal_bridge_optimizer is not None:
                    self.prior_terminal_bridge_optimizer.zero_grad()
                

        self.model.eval()
        self.cond_pred_model.eval()
        self.cond_pred_model_g.eval()
        if self.terminal_adapter is not None:
            self.terminal_adapter.eval()
        if self.prior_terminal_bridge is not None:
            self.prior_terminal_bridge.eval()
        if self.mean_corrector is not None:
            self.mean_corrector.eval()
        return train_loss

    def _process_train_batch(self, batch_x, batch_y, batch_x_mark, batch_y_mark):
        # inputs:
        # batch_x: (B, T, N)
        # batch_y: (B, O, N)
        # ouputs:
        # - pred: (B, N)/(B, O, N)
        # - label: (B, N)/(B, O, N)
        
        # Time Diff need the batch_x to be a even number
        
        
        # dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
        # dec_inp = torch.cat([batch_x[:, -self.label_len:, :], dec_inp], dim=1).float().to(self.device)
        # y_sigma = wv_sigma(batch_y, self.rolling_length) + EPS
        y_sigma = wv_sigma_trailing(torch.concat([batch_x, batch_y], dim=1), self.rolling_length) 
        y_sigma = y_sigma[:, -self.pred_len:, :] + EPS
        
        batch_y_input = torch.concat([batch_x[:, -self.label_len:, :], batch_y], dim=1)
        batch_y_mark_input = torch.concat([batch_x_mark[:, -self.label_len:, :], batch_y_mark], dim=1)

        dec_inp_pred = torch.zeros(
            [batch_x.size(0), self.pred_len, self.dataset.num_features]
        ).to(self.device)
        dec_inp_label = batch_x[:, -self.label_len :, :].to(self.device)

        dec_inp = torch.cat([dec_inp_label, dec_inp_pred], dim=1)
        

        n = batch_x.size(0)
        t = torch.randint(
            low=0, high=self.model.num_timesteps, size=(n // 2 + 1,)
        ).to(self.device)
        t = torch.cat([t, self.model.num_timesteps - 1 - t], dim=0)[:n]
        y_0_hat_base, _ = self.cond_pred_model(batch_x, batch_x_mark, dec_inp, batch_y_mark_input)
        gx_raw = self.cond_pred_model_g(batch_x) + EPS # (B, O, N)
        y_0_hat_corr, mean_delta = self._apply_mean_correction(y_0_hat_base, gx_raw, batch_x)
        loss1_base = (y_0_hat_base - batch_y).square().mean()
        loss1_corr = (y_0_hat_corr - batch_y).square().mean()
        if self.mean_corrector is None:
            loss1 = loss1_base
        else:
            loss1 = loss1_base + float(self.mean_correction_weight) * loss1_corr
        # Supervise the estimator itself, then make the small deterministic
        # refinement part of the diffusion process.  This prevents the
        # estimator from simply learning to cancel the refinement.
        loss2 = (torch.sqrt(gx_raw)- torch.sqrt(y_sigma)).square().mean()
        y_0_hat_batch, gx = self._apply_oracle_prior(y_0_hat_corr, gx_raw, batch_y, y_sigma)
        gx = self._diffusion_local_variance(gx)
        
        
        # loss_vae = log_normal(batch_y, y_0_hat_batch, torch.from_numpy(np.array(1)))
        # loss_vae_all = loss_vae + self.k_z * KL_loss
        # y_0_hat_batch = z_sample
        y_T_mean = self._diffusion_prior_mean(y_0_hat_batch, batch_x)
        e = torch.randn_like(batch_y).to(self.device)

        # Ablation switch: with use_sigma_y0=False, replace the data-end variance
        # Sigma_Y0 by g(x) inside the diffusion process. forward_noise then
        # collapses to betas_bar*gx (same as the *_pe sampling path). loss2 above
        # still trains g(x) toward the rolling variance y_sigma.
        sigma_y0_used = y_sigma if self.use_sigma_y0 else gx
        if str(self.forward_process).strip().lower() == "history_decoupled":
            from src.layer.history_decoupled_bridge import (
                q_sample_history_decoupled,
            )
            y_t_batch, forward_noise = q_sample_history_decoupled(
                batch_y, y_T_mean, gx, t, self.model, noise=e
            )
            sigma_tilde = (
                extract(self.model.bridge_posterior_variance, t, gx) * gx
            )
        else:
            forward_noise = cal_forward_noise(self.model.betas_tilde, self.model.betas_bar, gx, sigma_y0_used, t)
            noise = e * torch.sqrt(forward_noise)
            sigma_tilde = cal_sigma_tilde(self.model.alphas, self.model.alphas_cumprod, self.model.alphas_cumprod_sum,
                                          self.model.alphas_cumprod_prev, self.model.alphas_cumprod_sum_prev,
                                          self.model.betas_tilde_m_1, self.model.betas_bar_m_1, gx, sigma_y0_used, t)

        # === L_DSM: original NsDiff loss ===
        # Build the noisy state Y_t from the TRUE future batch_y (data-induced
        # noised marginal) and train the denoiser to recover the injected noise.
        if str(self.forward_process).strip().lower() != "history_decoupled":
            y_t_batch = q_sample(batch_y, y_T_mean, self.model.alphas_bar_sqrt,
                                    self.model.one_minus_alphas_bar_sqrt, t, noise=noise)

        # MSM-IP (input_perturb): widen the DSM input toward the marginal in-place.
        # No-op unless msm_mode='input_perturb'. Target `e` is unchanged below.
        y_t_batch = msm_perturb_x_t(
            y_t_batch, self.model.alphas_cumprod, t, gx, self.msm, self.model.num_timesteps
        )

        output, sigma_theta = self.model(
            batch_x, batch_x_mark, y_t_batch, y_T_mean, gx, t
        )
        sigma_theta = sigma_theta + EPS

        if str(self.forward_process).strip().lower() == "history_decoupled":
            variance_ratio = (sigma_tilde + EPS) / sigma_theta
        else:
            variance_ratio = sigma_tilde / sigma_theta
        # Even when the analytic variance is used by the HDB sampler, retaining
        # this term is a useful training regularizer for the shared backbone.
        kl_loss = (
            ((e - output)).square().mean()
            + variance_ratio.mean()
            - torch.log(variance_ratio).mean()
        )
        loss_dsm = kl_loss + loss1 + loss2

        # === L_MSM: optional Marginal Score Matching auxiliary loss (prior_sample) ===
        # Sample a pseudo future Y0_tilde ~ N(f_phi(X), g_psi(X)) from NsDiff's own
        # conditional prior, build Y_t_MSM with the SAME forward diffusion, and train
        # the denoiser to predict its injected noise. Auxiliary, NOT a replacement of
        # DSM. Off by default (use_msm=False / msm_weight=0) -> loss == loss_dsm.
        loss_msm = torch.zeros((), device=loss_dsm.device, dtype=loss_dsm.dtype)
        if self.msm.enabled and self.msm.mode == "prior_sample" and self.msm.weight > 0:
            loss_msm, _msm_cache = compute_msm_loss(
                self.model, batch_x, batch_x_mark, batch_y, t,
                y_0_hat_batch, gx, y_sigma,
                self.model.alphas_bar_sqrt, self.model.one_minus_alphas_bar_sqrt,
                self.model.betas_tilde, self.model.betas_bar,
                self.msm,
            )
            loss = loss_dsm + self.msm.weight * loss_msm
        else:
            # baseline or input_perturb mode (perturbation already applied above)
            loss = loss_dsm

        loss_prior_bridge = torch.zeros((), device=loss_dsm.device, dtype=loss_dsm.dtype)
        if self.use_prior_bridge and self.prior_bridge_weight > 0:
            bridge_mean = y_T_mean.detach() if self.prior_bridge_detach_prior else y_T_mean
            bridge_var = gx.detach() if self.prior_bridge_detach_prior else gx
            if str(self.forward_process).strip().lower() == "history_decoupled":
                bridge_var = bridge_var * float(
                    self.model.bridge_marginal_variance[-1]
                )
            bridge_var = bridge_var.clamp_min(EPS)
            bridge_z = torch.randn_like(batch_y)
            y_prior = bridge_mean + torch.sqrt(bridge_var) * bridge_z

            if self.prior_bridge_mode in ("terminal", "virtual"):
                t_bridge = torch.full(
                    (n,),
                    self.model.num_timesteps - 1,
                    device=batch_y.device,
                    dtype=torch.long,
                )
                forward_noise_terminal = cal_forward_noise(
                    self.model.betas_tilde,
                    self.model.betas_bar,
                    gx.detach() if self.prior_bridge_detach_prior else gx,
                    sigma_y0_used.detach() if self.prior_bridge_detach_prior else sigma_y0_used,
                    t_bridge,
                )
                y_bridge_target = q_sample(
                    batch_y.detach(),
                    bridge_mean.detach(),
                    self.model.alphas_bar_sqrt,
                    self.model.one_minus_alphas_bar_sqrt,
                    t_bridge,
                    noise=bridge_z * torch.sqrt(forward_noise_terminal),
                ).detach()
                if self.prior_bridge_mode == "terminal":
                    if self.prior_terminal_bridge is None:
                        raise RuntimeError(
                            "prior_bridge_mode='terminal' requires PriorTerminalBridge. "
                            "Enable use_prior_bridge with prior_bridge_weight > 0."
                        )
                    y_bridge_pred = self.prior_terminal_bridge(
                        y_prior.detach(),
                        bridge_mean.detach(),
                        bridge_var.detach(),
                    )
                    loss_prior_bridge = (y_bridge_pred - y_bridge_target).square().mean()
                else:
                    t_virtual = torch.full(
                        (n,),
                        self.model.num_timesteps,
                        device=batch_y.device,
                        dtype=torch.long,
                    )
                    eps_bridge, _sigma_bridge = self.model(
                        batch_x,
                        batch_x_mark,
                        y_prior,
                        bridge_mean,
                        bridge_var,
                        t_virtual,
                    )
                    sqrt_alpha_bar_T = extract(self.model.alphas_bar_sqrt, t_bridge, y_prior)
                    y_bridge_recon = (
                        y_prior
                        - (1.0 - sqrt_alpha_bar_T) * bridge_mean
                        - eps_bridge * torch.sqrt(forward_noise_terminal)
                    ) / sqrt_alpha_bar_T.clamp_min(EPS)
                    loss_prior_bridge = (y_bridge_recon - y_bridge_target).square().mean()
            elif self.prior_bridge_mode in ("distributional", "dist"):
                if self.prior_terminal_bridge is None:
                    raise RuntimeError(
                        "prior_bridge_mode='distributional' requires PriorTerminalBridge. "
                        "Enable use_prior_bridge with prior_bridge_weight > 0."
                    )
                bridge_samples = max(int(self.prior_bridge_samples), 2)
                bsz, pred_len, channels = batch_y.shape
                expand_shape = (bsz, bridge_samples, pred_len, channels)
                flat_n = bsz * bridge_samples

                bridge_mean_m = (
                    bridge_mean.unsqueeze(1)
                    .expand(expand_shape)
                    .reshape(flat_n, pred_len, channels)
                )
                bridge_var_m = (
                    bridge_var.unsqueeze(1)
                    .expand(expand_shape)
                    .reshape(flat_n, pred_len, channels)
                )
                batch_y_m = (
                    batch_y.detach()
                    .unsqueeze(1)
                    .expand(expand_shape)
                    .reshape(flat_n, pred_len, channels)
                )
                sigma_y0_m = (
                    (sigma_y0_used.detach() if self.prior_bridge_detach_prior else sigma_y0_used)
                    .unsqueeze(1)
                    .expand(expand_shape)
                    .reshape(flat_n, pred_len, channels)
                )
                gx_m = (
                    (gx.detach() if self.prior_bridge_detach_prior else gx)
                    .unsqueeze(1)
                    .expand(expand_shape)
                    .reshape(flat_n, pred_len, channels)
                )

                z_prior_m = torch.randn_like(batch_y_m)
                y_prior_m = bridge_mean_m + torch.sqrt(bridge_var_m.clamp_min(EPS)) * z_prior_m
                y_bridge_pred = self.prior_terminal_bridge(
                    y_prior_m.detach(),
                    bridge_mean_m.detach(),
                    bridge_var_m.detach(),
                )

                t_bridge_m = torch.full(
                    (flat_n,),
                    self.model.num_timesteps - 1,
                    device=batch_y.device,
                    dtype=torch.long,
                )
                z_terminal_m = torch.randn_like(batch_y_m)
                if str(self.forward_process).strip().lower() == "history_decoupled":
                    from src.layer.history_decoupled_bridge import (
                        q_sample_history_decoupled,
                    )
                    y_bridge_target, _ = q_sample_history_decoupled(
                        batch_y_m,
                        bridge_mean_m.detach(),
                        gx_m,
                        t_bridge_m,
                        self.model,
                        noise=z_terminal_m,
                    )
                    y_bridge_target = y_bridge_target.detach()
                else:
                    forward_noise_terminal_m = cal_forward_noise(
                        self.model.betas_tilde,
                        self.model.betas_bar,
                        gx_m,
                        sigma_y0_m,
                        t_bridge_m,
                    )
                    y_bridge_target = q_sample(
                        batch_y_m,
                        bridge_mean_m.detach(),
                        self.model.alphas_bar_sqrt,
                        self.model.one_minus_alphas_bar_sqrt,
                        t_bridge_m,
                        noise=z_terminal_m * torch.sqrt(forward_noise_terminal_m),
                    ).detach()

                pred_set = y_bridge_pred.reshape(bsz, bridge_samples, -1)
                target_set = y_bridge_target.reshape(bsz, bridge_samples, -1)
                flat_dim = max(int(pred_set.shape[-1]), 1)
                dist_scale = flat_dim ** 0.5
                pred_target_dist = torch.cdist(pred_set, target_set, p=2) / dist_scale
                pred_pred_dist = torch.cdist(pred_set, pred_set, p=2) / dist_scale
                target_target_dist = torch.cdist(target_set, target_set, p=2) / dist_scale
                energy_loss = (
                    2.0 * pred_target_dist.mean(dim=(1, 2))
                    - pred_pred_dist.mean(dim=(1, 2))
                    - target_target_dist.mean(dim=(1, 2))
                ).mean()

                pred_mean = y_bridge_pred.reshape(bsz, bridge_samples, pred_len, channels).mean(dim=1)
                target_mean = y_bridge_target.reshape(bsz, bridge_samples, pred_len, channels).mean(dim=1)
                pred_std = y_bridge_pred.reshape(bsz, bridge_samples, pred_len, channels).std(dim=1, unbiased=False)
                target_std = y_bridge_target.reshape(bsz, bridge_samples, pred_len, channels).std(dim=1, unbiased=False)
                moment_loss = (pred_mean - target_mean).square().mean() + (pred_std - target_std).square().mean()
                loss_prior_bridge = energy_loss + 0.1 * moment_loss
            elif self.prior_bridge_mode == "interp":
                # V1: timestep-dependent interpolation from the prior sample to Y.
                denom = max(int(self.model.num_timesteps) - 1, 1)
                ramp = (t.float() / denom).view(-1, *([1] * (batch_y.dim() - 1)))
                eta_min = float(self.prior_bridge_min_eta)
                eta = eta_min + (1.0 - eta_min) * (1.0 - ramp)
                y_bridge_target = y_prior.detach() + eta * (batch_y.detach() - y_prior.detach())
                eps_bridge, _sigma_bridge = self.model(
                    batch_x,
                    batch_x_mark,
                    y_prior,
                    bridge_mean,
                    bridge_var,
                    t,
                )
                sqrt_alpha_bar_t = extract(self.model.alphas_bar_sqrt, t, y_prior)
                forward_noise_bridge = cal_forward_noise(
                    self.model.betas_tilde,
                    self.model.betas_bar,
                    bridge_var,
                    sigma_y0_used.detach() if self.prior_bridge_detach_prior else sigma_y0_used,
                    t,
                )
                y_bridge_recon = (
                    y_prior
                    - (1.0 - sqrt_alpha_bar_t) * bridge_mean
                    - eps_bridge * torch.sqrt(forward_noise_bridge)
                ) / sqrt_alpha_bar_t.clamp_min(EPS)
                loss_prior_bridge = (y_bridge_recon - y_bridge_target).square().mean()
            else:
                raise ValueError(f"unknown prior_bridge_mode={self.prior_bridge_mode!r}")
            loss = loss + float(self.prior_bridge_weight) * loss_prior_bridge

        loss_terminal_adapter = torch.zeros((), device=loss_dsm.device, dtype=loss_dsm.dtype)
        terminal_gap_before = torch.zeros((), device=loss_dsm.device, dtype=loss_dsm.dtype)
        terminal_gap_after = torch.zeros((), device=loss_dsm.device, dtype=loss_dsm.dtype)
        if int(self.use_terminal_adapter) == 1 and self.terminal_adapter is not None:
            t_terminal = torch.full(
                (n,),
                self.model.num_timesteps - 1,
                device=batch_y.device,
                dtype=torch.long,
            )
            z_terminal = torch.randn_like(batch_y).to(self.device)
            forward_noise_T = cal_forward_noise(
                self.model.betas_tilde,
                self.model.betas_bar,
                gx,
                sigma_y0_used,
                t_terminal,
            )
            y_T_real = q_sample(
                batch_y,
                y_T_mean,
                self.model.alphas_bar_sqrt,
                self.model.one_minus_alphas_bar_sqrt,
                t_terminal,
                noise=z_terminal * torch.sqrt(forward_noise_T),
            )
            y_T_prior = y_T_mean + torch.sqrt(gx.clamp_min(EPS)) * z_terminal
            delta_pred = self.terminal_adapter(
                y_T_prior.detach(),
                y_T_mean.detach(),
                gx.detach(),
            )
            y_T_adapted = y_T_prior.detach() + delta_pred
            y_T_real_target = y_T_real.detach()
            normalizer = forward_noise_T.detach() + gx.detach() + EPS
            loss_terminal_adapter = (
                (y_T_adapted - y_T_real_target).square() / normalizer
            ).mean()
            terminal_gap_before = (y_T_prior.detach() - y_T_real_target).square().mean()
            terminal_gap_after = (y_T_adapted.detach() - y_T_real_target).square().mean()
            loss = loss + self.terminal_adapter_weight * loss_terminal_adapter

        # expose the loss breakdown for logging (picked up by the train loop)
        self._last_loss_terms = {
            "loss/total": float(loss.detach()),
            "loss/dsm": float(loss_dsm.detach()),
            "loss/msm": float(loss_msm.detach()),
            "loss/f_base": float(loss1_base.detach()),
            "loss/f_corrected": float(loss1_corr.detach()),
            "mean_correction/delta_abs": float(mean_delta.detach().abs().mean()),
            "loss/prior_bridge": float(loss_prior_bridge.detach()),
            "loss/terminal_adapter": float(loss_terminal_adapter.detach()),
            "terminal/gap_before": float(terminal_gap_before.detach()),
            "terminal/gap_after": float(terminal_gap_after.detach()),
            "weight/msm_weight": float(self.msm.weight if self.msm.enabled else 0.0),
            "weight/prior_bridge": float(self.prior_bridge_weight if self.use_prior_bridge else 0.0),
            "prior_bridge/mode": str(self.prior_bridge_mode),
            "weight/terminal_adapter": float(self.terminal_adapter_weight if self.terminal_adapter is not None else 0.0),
        }
        return loss


    def _process_val_batch(self, batch_x, batch_y, batch_x_mark, batch_y_mark):
        # inputs:
        # batch_x: (B, T, N)
        # batch_y: (B, O, N)
        # ouputs:
        # - pred: (B, N)/(B, O, N)
        # - label: (B, N)/(B, O, N)
        # - pred: (B, N)/(B, O, N)
        # - label: (B, N)/(B, O, N)
        b = batch_x.shape[0]
        gen_y_by_batch_list = [[] for _ in range(self.diffusion_steps + 1)]
        y_se_by_batch_list = [[] for _ in range(self.diffusion_steps + 1)]
        n_z_samples = int(self.diffusion_config.testing.n_z_samples)
        n_z_samples_depart = int(
            self.diffusion_config.testing.n_z_samples_depart
        )
        minisample = int(self.diffusion_config.testing.minisample)
        if str(self.patch_stc_snr_pool).strip().lower() == "case":
            if n_z_samples_depart != 1:
                raise ValueError(
                    "patch_stc_snr_pool='case' requires "
                    "testing.n_z_samples_depart == 1 so every ensemble member "
                    "shares one synchronized reverse loop"
                )
            if n_z_samples < 1:
                raise ValueError("testing.n_z_samples must be positive")
            # Use the same case-major random tensor layout for paired baseline
            # and SSSC evaluation.
            minisample = n_z_samples
        
        batch_y_mark_input = torch.concat([batch_x_mark[:, -self.label_len:, :], batch_y_mark], dim=1)

        dec_inp_pred = torch.zeros(
            [batch_x.size(0), self.pred_len, self.dataset.num_features]
        ).to(self.device)
        dec_inp_label = batch_x[:, -self.label_len :, :].to(self.device)
        dec_inp = torch.cat([dec_inp_label, dec_inp_pred], dim=1)


        def store_gen_y_at_step_t(config, config_diff, idx, y_tile_seq):
            """
            Store generated y from a mini-batch to the array of corresponding time step.
            """
            current_t = self.diffusion_steps - idx
            gen_y = y_tile_seq[idx].reshape(b,
                                            # int(config_diff.testing.n_z_samples / config_diff.testing.n_z_samples_depart),
                                            minisample,
                                            (config.pred_len),
                                            config.c_out).cpu()
            # directly modify the dict value by concat np.array instead of append np.array gen_y to list
            # reduces a huge amount of memory consumption
            if len(gen_y_by_batch_list[current_t]) == 0:
                gen_y_by_batch_list[current_t] = gen_y.detach().cpu()
            else:
                gen_y_by_batch_list[current_t] = torch.concat([gen_y_by_batch_list[current_t], gen_y], dim=0).detach().cpu()
            return gen_y



        n = batch_x.size(0)
        t = torch.randint(
            low=0, high=self.model.num_timesteps, size=(n // 2 + 1,)
        ).to(self.device)
        t = torch.cat([t, self.model.num_timesteps - 1 - t], dim=0)[:n]
        
        y_0_hat_batch, _ = self.cond_pred_model(batch_x, batch_x_mark, dec_inp,batch_y_mark_input)
        gx = self.cond_pred_model_g(batch_x) + EPS
        y_0_hat_batch, _mean_delta = self._apply_mean_correction(y_0_hat_batch, gx, batch_x)
        if self._oracle_prior_enabled():
            y_sigma = wv_sigma_trailing(torch.concat([batch_x, batch_y], dim=1), self.rolling_length)
            y_sigma = y_sigma[:, -self.pred_len:, :] + EPS
            y_0_hat_batch, gx = self._apply_oracle_prior(
                y_0_hat_batch, gx, batch_y[:, -self.pred_len:, :], y_sigma
            )
        gx = self._diffusion_local_variance(gx)
        y_0_hat_batch = self._diffusion_prior_mean(y_0_hat_batch, batch_x)
        if int(self.use_terminal_adapter) == 1 and self.terminal_adapter is not None:
            t_terminal = torch.full(
                (n,),
                self.model.num_timesteps - 1,
                device=batch_y.device,
                dtype=torch.long,
            )
            y_sigma = wv_sigma_trailing(torch.concat([batch_x, batch_y], dim=1), self.rolling_length)
            y_sigma = y_sigma[:, -self.pred_len:, :] + EPS
            sigma_y0_used = y_sigma if self.use_sigma_y0 else gx
            z_terminal = torch.randn_like(batch_y[:, -self.pred_len:, :]).to(self.device)
            forward_noise_T = cal_forward_noise(
                self.model.betas_tilde,
                self.model.betas_bar,
                gx,
                sigma_y0_used,
                t_terminal,
            )
            y_T_real = q_sample(
                batch_y[:, -self.pred_len:, :],
                y_0_hat_batch,
                self.model.alphas_bar_sqrt,
                self.model.one_minus_alphas_bar_sqrt,
                t_terminal,
                noise=z_terminal * torch.sqrt(forward_noise_T),
            )
            y_T_prior = y_0_hat_batch + torch.sqrt(gx.clamp_min(EPS)) * z_terminal
            with torch.no_grad():
                y_T_adapted = y_T_prior + self.terminal_adapter(y_T_prior, y_0_hat_batch, gx)
            gap_before = (y_T_prior - y_T_real).square().mean().detach()
            gap_after = (y_T_adapted - y_T_real).square().mean().detach()
            if not hasattr(self, "_terminal_val_gaps"):
                self._terminal_val_gaps = []
            self._terminal_val_gaps.append((float(gap_before), float(gap_after)))

        # noise-state correction: build the 1-D calibration curve once per model
        # (uses true y0 from this batch), then cache. Rebuild if the model changed
        # (e.g. next seed). Only when enabled AND on the gx-only path.
        if self.use_ns_correction and not self.use_sigma_y0 \
                and getattr(self, "_ns_calib_model_id", None) != id(self.model):
            from src.layer.noise_state_sampling import build_calibration_curve
            y0_calib = batch_y[:, -self.pred_len:, :].to(self.device)
            self._ns_calib_curve = build_calibration_curve(
                self.model, y_0_hat_batch, gx + 1e-6, y0_calib
            )
            self._ns_calib_model_id = id(self.model)
            self._run_print(
                f"[ns] calibration curve built (T={self.model.num_timesteps}, "
                f"ns_clamp={self.ns_clamp}, ns_continuous={self.ns_continuous})."
            )
        elif self.use_ns_correction and self.use_sigma_y0 \
                and not getattr(self, "_ns_warned", False):
            self._run_print("[ns] WARNING: use_ns_correction is only wired for the "
                            "gx-only path (use_sigma_y0=False); running baseline sampler.")
            self._ns_warned = True

        if int(self.use_patch_nsc) == 1 and not self.use_sigma_y0 \
                and getattr(self, "_patch_nsc_model_id", None) != id(self.model):
            from src.layer.patch_nsc import build_patch_nsc_reference
            self._patch_nsc_ref = build_patch_nsc_reference(
                self.model,
                y_0_hat_batch,
                gx + EPS,
                batch_y[:, -self.pred_len:, :].to(self.device),
                patch_len=int(self.patch_nsc_patch_len),
                highpass_kernel=int(self.patch_nsc_highpass_kernel),
                n_draws=int(self.patch_nsc_ref_draws),
            )
            self._patch_nsc_model_id = id(self.model)
            self._run_print(
                f"[patch_nsc] reference built: shape={tuple(self._patch_nsc_ref.shape)}"
            )
        elif int(self.use_patch_nsc) == 1 and self.use_sigma_y0 \
                and not getattr(self, "_patch_nsc_warned", False):
            self._run_print("[patch_nsc] WARNING: patch_nsc is only wired for "
                            "gx-only path (use_sigma_y0=False); running baseline sampler.")
            self._patch_nsc_warned = True

        preds = []
        for i in range(self.diffusion_config.testing.n_z_samples //minisample):
            repeat_n = int(minisample)
            y_0_hat_tile = y_0_hat_batch.repeat(repeat_n, 1, 1, 1)
            y_0_hat_tile = y_0_hat_tile.transpose(0, 1).flatten(0, 1).to(self.device)
            y_T_mean_tile = y_0_hat_tile
            x_tile = batch_x.repeat(repeat_n, 1, 1, 1)
            x_tile = x_tile.transpose(0, 1).flatten(0, 1).to(self.device)

            x_mark_tile = batch_x_mark.repeat(repeat_n, 1, 1, 1)
            x_mark_tile = x_mark_tile.transpose(0, 1).flatten(0, 1).to(self.device)

            gx_tile = gx.repeat(repeat_n, 1, 1, 1)
            gx_tile = gx_tile.transpose(0, 1).flatten(0, 1).to(self.device)
            # Ablation switch: use_sigma_y0=False -> *_pe reverse process
            # (sigma_y0_hat := g(x), noise = betas_bar*gx, no quadratic solve).
            sample_loop = p_sample_loop if self.use_sigma_y0 else p_sample_loop_pe
            use_virtual_prior_step = (
                self.use_prior_bridge
                and self.prior_bridge_mode == "virtual"
                and float(self.prior_bridge_weight) > 0.0
            )
            # noise-state correction overrides the gx-only sampler when enabled.
            use_ns = self.use_ns_correction and not self.use_sigma_y0 \
                and getattr(self, "_ns_calib_curve", None) is not None
            use_fcp_lf = int(self.use_fcp_lf) == 1 and not self.use_sigma_y0 and not use_ns
            use_ncc = int(self.use_ncc) == 1 and not self.use_sigma_y0 and not use_ns and not use_fcp_lf
            use_eps_amp = int(self.use_eps_amp) == 1 and not self.use_sigma_y0 and not use_ns and not use_fcp_lf and not use_ncc
            use_patch_stc = (
                int(self.use_patch_stc) == 1
                and (
                    float(self.patch_stc_spectral_strength) != 0.0
                    or float(self.patch_stc_mean_strength) != 0.0
                )
                and not self.use_sigma_y0
                and not use_ns
                and not use_fcp_lf
                and not use_ncc
                and not use_eps_amp
            )
            use_patch_nsc = int(self.use_patch_nsc) == 1 and not self.use_sigma_y0 \
                and getattr(self, "_patch_nsc_ref", None) is not None and not use_ns and not use_fcp_lf and not use_ncc and not use_eps_amp and not use_patch_stc
            use_trajectory_alignment = int(self.use_trajectory_alignment) == 1
            use_rclr_v1 = int(getattr(self, "use_rclr_v1", 0)) == 1 \
                and not self.use_sigma_y0 \
                and getattr(self, "rclr_v1_adapter", None) is not None
            use_rollout_crps_adapter = int(getattr(self, "use_rollout_crps_adapter", 0)) == 1 \
                and not self.use_sigma_y0 \
                and getattr(self, "rollout_crps_adapter", None) is not None
            use_exposure_response = int(
                getattr(self, "use_exposure_response_alignment", 0)
            ) == 1 and not self.use_sigma_y0 and getattr(
                self, "exposure_response_adapter", None
            ) is not None
            use_continuous_time_alignment = int(
                getattr(self, "use_continuous_time_alignment", 0)
            ) == 1 and not self.use_sigma_y0
            use_marginal_consistency = (int(self.use_marginal_consistency) == 1 or use_trajectory_alignment) \
                and not self.use_sigma_y0 and not use_ns and not use_fcp_lf and not use_ncc and not use_eps_amp and not use_patch_stc and not use_patch_nsc and not use_rclr_v1 and not use_rollout_crps_adapter and not use_exposure_response and not use_continuous_time_alignment
            temporal_eps_config = None
            if int(self.use_temporal_eps_correction) == 1:
                temporal_eps_config = {
                    "strength": float(self.temporal_eps_strength),
                    "start_ratio": float(self.temporal_eps_start_ratio),
                    "lowpass_kernel": int(self.temporal_eps_lowpass_kernel),
                    "boundary_weight": float(self.temporal_eps_boundary_weight),
                    "prior_weight": float(self.temporal_eps_prior_weight),
                    "raw_weight": float(self.temporal_eps_raw_weight),
                    "highfreq_weight": float(self.temporal_eps_highfreq_weight),
                    "smooth_weight": float(self.temporal_eps_smooth_weight),
                    "hf_scale_min": float(self.temporal_eps_hf_scale_min),
                    "hf_scale_max": float(self.temporal_eps_hf_scale_max),
                    "time_power": float(self.temporal_eps_time_power),
                    "time_mode": str(self.temporal_eps_time_mode),
                    "correction_mode": str(self.temporal_eps_correction_mode),
                    "clip_ratio": float(self.temporal_eps_clip_ratio),
                    "gate_tau": float(self.temporal_eps_gate_tau),
                    "gate_k": float(self.temporal_eps_gate_k),
                    "xt_gate_tau": float(self.temporal_eps_xt_gate_tau),
                    "xt_gate_k": float(self.temporal_eps_xt_gate_k),
                }
            gen_y_box = []
            for _ in range(self.diffusion_config.testing.n_z_samples_depart):
                for _ in range(self.diffusion_config.testing.n_z_samples_depart):
                    if use_ns:
                        from src.layer.noise_state_sampling import p_sample_loop_pe_ns
                        y_tile_seq = p_sample_loop_pe_ns(self.model, x_tile, x_mark_tile, y_0_hat_tile, gx_tile, y_T_mean_tile,
                                                self.model.num_timesteps,
                                                self.model.alphas, self.model.one_minus_alphas_bar_sqrt,
                                                self.model.alphas_cumprod, self.model.alphas_cumprod_sum,
                                                self.model.alphas_cumprod_prev, self.model.alphas_cumprod_sum_prev,
                                                self.model.betas_tilde, self.model.betas_bar,
                                                self.model.betas_tilde_m_1, self.model.betas_bar_m_1,
                                                self._ns_calib_curve, self.ns_clamp, self.ns_continuous,
                                                terminal_adapter=self.terminal_adapter,
                                                terminal_start_scale=self._terminal_start_scale_value,
                                                prior_terminal_bridge=self.prior_terminal_bridge,
                                                virtual_prior_step=use_virtual_prior_step,
                                                )
                    elif use_fcp_lf:
                        from src.layer.fcp_lf import p_sample_loop_pe_fcp_lf
                        y_tile_seq = p_sample_loop_pe_fcp_lf(
                                                self.model, x_tile, x_mark_tile, y_0_hat_tile, gx_tile, y_T_mean_tile,
                                                self.model.num_timesteps,
                                                self.model.alphas, self.model.one_minus_alphas_bar_sqrt,
                                                self.model.alphas_cumprod, self.model.alphas_cumprod_sum,
                                                self.model.alphas_cumprod_prev, self.model.alphas_cumprod_sum_prev,
                                                self.model.betas_tilde, self.model.betas_bar,
                                                self.model.betas_tilde_m_1, self.model.betas_bar_m_1,
                                                patch_len=int(self.fcp_lf_patch_len),
                                                lowpass_kernel=int(self.fcp_lf_lowpass_kernel),
                                                strength=float(self.fcp_lf_strength),
                                                time_power=float(self.fcp_lf_time_power),
                                                clip_ratio=float(self.fcp_lf_clip_ratio),
                                                gate_tau=float(self.fcp_lf_gate_tau),
                                                gate_k=float(self.fcp_lf_gate_k),
                                                terminal_adapter=self.terminal_adapter,
                                                terminal_start_scale=self._terminal_start_scale_value,
                                                prior_terminal_bridge=self.prior_terminal_bridge,
                                                virtual_prior_step=use_virtual_prior_step,
                                                )
                    elif use_ncc:
                        from src.layer.noise_code_consistency import p_sample_loop_pe_ncc
                        y_tile_seq = p_sample_loop_pe_ncc(
                                                self.model, x_tile, x_mark_tile, y_0_hat_tile, gx_tile, y_T_mean_tile,
                                                self.model.num_timesteps,
                                                self.model.alphas, self.model.one_minus_alphas_bar_sqrt,
                                                self.model.alphas_cumprod, self.model.alphas_cumprod_sum,
                                                self.model.alphas_cumprod_prev, self.model.alphas_cumprod_sum_prev,
                                                self.model.betas_tilde, self.model.betas_bar,
                                                self.model.betas_tilde_m_1, self.model.betas_bar_m_1,
                                                patch_len=int(self.ncc_patch_len),
                                                strength=float(self.ncc_strength),
                                                start_ratio=float(self.ncc_start_ratio),
                                                time_power=float(self.ncc_time_power),
                                                lowpass_kernel=int(self.ncc_lowpass_kernel),
                                                clip_ratio=float(self.ncc_clip_ratio),
                                                gate_tau=float(self.ncc_gate_tau),
                                                gate_k=float(self.ncc_gate_k),
                                                terminal_adapter=self.terminal_adapter,
                                                terminal_start_scale=self._terminal_start_scale_value,
                                                prior_terminal_bridge=self.prior_terminal_bridge,
                                                virtual_prior_step=use_virtual_prior_step,
                                                )
                    elif use_eps_amp:
                        from src.layer.eps_amplitude_rescale import p_sample_loop_pe_eps_amp
                        y_tile_seq = p_sample_loop_pe_eps_amp(
                                                self.model, x_tile, x_mark_tile, y_0_hat_tile, gx_tile, y_T_mean_tile,
                                                self.model.num_timesteps,
                                                self.model.alphas, self.model.one_minus_alphas_bar_sqrt,
                                                self.model.alphas_cumprod, self.model.alphas_cumprod_sum,
                                                self.model.alphas_cumprod_prev, self.model.alphas_cumprod_sum_prev,
                                                self.model.betas_tilde, self.model.betas_bar,
                                                self.model.betas_tilde_m_1, self.model.betas_bar_m_1,
                                                patch_len=int(self.eps_amp_patch_len),
                                                lowpass_kernel=int(self.eps_amp_lowpass_kernel),
                                                strength=float(self.eps_amp_strength),
                                                start_ratio=float(self.eps_amp_start_ratio),
                                                time_power=float(self.eps_amp_time_power),
                                                scale_min=float(self.eps_amp_scale_min),
                                                scale_max=float(self.eps_amp_scale_max),
                                                gate_tau=float(self.eps_amp_gate_tau),
                                                gate_k=float(self.eps_amp_gate_k),
                                                terminal_adapter=self.terminal_adapter,
                                                terminal_start_scale=self._terminal_start_scale_value,
                                                prior_terminal_bridge=self.prior_terminal_bridge,
                                                virtual_prior_step=use_virtual_prior_step,
                                                )
                    elif use_patch_stc:
                        from src.layer.patch_stc import p_sample_loop_pe_patch_stc
                        y_tile_seq = p_sample_loop_pe_patch_stc(
                                                self.model, x_tile, x_mark_tile, y_0_hat_tile, gx_tile, y_T_mean_tile,
                                                self.model.num_timesteps,
                                                self.model.alphas, self.model.one_minus_alphas_bar_sqrt,
                                                self.model.alphas_cumprod, self.model.alphas_cumprod_sum,
                                                self.model.alphas_cumprod_prev, self.model.alphas_cumprod_sum_prev,
                                                self.model.betas_tilde, self.model.betas_bar,
                                                self.model.betas_tilde_m_1, self.model.betas_bar_m_1,
                                                mode=str(self.patch_stc_mode),
                                                patch_len=int(self.patch_stc_patch_len),
                                                n_bands=int(self.patch_stc_n_bands),
                                                spectral_strength=float(self.patch_stc_spectral_strength),
                                                mean_strength=float(self.patch_stc_mean_strength),
                                                gamma_min=float(self.patch_stc_gamma_min),
                                                gamma_max=float(self.patch_stc_gamma_max),
                                                time_min=float(self.patch_stc_time_min),
                                                time_max=float(self.patch_stc_time_max),
                                                time_power=float(self.patch_stc_time_power),
                                                var_beta=float(self.patch_stc_var_beta),
                                                var_min=float(self.patch_stc_var_min),
                                                mean_max_ratio=float(self.patch_stc_mean_max_ratio),
                                                energy_norm=str(self.patch_stc_energy_norm),
                                                center_mode=str(self.patch_stc_center_mode),
                                                preserve_dc=bool(self.patch_stc_preserve_dc),
                                                group_size=int(repeat_n),
                                                preserve_residual_energy=bool(
                                                    self.patch_stc_preserve_residual_energy
                                                ),
                                                gamma_pool=str(self.patch_stc_gamma_pool),
                                                gamma_log_deadband=float(
                                                    self.patch_stc_gamma_log_deadband
                                                ),
                                                gamma_confidence_prior=float(
                                                    self.patch_stc_gamma_confidence_prior
                                                ),
                                                gamma_confidence_z=float(
                                                    self.patch_stc_gamma_confidence_z
                                                ),
                                                spectral_strategy=str(
                                                    self.patch_stc_strategy
                                                ),
                                                band_layout=str(
                                                    self.patch_stc_band_layout
                                                ),
                                                time_adaptive=bool(
                                                    self.patch_stc_time_adaptive
                                                ),
                                                time_normalize=bool(
                                                    self.patch_stc_time_normalize
                                                ),
                                                variance_adaptive=bool(
                                                    self.patch_stc_variance_adaptive
                                                ),
                                                variance_normalize=bool(
                                                    self.patch_stc_variance_normalize
                                                ),
                                                differential_reference=str(
                                                    self.patch_stc_differential_reference
                                                ),
                                                high_frequency_ratio=float(
                                                    self.patch_stc_high_frequency_ratio
                                                ),
                                                snr_trigger_mode=str(
                                                    self.patch_stc_snr_trigger_mode
                                                ),
                                                snr_pool=str(
                                                    self.patch_stc_snr_pool
                                                ),
                                                snr_bias_threshold=float(
                                                    self.patch_stc_snr_bias_threshold
                                                ),
                                                snr_bias_scale=float(
                                                    self.patch_stc_snr_bias_scale
                                                ),
                                                snr_trigger_sidedness=str(
                                                    self.patch_stc_snr_trigger_sidedness
                                                ),
                                                snr_route_mode=str(
                                                    self.patch_stc_snr_route_mode
                                                ),
                                                snr_route_max_gain=float(
                                                    self.patch_stc_snr_route_max_gain
                                                ),
                                                snr_route_min_coherence=float(
                                                    self.patch_stc_snr_route_min_coherence
                                                ),
                                                snr_route_coherence_power=float(
                                                    self.patch_stc_snr_route_coherence_power
                                                ),
                                                var_ratio_cap=float(
                                                    self.patch_stc_var_ratio_cap
                                                ),
                                                terminal_adapter=self.terminal_adapter,
                                                terminal_start_scale=self._terminal_start_scale_value,
                                                prior_terminal_bridge=self.prior_terminal_bridge,
                                                virtual_prior_step=use_virtual_prior_step,
                                                )
                    elif use_patch_nsc:
                        from src.layer.patch_nsc import p_sample_loop_pe_patch_nsc
                        y_tile_seq = p_sample_loop_pe_patch_nsc(
                                                self.model, x_tile, x_mark_tile, y_0_hat_tile, gx_tile, y_T_mean_tile,
                                                self.model.num_timesteps,
                                                self.model.alphas, self.model.one_minus_alphas_bar_sqrt,
                                                self.model.alphas_cumprod, self.model.alphas_cumprod_sum,
                                                self.model.alphas_cumprod_prev, self.model.alphas_cumprod_sum_prev,
                                                self.model.betas_tilde, self.model.betas_bar,
                                                self.model.betas_tilde_m_1, self.model.betas_bar_m_1,
                                                self._patch_nsc_ref,
                                                patch_len=int(self.patch_nsc_patch_len),
                                                highpass_kernel=int(self.patch_nsc_highpass_kernel),
                                                gain=float(self.patch_nsc_gain),
                                                max_scale=float(self.patch_nsc_max_scale),
                                                start_ratio=float(self.patch_nsc_start_ratio),
                                                terminal_adapter=self.terminal_adapter,
                                                terminal_start_scale=self._terminal_start_scale_value,
                                                prior_terminal_bridge=self.prior_terminal_bridge,
                                                virtual_prior_step=use_virtual_prior_step,
                                                )
                    elif use_continuous_time_alignment:
                        from src.layer.continuous_time_alignment import (
                            p_sample_loop_pe_time_estimator,
                            p_sample_loop_pe_two_pass_time,
                        )
                        alignment_mode = str(
                            self.continuous_time_alignment_mode
                        ).strip().lower()
                        common_kwargs = dict(
                            time_strength=float(self.continuous_time_alignment_strength),
                            terminal_adapter=self.terminal_adapter,
                            terminal_start_scale=self._terminal_start_scale_value,
                            prior_terminal_bridge=self.prior_terminal_bridge,
                        )
                        common_args = (
                            self.model, x_tile, x_mark_tile, y_0_hat_tile,
                            gx_tile, y_T_mean_tile, self.model.num_timesteps,
                            self.model.alphas,
                            self.model.one_minus_alphas_bar_sqrt,
                            self.model.alphas_cumprod,
                            self.model.alphas_cumprod_sum,
                            self.model.alphas_cumprod_prev,
                            self.model.alphas_cumprod_sum_prev,
                            self.model.betas_tilde,
                            self.model.betas_bar,
                            self.model.betas_tilde_m_1,
                            self.model.betas_bar_m_1,
                        )
                        if alignment_mode == "two_pass":
                            y_tile_seq = p_sample_loop_pe_two_pass_time(
                                *common_args,
                                max_shift=float(self.continuous_time_alignment_max_shift),
                                **common_kwargs,
                            )
                        elif alignment_mode == "estimator":
                            estimator = getattr(
                                self, "continuous_time_estimator", None
                            )
                            if estimator is None:
                                raise RuntimeError(
                                    "continuous_time_estimator is not attached"
                                )
                            y_tile_seq = p_sample_loop_pe_time_estimator(
                                self.model, estimator,
                                *common_args[1:],
                                **common_kwargs,
                            )
                        else:
                            raise ValueError(
                                f"unknown continuous time mode: {alignment_mode}"
                            )
                    elif use_exposure_response:
                        from src.layer.exposure_response_alignment import (
                            p_sample_loop_pe_exposure_response,
                        )
                        response_steps_text = str(
                            getattr(self, "exposure_response_active_steps", "")
                        ).strip()
                        response_steps = None if not response_steps_text else [
                            int(part.strip())
                            for part in response_steps_text.split(",")
                            if part.strip()
                        ]
                        context_anchor_steps_text = str(
                            getattr(
                                self,
                                "exposure_response_context_anchor_steps",
                                "",
                            )
                        ).strip()
                        context_anchor_steps = (
                            []
                            if not context_anchor_steps_text
                            else [
                                int(part.strip())
                                for part in context_anchor_steps_text.split(",")
                                if part.strip()
                            ]
                        )
                        y_tile_seq = p_sample_loop_pe_exposure_response(
                                                self.model, x_tile, x_mark_tile, y_0_hat_tile, gx_tile, y_T_mean_tile,
                                                self.model.num_timesteps,
                                                self.model.alphas, self.model.one_minus_alphas_bar_sqrt,
                                                self.model.alphas_cumprod, self.model.alphas_cumprod_sum,
                                                self.model.alphas_cumprod_prev, self.model.alphas_cumprod_sum_prev,
                                                self.model.betas_tilde, self.model.betas_bar,
                                                self.model.betas_tilde_m_1, self.model.betas_bar_m_1,
                                                adapter=self.exposure_response_adapter,
                                                strength=float(self.exposure_response_strength),
                                                active_steps=response_steps,
                                                group_size=int(repeat_n),
                                                center_only=bool(int(self.exposure_response_center_only)),
                                                center_blend=float(self.exposure_response_center_blend),
                                                context_anchor_steps=context_anchor_steps,
                                                context_anchor_weight_last=float(getattr(self, "exposure_response_context_anchor_weight_last", 0.0)),
                                                context_anchor_weight_prior=float(getattr(self, "exposure_response_context_anchor_weight_prior", 0.0)),
                                                context_anchor_strength=float(getattr(self, "exposure_response_context_anchor_strength", 0.0)),
                                                terminal_adapter=self.terminal_adapter,
                                                terminal_start_scale=self._terminal_start_scale_value,
                                                prior_terminal_bridge=self.prior_terminal_bridge,
                                                virtual_prior_step=use_virtual_prior_step,
                                                )
                    elif use_rollout_crps_adapter:
                        from src.layer.rollout_crps_adapter import p_sample_loop_pe_rollout_adapter
                        rollout_steps = [
                            int(part.strip())
                            for part in str(self.rollout_crps_active_steps).split(",")
                            if part.strip()
                        ]
                        y_tile_seq = p_sample_loop_pe_rollout_adapter(
                                                self.model, x_tile, x_mark_tile, y_0_hat_tile, gx_tile, y_T_mean_tile,
                                                self.model.num_timesteps,
                                                self.model.alphas, self.model.one_minus_alphas_bar_sqrt,
                                                self.model.alphas_cumprod, self.model.alphas_cumprod_sum,
                                                self.model.alphas_cumprod_prev, self.model.alphas_cumprod_sum_prev,
                                                self.model.betas_tilde, self.model.betas_bar,
                                                self.model.betas_tilde_m_1, self.model.betas_bar_m_1,
                                                adapter=self.rollout_crps_adapter,
                                                adapter_strength=float(self.rollout_crps_adapter_strength),
                                                active_steps=rollout_steps,
                                                mc_strength=float(self.rollout_crps_mc_strength),
                                                terminal_adapter=self.terminal_adapter,
                                                terminal_start_scale=self._terminal_start_scale_value,
                                                prior_terminal_bridge=self.prior_terminal_bridge,
                                                virtual_prior_step=use_virtual_prior_step,
                                                )
                    elif use_rclr_v1:
                        from src.layer.rclr_v1 import p_sample_loop_pe_rclr
                        rclr_steps_text = str(getattr(self, "rclr_v1_active_steps", "")).strip()
                        rclr_active_steps = None if not rclr_steps_text else [
                            int(part.strip()) for part in rclr_steps_text.split(",") if part.strip()
                        ]
                        y_tile_seq = p_sample_loop_pe_rclr(
                                                self.model, x_tile, x_mark_tile, y_0_hat_tile, gx_tile, y_T_mean_tile,
                                                self.model.num_timesteps,
                                                self.model.alphas, self.model.one_minus_alphas_bar_sqrt,
                                                self.model.alphas_cumprod, self.model.alphas_cumprod_sum,
                                                self.model.alphas_cumprod_prev, self.model.alphas_cumprod_sum_prev,
                                                self.model.betas_tilde, self.model.betas_bar,
                                                self.model.betas_tilde_m_1, self.model.betas_bar_m_1,
                                                adapter=self.rclr_v1_adapter,
                                                strength=float(self.rclr_v1_strength),
                                                time_power=float(self.rclr_v1_time_power),
                                                time_floor=float(self.rclr_v1_time_floor),
                                                active_steps=rclr_active_steps,
                                                mc_strength=float(self.rclr_v1_mc_strength),
                                                mc_norm="channel",
                                                terminal_adapter=self.terminal_adapter,
                                                terminal_start_scale=self._terminal_start_scale_value,
                                                prior_terminal_bridge=self.prior_terminal_bridge,
                                                virtual_prior_step=use_virtual_prior_step,
                                                )
                    elif use_marginal_consistency:
                        from src.layer.marginal_consistent_sampling import (
                            p_sample_loop_pe_marginal_consistent,
                        )
                        mc_strength = (
                            float(self.trajectory_alignment_strength)
                            if use_trajectory_alignment else float(self.marginal_consistency_strength)
                        )
                        mc_norm = (
                            str(self.trajectory_alignment_norm)
                            if use_trajectory_alignment else str(self.marginal_consistency_norm)
                        )
                        mc_start_ratio = (
                            float(self.trajectory_alignment_start_ratio)
                            if use_trajectory_alignment else float(self.marginal_consistency_start_ratio)
                        )
                        mc_x0_smooth = (
                            float(self.trajectory_alignment_x0_smooth)
                            if use_trajectory_alignment else float(self.marginal_consistency_x0_smooth)
                        )
                        mc_time_power = (
                            float(self.trajectory_alignment_time_power)
                            if use_trajectory_alignment else float(self.marginal_consistency_time_power)
                        )
                        mc_final_x0_smooth = (
                            float(self.trajectory_alignment_final_x0_smooth)
                            if use_trajectory_alignment else float(self.marginal_consistency_final_x0_smooth)
                        )
                        y_tile_seq = p_sample_loop_pe_marginal_consistent(
                                                self.model, x_tile, x_mark_tile, y_0_hat_tile, gx_tile, y_T_mean_tile,
                                                self.model.num_timesteps,
                                                self.model.alphas, self.model.one_minus_alphas_bar_sqrt,
                                                self.model.alphas_cumprod, self.model.alphas_cumprod_sum,
                                                self.model.alphas_cumprod_prev, self.model.alphas_cumprod_sum_prev,
                                                self.model.betas_tilde, self.model.betas_bar,
                                                self.model.betas_tilde_m_1, self.model.betas_bar_m_1,
                                                strength=mc_strength,
                                                norm_mode=mc_norm,
                                                start_ratio=mc_start_ratio,
                                                x0_smooth=mc_x0_smooth,
                                                time_power=mc_time_power,
                                                final_x0_smooth=mc_final_x0_smooth,
                                                struct_lowpass_strength=float(self.marginal_consistency_struct_lowpass_strength),
                                                struct_lowpass_kernel=int(self.marginal_consistency_struct_lowpass_kernel),
                                                struct_acf_strength=float(self.marginal_consistency_struct_acf_strength),
                                                struct_acf_lag=int(self.marginal_consistency_struct_acf_lag),
                                                error_basis=getattr(self, "_marginal_error_basis", None),
                                                error_subspace_strength=float(self.marginal_consistency_error_subspace_strength),
                                                error_subspace_topk=int(self.marginal_consistency_error_subspace_topk),
                                                error_subspace_time_gate=bool(int(self.marginal_consistency_error_subspace_time_gate)),
                                                group_size=int(repeat_n),
                                                ensemble_strength=float(self.marginal_consistency_ensemble_strength),
                                                ensemble_mode=str(self.marginal_consistency_ensemble_mode),
                                                terminal_adapter=self.terminal_adapter,
                                                terminal_start_scale=self._terminal_start_scale_value,
                                                prior_terminal_bridge=self.prior_terminal_bridge,
                                                virtual_prior_step=use_virtual_prior_step,
                                                )
                    else:
                        y_tile_seq = sample_loop(self.model, x_tile, x_mark_tile, y_0_hat_tile, gx_tile, y_T_mean_tile,
                                                self.model.num_timesteps,
                                                self.model.alphas, self.model.one_minus_alphas_bar_sqrt,
                                                self.model.alphas_cumprod, self.model.alphas_cumprod_sum,
                                                self.model.alphas_cumprod_prev, self.model.alphas_cumprod_sum_prev,
                                                self.model.betas_tilde, self.model.betas_bar,
                                                self.model.betas_tilde_m_1, self.model.betas_bar_m_1,
                                                terminal_adapter=self.terminal_adapter,
                                                terminal_start_scale=self._terminal_start_scale_value,
                                                prior_terminal_bridge=self.prior_terminal_bridge,
                                                virtual_prior_step=use_virtual_prior_step,
                                                lowfreq_corrector_weight=(
                                                    float(self.lowfreq_corrector_weight)
                                                    if int(self.use_lowfreq_corrector) == 1 else 0.0
                                                ),
                                                lowfreq_corrector_kernel=int(self.lowfreq_corrector_kernel),
                                                lowfreq_corrector_start_ratio=float(self.lowfreq_corrector_start_ratio),
                                                lowfreq_corrector_anchor=str(self.lowfreq_corrector_anchor),
                                                temporal_eps_config=temporal_eps_config,
                                                )
                if use_patch_stc:
                    self._accumulate_patch_stc_runtime()
                gen_y = store_gen_y_at_step_t(config=self.model.args,
                                                config_diff=self.diffusion_config,
                                                idx=self.model.num_timesteps, y_tile_seq=y_tile_seq)
                gen_y_box.append(gen_y.detach().cpu())
            outputs = torch.concat(gen_y_box, dim=1)

            f_dim = -1 if self.args.features == 'MS' else 0
            
            outputs = outputs[:, :, -self.pred_len:, f_dim:] # B, S, O, N

            pred = outputs  # outputs.detach().cpu().numpy()  # .squeeze()

            preds.append(pred.detach().cpu()) # numberof_testbatch,  B, S, O, N
            # trues.append(true) # numberof_testbatch, B, T, N
            
        preds = torch.concat(preds, dim=1)
        if int(self.use_patch_stc) == 1:
            from src.layer.patch_stc import (
                calibrate_output_ensemble,
                resolve_output_anchor_lambda,
            )

            anchor_lambda = resolve_output_anchor_lambda(
                self.patch_stc_mode,
                self.patch_stc_output_anchor_lambda,
                prior_bridge_enabled=(
                    bool(self.use_prior_bridge)
                    and float(self.prior_bridge_weight) > 0.0
                ),
                prior_bridge_mode=self.prior_bridge_mode,
                distributional_lambda=(
                    self.patch_stc_distributional_anchor_lambda
                ),
            )
            anchor = y_0_hat_batch[:, -self.pred_len:, f_dim:].detach().cpu()
            preds = calibrate_output_ensemble(
                preds,
                anchor=anchor,
                spread_rho=float(self.patch_stc_output_spread_rho),
                anchor_lambda=anchor_lambda,
            )
            if self._patch_stc_output_calibration is not None:
                from src.layer.sssc_calibration import apply_sssc_calibration

                context = batch_x[:, :, f_dim:].detach().cpu()
                preds = apply_sssc_calibration(
                    preds,
                    anchor,
                    context,
                    self._patch_stc_output_calibration,
                )
        if float(self.output_recenter_strength) != 0.0:
            sample_mean = preds.mean(dim=1)
            anchor = y_0_hat_batch[:, -self.pred_len:, f_dim:].detach().cpu()
            delta = anchor - sample_mean
            kernel = max(1, int(self.output_recenter_kernel))
            if kernel > 1:
                pad_left = kernel // 2
                pad_right = kernel - 1 - pad_left
                delta_cf = delta.transpose(1, 2)
                delta = F.avg_pool1d(
                    F.pad(delta_cf, (pad_left, pad_right), mode="replicate"),
                    kernel_size=kernel,
                    stride=1,
                ).transpose(1, 2)
            max_ratio = float(self.output_recenter_max_ratio)
            if max_ratio > 0.0:
                hist = batch_x[:, -min(48, batch_x.shape[1]):, f_dim:].detach().cpu()
                max_abs = max_ratio * hist.std(dim=1, unbiased=False).clamp_min(EPS)
                delta = delta.clamp(-max_abs.unsqueeze(1), max_abs.unsqueeze(1))
            preds = preds + float(self.output_recenter_strength) * delta.unsqueeze(1)
        if int(self.use_ensemble_spread_calibration) == 1:
            sample_mean = preds.mean(dim=1)
            residual = preds - sample_mean.unsqueeze(1)
            corrected_mean = sample_mean
            anchor_lambda = float(self.ensemble_anchor_lambda)
            if anchor_lambda != 0.0:
                anchor = y_0_hat_batch[:, -self.pred_len:, f_dim:].detach().cpu()
                corrected_mean = sample_mean + anchor_lambda * (anchor - sample_mean)
            preds = corrected_mean.unsqueeze(1) + float(self.ensemble_spread_rho) * residual
        batch_y = batch_y[:, -self.pred_len:, f_dim:].to(self.device) # B, T, N

        outs = preds.permute(0, 2, 3, 1)
        assert (outs.shape[1], outs.shape[2], outs.shape[3]) == (self.pred_len, self.dataset.num_features, self.diffusion_config.testing.n_z_samples)
        return outs, batch_y

    def _val(self):
        if int(self.use_terminal_adapter) == 1 and self.terminal_adapter is not None:
            self._terminal_val_gaps = []
        val_result = super()._val()
        gaps = getattr(self, "_terminal_val_gaps", None)
        if int(self.use_terminal_adapter) == 1 and self.terminal_adapter is not None and gaps:
            before = float(np.mean([x[0] for x in gaps]))
            after = float(np.mean([x[1] for x in gaps]))
            reduction = 0.0 if before <= 0 else (before - after) / before * 100.0
            self._run_print(f"terminal_gap_before: {before:.6f}")
            self._run_print(f"terminal_gap_after:  {after:.6f}")
            self._run_print(f"gap_reduction:       {reduction:.2f}%")
        return val_result

    def run(self, seed=42) -> Dict[str, float]:
        
        if self._use_wandb() and not self._init_wandb(self.project, seed): return {}
        
        self._setup_run(seed)
        # _check_run_exist also (re)creates the run dir and writes args.json.
        ckpt_exists = self._check_run_exist(seed)
        if ckpt_exists and self.no_resume:
            # code-iteration mode: ignore the stale checkpoint and train fresh.
            # (The run folder is keyed by hyperparameters, not by source code, so
            #  without this a code-only change would resume the old weights.)
            self._run_print("[no_resume] existing checkpoint ignored -> training from scratch.")
        elif ckpt_exists:
            self._resume_run(seed)

        self._run_print(f"run : {self.current_run} in seed: {seed}")

        parameter_tables, model_parameters_num = count_parameters(self.model)
        self._run_print(f"parameter_tables: {parameter_tables}")
        self._run_print(f"model parameters: {model_parameters_num}")

        if self._use_wandb():
            wandb.run.summary["parameters"] = model_parameters_num

        # print("Pretrain ....")
        # self.pretrain()
        
        
        # for resumable reproducibility_
        while self.current_epoch < self.epochs:
            epoch_start_time = time.time()
            if self.early_stopper.early_stop is True:
                self._run_print(
                    f"val loss no decreased for patience={self.patience} epochs,  early stopping ...."
                )
                break

            # for resumable reproducibility
            reproducible(seed + self.current_epoch)
            train_losses = self._train()
            self._run_print(
                "Epoch: {} cost time: {}s".format(
                    self.current_epoch + 1, time.time() - epoch_start_time
                )
            )
            self._run_print(f"Traininng loss : {np.mean(train_losses)}")

            val_result = self._val()
            test_result = self._test()

            self.current_epoch = self.current_epoch + 1
            self.early_stopper(
                val_result['crps'],
                model={
                    'model': self.model,
                    'cond_pred_model': self.cond_pred_model,
                    'cond_pred_model_g': self.cond_pred_model_g,
                    'terminal_adapter': self.terminal_adapter,
                    'prior_terminal_bridge': self.prior_terminal_bridge,
                    'mean_corrector': self.mean_corrector,
                },
            )

            self._save_run_check_point(seed)

            if self._use_wandb():
                wandb.log({'training_loss' : np.mean(train_losses)}, step=self.current_epoch)
                wandb.log( {f"val_{k}": v for k, v in val_result.items()}, step=self.current_epoch)
                # wandb.log( {f"test_{k}": v for k, v in test_result.items()}, step=self.current_epoch)

            # self.scheduler.step()

        self._load_best_model()
        best_test_result = self._test()
        # write ONLY the final (best-model) test metrics to result.txt
        self._write_result_file(seed, best_test_result)
        if self._use_wandb():
            for k, v in best_test_result.items(): wandb.run.summary[f"best_test_{k}"] = v

        if self._use_wandb():  wandb.finish()
        return best_test_result



if __name__ == "__main__":
    import fire
    # torch.multiprocessing.set_start_method('spawn')# good solution !!!!
    fire.Fire(NsDiffForecast)
