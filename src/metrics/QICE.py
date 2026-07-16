from __future__ import annotations

import numpy as np
import torch
from torchmetrics import Metric

class QICE(Metric):
    def __init__(
        self,
        n_bins: int = 10,
        n_leads: int | None = None,
        dist_sync_on_step=False,
    ):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        if int(n_bins) < 2:
            raise ValueError("n_bins must be at least 2")
        if n_leads is not None and int(n_leads) < 1:
            raise ValueError("n_leads must be positive when provided")
        self.n_bins = int(n_bins)
        self.n_leads = None if n_leads is None else int(n_leads)
        # Add states for each quantile's coverage ratio
        self.add_state(
            "quantile_bin_counts",
            default=torch.zeros(self.n_bins, dtype=torch.long),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "total_samples", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum"
        )
        self.add_state(
            "below_ensemble_count",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "above_ensemble_count",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )
        if self.n_leads is not None:
            self.add_state(
                "lead_quantile_bin_counts",
                default=torch.zeros(self.n_leads, self.n_bins, dtype=torch.long),
                dist_reduce_fx="sum",
            )
            self.add_state(
                "lead_total_samples",
                default=torch.zeros(self.n_leads, dtype=torch.long),
                dist_reduce_fx="sum",
            )
        
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        Update the metric with the predictions and targets.
        Args:
            preds: Tensor of shape (N, S) containing generated predictions
            targets: Tensor of shape (N, 1) containing ground truth values
        """
        # print(preds[0, :, 0, :], targets[0, :, 0])
        
        if preds.ndim != 4:
            raise ValueError(
                "preds must have shape (batch, horizon, channels, samples); "
                f"got {tuple(preds.shape)}"
            )
        if targets.shape != preds.shape[:-1]:
            raise ValueError(
                "targets must match preds without the sample dimension; "
                f"got {tuple(targets.shape)} and {tuple(preds.shape)}"
            )
        batch, horizon, channels, samples = preds.shape
        if self.n_leads is not None and horizon != self.n_leads:
            raise ValueError(
                f"preds horizon {horizon} does not match configured n_leads={self.n_leads}"
            )

        preds = preds.reshape(-1, samples)  # (B * O * N, S)
        targets = targets.reshape(-1)  # (B * O * N,)

        preds_np = preds.cpu().numpy()  # Shape (N, S)
        targets_np = targets.detach().cpu().numpy()
        
        # Generate quantiles based on the number of bins
        quantile_list = np.arange(self.n_bins + 1) * (100 / self.n_bins)
        
        # Calculate the quantiles for the predicted values
        y_pred_quantiles = np.percentile(preds_np, q=quantile_list, axis=1)  # Shape (n_bins+1, N)
        
        # Calculate which quantile interval the true target belongs to
        quantile_membership_array = ((targets_np - y_pred_quantiles) > 0).astype(int)  # Shape (n_bins+1, N)
        y_true_quantile_membership = quantile_membership_array.sum(axis=0)  # Shape (N,)
        
        # Count the number of targets in each bin
        y_true_quantile_bin_count = np.array(
            [(y_true_quantile_membership == v).sum() for v in np.arange(self.n_bins + 2)]  # Shape (n_bins+2,)
        )
        # Preserve outside-ensemble tail counts for diagnostics, while folding
        # them into the edge rank bins for the standard QICE definition.
        self.below_ensemble_count += int((targets_np < y_pred_quantiles[0]).sum())
        self.above_ensemble_count += int((targets_np > y_pred_quantiles[-1]).sum())
        y_true_quantile_bin_count[1] += y_true_quantile_bin_count[0]
        y_true_quantile_bin_count[-2] += y_true_quantile_bin_count[-1]
        y_true_quantile_bin_count_ = y_true_quantile_bin_count[1:-1]  # Exclude first and last bin
        
        # Update the quantile bin counts for each update
        self.quantile_bin_counts += torch.as_tensor(
            y_true_quantile_bin_count_, device=self.device, dtype=torch.long
        )
        self.total_samples += preds.size(0)

        if self.n_leads is not None:
            memberships = y_true_quantile_membership.reshape(batch, horizon, channels)
            for lead in range(horizon):
                raw = np.bincount(
                    memberships[:, lead, :].reshape(-1), minlength=self.n_bins + 2
                )
                raw[1] += raw[0]
                raw[-2] += raw[-1]
                folded = raw[1:-1]
                self.lead_quantile_bin_counts[lead] += torch.as_tensor(
                    folded, device=self.device, dtype=torch.long
                )
                self.lead_total_samples[lead] += int(batch * channels)
        
    def compute(self):
        """
        Compute the mean absolute rank-bin coverage error.
        Returns:
            The QICE score as a float.
        """
        # Normalize the counts by the total number of samples
        
        
        y_true_ratio_by_bin = self.quantile_bin_counts.float() / self.total_samples.clamp_min(1)
        # print(self.total_samples,self.quantile_bin_counts )
        # print(y_true_ratio_by_bin.shape, torch.sum(y_true_ratio_by_bin),  torch.abs(
        #     torch.sum(y_true_ratio_by_bin) - 1))
        assert torch.abs(
            torch.sum(y_true_ratio_by_bin) - 1) < 1e-5, "Sum of quantile coverage ratios shall be 1!"
        qice_coverage_ratio = torch.abs(torch.ones(self.n_bins) / self.n_bins - y_true_ratio_by_bin).mean()
        return qice_coverage_ratio

    def diagnostics(self):
        """Return JSON-serializable rank-histogram diagnostics."""

        total = int(self.total_samples.detach().cpu())
        safe_total = max(total, 1)
        counts = self.quantile_bin_counts.detach().cpu().to(torch.float64)
        ratios = counts / safe_total
        target = torch.full_like(ratios, 1.0 / self.n_bins)
        result = {
            "schema_version": 1,
            "n_bins": self.n_bins,
            "total_samples": total,
            "bin_counts": [int(value) for value in counts.tolist()],
            "bin_ratios": [float(value) for value in ratios.tolist()],
            "qice": float((ratios - target).abs().mean()),
            "rank_total_variation": float(0.5 * (ratios - target).abs().sum()),
            "left_outside_ensemble_rate": float(
                int(self.below_ensemble_count.detach().cpu()) / safe_total
            ),
            "right_outside_ensemble_rate": float(
                int(self.above_ensemble_count.detach().cpu()) / safe_total
            ),
        }
        if self.n_leads is not None:
            lead_counts = self.lead_quantile_bin_counts.detach().cpu().to(torch.float64)
            lead_totals = self.lead_total_samples.detach().cpu().to(torch.float64)
            lead_ratios = lead_counts / lead_totals.clamp_min(1).unsqueeze(1)
            lead_target = torch.full_like(lead_ratios, 1.0 / self.n_bins)
            lead_qice = (lead_ratios - lead_target).abs().mean(dim=1)
            result["per_lead"] = [
                {
                    "lead_index": int(index),
                    "horizon_step": int(index + 1),
                    "total_samples": int(lead_totals[index]),
                    "bin_ratios": [float(value) for value in lead_ratios[index].tolist()],
                    "qice": float(lead_qice[index]),
                }
                for index in range(self.n_leads)
            ]
        return result
