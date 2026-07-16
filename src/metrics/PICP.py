from __future__ import annotations

# import torch
# from torchmetrics import Metric

# class PICP(Metric):
#     def __init__(self, low_percentile: int = 5, high_percentile: int = 95, dist_sync_on_step=False):
#         super().__init__(dist_sync_on_step=dist_sync_on_step)
#         self.low_percentile = low_percentile
#         self.high_percentile = high_percentile
#         self.add_state("coverage", default=torch.tensor(0.0), dist_reduce_fx="sum")
#         self.add_state("total_samples", default=torch.tensor(0), dist_reduce_fx="sum")

#     def update(self, all_gen_y: torch.Tensor, y_true: torch.Tensor ):
#         all_gen_y = all_gen_y.view(-1, all_gen_y.size(3))  # Reshape to (B * O * N, S)
#         y_true = y_true.view(-1)  # Reshape to (B * O * N,)

#         low, high = self.low_percentile, self.high_percentile
#         CI_y_pred = torch.percentile(all_gen_y.squeeze(), q=torch.tensor([low, high]).float(), dim=1)
#         y_in_range = (y_true >= CI_y_pred[0]) & (y_true <= CI_y_pred[1])
        
        
#         coverage = y_in_range.float().mean()
#         self.coverage += coverage
#         self.total_samples += y_true.size(0)

#     def compute(self):
#         return self.coverage / self.total_samples


import torch
from torchmetrics import Metric


class PICP(Metric):
    def __init__(
        self,
        low_percentile: int = 5,
        high_percentile: int = 95,
        n_leads: int | None = None,
        dist_sync_on_step=False,
    ):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.low_percentile = low_percentile
        self.high_percentile = high_percentile
        if not 0 <= int(low_percentile) < int(high_percentile) <= 100:
            raise ValueError("percentiles must satisfy 0 <= low < high <= 100")
        if n_leads is not None and int(n_leads) < 1:
            raise ValueError("n_leads must be positive when provided")
        self.n_leads = None if n_leads is None else int(n_leads)
        self.add_state("coverage", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total_samples", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("interval_width_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("ensemble_std_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        if self.n_leads is not None:
            self.add_state(
                "lead_coverage",
                default=torch.zeros(self.n_leads, dtype=torch.float64),
                dist_reduce_fx="sum",
            )
            self.add_state(
                "lead_total_samples",
                default=torch.zeros(self.n_leads, dtype=torch.long),
                dist_reduce_fx="sum",
            )
            self.add_state(
                "lead_interval_width_sum",
                default=torch.zeros(self.n_leads, dtype=torch.float64),
                dist_reduce_fx="sum",
            )
            self.add_state(
                "lead_ensemble_std_sum",
                default=torch.zeros(self.n_leads, dtype=torch.float64),
                dist_reduce_fx="sum",
            )

    def update(self, all_gen_y: torch.Tensor, y_true: torch.Tensor):
        # Reshape to (B * O * N, S)
        if all_gen_y.ndim != 4:
            raise ValueError(
                "all_gen_y must have shape (batch, horizon, channels, samples); "
                f"got {tuple(all_gen_y.shape)}"
            )
        batch, horizon, channels, samples = all_gen_y.shape
        if self.n_leads is not None and horizon != self.n_leads:
            raise ValueError(
                f"forecast horizon {horizon} does not match configured n_leads={self.n_leads}"
            )
        if y_true.shape != all_gen_y.shape[:-1]:
            raise ValueError(
                "all_gen_y and y_true describe different numbers or shapes of forecast "
                f"elements ({tuple(all_gen_y.shape)} vs {tuple(y_true.shape)})"
            )
        shaped_predictions = all_gen_y.detach().cpu()
        shaped_truth = y_true.detach().cpu()
        all_gen_y = shaped_predictions.reshape(-1, samples)
        y_true = shaped_truth.reshape(-1)

        # Compute the low and high percentiles using torch.quantile
        low, high = self.low_percentile, self.high_percentile
        quantiles = torch.tensor(
            [low / 100.0, high / 100.0],
            dtype=all_gen_y.dtype,
            device=all_gen_y.device,
        )
        CI_y_pred = torch.quantile(all_gen_y, quantiles, dim=1)
        
        # Determine whether the true values are within the prediction intervals
        y_in_range = (y_true >= CI_y_pred[0]) & (y_true <= CI_y_pred[1])
        interval_width = CI_y_pred[1] - CI_y_pred[0]
        ensemble_std = all_gen_y.std(dim=1, unbiased=False)
        
        # Accumulate the number of covered forecast elements.  The previous
        # implementation accumulated a per-batch mean and then divided it by
        # the number of elements, which made PICP depend on batch boundaries
        # and usually shrank it by several orders of magnitude.
        self.coverage += y_in_range.sum().to(
            device=self.coverage.device, dtype=self.coverage.dtype
        )
        self.total_samples += y_true.size(0)
        self.interval_width_sum += interval_width.sum().to(
            device=self.interval_width_sum.device,
            dtype=self.interval_width_sum.dtype,
        )
        self.ensemble_std_sum += ensemble_std.sum().to(
            device=self.ensemble_std_sum.device,
            dtype=self.ensemble_std_sum.dtype,
        )

        if self.n_leads is not None:
            covered_by_lead = y_in_range.reshape(batch, horizon, channels)
            width_by_lead = interval_width.reshape(batch, horizon, channels)
            std_by_lead = ensemble_std.reshape(batch, horizon, channels)
            self.lead_coverage += covered_by_lead.sum(dim=(0, 2)).to(
                device=self.lead_coverage.device, dtype=self.lead_coverage.dtype
            )
            self.lead_total_samples += torch.full(
                (horizon,),
                batch * channels,
                device=self.lead_total_samples.device,
                dtype=self.lead_total_samples.dtype,
            )
            self.lead_interval_width_sum += width_by_lead.sum(dim=(0, 2)).to(
                device=self.lead_interval_width_sum.device,
                dtype=self.lead_interval_width_sum.dtype,
            )
            self.lead_ensemble_std_sum += std_by_lead.sum(dim=(0, 2)).to(
                device=self.lead_ensemble_std_sum.device,
                dtype=self.lead_ensemble_std_sum.dtype,
            )

    def compute(self):
        return self.coverage / self.total_samples.clamp_min(1)

    def diagnostics(self):
        """Return JSON-serializable coverage and spread diagnostics."""

        total = int(self.total_samples.detach().cpu())
        safe_total = max(total, 1)
        result = {
            "schema_version": 1,
            "low_percentile": int(self.low_percentile),
            "high_percentile": int(self.high_percentile),
            "total_samples": total,
            "coverage": float(self.coverage.detach().cpu()) / safe_total,
            "mean_interval_width": float(self.interval_width_sum.detach().cpu())
            / safe_total,
            "mean_ensemble_std": float(self.ensemble_std_sum.detach().cpu())
            / safe_total,
        }
        if self.n_leads is not None:
            totals = self.lead_total_samples.detach().cpu().to(torch.float64)
            safe = totals.clamp_min(1)
            coverage = self.lead_coverage.detach().cpu() / safe
            widths = self.lead_interval_width_sum.detach().cpu() / safe
            stds = self.lead_ensemble_std_sum.detach().cpu() / safe
            result["per_lead"] = [
                {
                    "lead_index": int(index),
                    "horizon_step": int(index + 1),
                    "total_samples": int(totals[index]),
                    "coverage": float(coverage[index]),
                    "mean_interval_width": float(widths[index]),
                    "mean_ensemble_std": float(stds[index]),
                }
                for index in range(self.n_leads)
            ]
        return result
