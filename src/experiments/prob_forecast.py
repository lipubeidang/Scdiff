# import codecs
from dataclasses import asdict, dataclass
import datetime
import hashlib
import importlib
import json
import os
import random
import time
from typing import Dict, List, Type, Union

import numpy as np
import pandas as pd
import torch
from torchmetrics import MeanAbsoluteError, MeanSquaredError, MetricCollection
from tqdm import tqdm
from torch.nn import MSELoss, L1Loss
from torch.optim import *
from torch_timeseries.scaler import *
from src.metrics import CRPS, CRPSSum, QICE, PICP
from src.metrics import ProbMAE, ProbMSE, ProbRMSE

from torch_timeseries.utils.model_stats import count_parameters
from torch_timeseries.utils.early_stop import EarlyStopping
from torch_timeseries.utils.parse_type import parse_type
from torch_timeseries.utils.reproduce import reproducible
from torch_timeseries.core import TimeSeriesDataset, BaseIrrelevant, BaseRelevant
from torch_timeseries.dataloader import SlidingWindowTS, ETTHLoader, ETTMLoader
from torch_timeseries.experiments import ForecastExp
from torch_timeseries.utils import asdict_exc
import torch.multiprocessing as mp

try:
    import wandb
except:
    print("Warning: wandb is not installed, some funtionality may not work.")



def update_metrics(preds, truths, metrics):
    """Function to update metrics in a separate process."""
    metrics.update(preds, truths)


@dataclass
class ProbForecastExp(ForecastExp):
    loss_func_type : str = 'mse'
    epochs : int = 10
    metric_workers : int = 0
    fast_val : bool = True
    fast_test : bool = True
    
    def _init_metrics(self):
        self.metrics = MetricCollection(
            metrics={
                "crps": CRPS(),
                "crps_sum": CRPSSum(),
                "qice": QICE(n_leads=int(self.pred_len)),
                "picp": PICP(n_leads=int(self.pred_len)),
                "mse": ProbMSE(),
                "mae":ProbMAE(),
                "rmse": ProbRMSE(),
            }
        )
        self.metrics.to("cpu")
        if int(self.metric_workers) > 0:
            ctx = mp.get_context("spawn")  # Options: 'fork', 'spawn', 'forkserver'
            self.task_pool = ctx.Pool(processes=int(self.metric_workers))
        else:
            self.task_pool = None

    def _init_dataset(self):
        dataset_type = self.dataset_type.strip()
        dataset_cls = globals().get(dataset_type)
        if dataset_cls is None:
            local_datasets = {
                "GaussianNS": "src.datasets.gaussian_ns",
                "GaussianNS1": "src.datasets.gaussian_ns1",
                "GaussianNS2": "src.datasets.gaussian_ns2",
            }
            module_name = local_datasets.get(
                dataset_type, f"torch_timeseries.dataset.{dataset_type}"
            )
            module = importlib.import_module(module_name)
            dataset_cls = getattr(module, dataset_type)
        self.dataset: TimeSeriesDataset = dataset_cls(root=self.data_path)

    def _train(self):
        with torch.enable_grad(), tqdm(total=len(self.train_loader.dataset)) as progress_bar:
            self.model.train()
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
                self.model_optim.zero_grad()
                pred, true = self._process_train_batch(
                    batch_x, batch_y, batch_x_date_enc, batch_y_date_enc
                )
                if self.invtrans_loss:
                    pred = self.scaler.inverse_transform(pred)
                    true = origin_y
                loss = self.loss_func(pred, true)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )
                
                progress_bar.update(batch_x.size(0))
                
                train_loss.append(loss.item())
                progress_bar.set_postfix(
                    loss=loss.item(),
                    lr=self.model_optim.param_groups[0]["lr"],
                    epoch=self.current_epoch,
                    refresh=True,
                )
                self.model_optim.step()

            return train_loss
    def _process_train_batch(
        self,
        batch_x,
        batch_y,
        batch_origin_x,
        batch_origin_y,
        batch_x_date_enc,
        batch_y_date_enc,
    ):
        # inputs:
        # batch_x:  (B, T, N)
        # batch_y:  (B, Steps,T)
        # batch_x_date_enc:  (B, T, N)
        # batch_y_date_enc:  (B, T, Steps)

        # outputs:
        # pred: (B, O, N)
        # label:  (B,O,N)
        # for single step you should output (B, N)
        # for multiple steps you should output (B, O, N)
        raise NotImplementedError()

    def _process_val_batch(
        self,
        batch_x,
        batch_origin_x,
        batch_x_date_enc,
        batch_y_date_enc,
    ):
        # inputs:
        # batch_x:  (B, T, N)
        # batch_y:  (B, Steps,T)
        # batch_x_date_enc:  (B, T, N)
        # batch_y_date_enc:  (B, T, Steps)

        # outputs:
        # pred: (B, O, N)
        # label:  (B,O,N)
        # for single step you should output (B, N)
        # for multiple steps you should output (B, O, N)
        raise NotImplementedError()




    def _evaluate(self, dataloader):
        # NsDiff owns several independently constructed modules.  eval() is
        # required for each one; inference_mode disables autograd globally.
        for name in (
            "model",
            "cond_pred_model",
            "cond_pred_model_g",
            "terminal_adapter",
            "prior_terminal_bridge",
            "mean_corrector",
        ):
            module = getattr(self, name, None)
            if isinstance(module, torch.nn.Module):
                module.eval()
        self.metrics.reset()
        crps_a_sum = 0.0
        crps_d_sum = 0.0
        sample_std_sum = 0.0
        ensemble_mean_abs_sum = 0.0
        probabilistic_element_count = 0
        with torch.inference_mode(), tqdm(
            total=len(dataloader.dataset)
        ) as progress_bar:
            for batch_x, batch_y, origin_x, origin_y, batch_x_date_enc, batch_y_date_enc in dataloader:
                origin_x = origin_x.to(self.device)
                origin_y = origin_y.to(self.device)
                batch_x = batch_x.to(self.device).float()
                batch_y = batch_y.to(self.device).float()
                batch_x_date_enc = batch_x_date_enc.to(self.device).float()
                batch_y_date_enc = batch_y_date_enc.to(self.device).float()
                preds, truths = self._process_val_batch(
                    batch_x, batch_y, batch_x_date_enc, batch_y_date_enc
                )
                if self.invtrans_loss:
                    preds = self.scaler.inverse_transform(preds)
                    truths = origin_y

                # Update the one parent MetricCollection in deterministic
                # dataloader order; spawned workers only mutate pickled copies.
                self.metrics.update(
                    preds.contiguous().detach().cpu(),
                    truths.contiguous().detach().cpu(),
                )
                preds_cpu = preds.contiguous().detach().cpu()
                truths_cpu = truths.contiguous().detach().cpu()
                sample_count = int(preds_cpu.shape[-1])
                element_count = int(truths_cpu.numel())
                ordered = preds_cpu.sort(dim=-1).values
                coeff = torch.arange(
                    1,
                    sample_count + 1,
                    dtype=ordered.dtype,
                    device=ordered.device,
                )
                coeff = 2.0 * coeff - float(sample_count) - 1.0
                crps_a_sum += float(
                    (preds_cpu - truths_cpu.unsqueeze(-1)).abs().sum()
                    / float(sample_count)
                )
                crps_d_sum += float(
                    (ordered * coeff).sum()
                    / float(sample_count * sample_count)
                )
                sample_std_sum += float(
                    preds_cpu.std(dim=-1, unbiased=False).sum()
                )
                ensemble_mean_abs_sum += float(
                    (preds_cpu.mean(dim=-1) - truths_cpu).abs().sum()
                )
                probabilistic_element_count += element_count
                progress_bar.update(batch_x.shape[0])

        result = {name: float(metric.compute()) for name, metric in self.metrics.items()}
        safe_count = max(probabilistic_element_count, 1)
        result.update(
            {
                "crps_a": crps_a_sum / safe_count,
                "crps_d": crps_d_sum / safe_count,
                "crps_fast": (crps_a_sum - crps_d_sum) / safe_count,
                "mean_sample_std": sample_std_sum / safe_count,
                "ensemble_mean_mae": ensemble_mean_abs_sum / safe_count,
            }
        )
        metric_diagnostics = {
            name: metric.diagnostics()
            for name, metric in self.metrics.items()
            if callable(getattr(metric, "diagnostics", None))
        }
        distribution_diagnostics = {"schema_version": 1, **metric_diagnostics}
        qice_by_lead = metric_diagnostics.get("qice", {}).get("per_lead")
        picp_by_lead = metric_diagnostics.get("picp", {}).get("per_lead")
        if qice_by_lead is not None and picp_by_lead is not None:
            if len(qice_by_lead) != len(picp_by_lead):
                raise RuntimeError(
                    "QICE and PICP per-lead diagnostics disagree in length"
                )
            distribution_diagnostics["by_lead"] = [
                {
                    **qice_row,
                    "picp": picp_row["coverage"],
                    "interval_width": picp_row["mean_interval_width"],
                    "ensemble_std": picp_row["mean_ensemble_std"],
                }
                for qice_row, picp_row in zip(qice_by_lead, picp_by_lead)
            ]
        self._last_distribution_diagnostics = distribution_diagnostics
        return result
    
    
    def _init_data_loader(self, shuffle=True, fast_test=None, fast_val=None):
        if fast_test is None:
            fast_test = self.fast_test
        if fast_val is None:
            fast_val = self.fast_val
        
        self._init_dataset()
        
        self.scaler = parse_type(self.scaler_type, globals=globals())()
        if self.dataset_type[0:3] == "ETT":
            if self.dataset_type[0:4] == "ETTh":
                self.dataloader = ETTHLoader(
                    self.dataset,
                    self.scaler,
                    window=self.windows,
                    horizon=self.horizon,
                    steps=self.pred_len,
                    shuffle_train=shuffle,
                    freq=self.dataset.freq,
                    batch_size=self.batch_size,
                    num_worker=self.num_worker,
                    fast_test=fast_test,
                    fast_val=fast_val,
                )
            elif  self.dataset_type[0:4] == "ETTm":
                self.dataloader = ETTMLoader(
                    self.dataset,
                    self.scaler,
                    window=self.windows,
                    horizon=self.horizon,
                    steps=self.pred_len,
                    shuffle_train=shuffle,
                    freq=self.dataset.freq,
                    batch_size=self.batch_size,
                    num_worker=self.num_worker,
                    fast_test=fast_test,
                    fast_val=fast_val,
                )
        else:
            self.dataloader = SlidingWindowTS(
                self.dataset,
                self.scaler,
                window=self.windows,
                horizon=self.horizon,
                steps=self.pred_len,
                scale_in_train=True,
                shuffle_train=shuffle,
                freq=self.dataset.freq,
                batch_size=self.batch_size,
                train_ratio=self.train_ratio,
                test_ratio=self.test_ratio,
                num_worker=self.num_worker,
                fast_test=fast_test,
                fast_val=fast_val,
            )

        self.train_loader, self.val_loader, self.test_loader = (
            self.dataloader.train_loader,
            self.dataloader.val_loader,
            self.dataloader.test_loader,
        )
        self.train_steps = len(self.train_loader.dataset)
        self.val_steps = len(self.val_loader.dataset)
        self.test_steps = len(self.test_loader.dataset)

        print(f"train steps: {self.train_steps}")
        print(f"val steps: {self.val_steps}")
        print(f"test steps: {self.test_steps}")
        

    def _test(self) -> Dict[str, float]:
        print("Testing .... ")
        test_result = self._evaluate(self.test_loader)

        # if self._use_wandb():
        #     import wandb
        #     result = {}
        #     for name, metric_value in test_result.items():
        #         wandb.run.summary["test_" + name] = metric_value
        #         result["test_" + name] = metric_value
        #     wandb.log(result, step=self.current_epoch)

        self._run_print(f"test_results: {test_result}")
        return test_result

    def _val(self):
        print("Validating .... ")
        val_result = self._evaluate(self.val_loader)

        # # log to wandb
        # if self._use_wandb():
        #     import wandb
        #     result = {}
        #     for name, metric_value in val_result.items():
        #         wandb.run.summary["val_" + name] = metric_value
        #         result["val_" + name] = metric_value
        #     wandb.log(result, step=self.current_epoch)

        self._run_print(f"vali_results: {val_result}")
        return val_result

    # def _train(self):
    #     with torch.enable_grad(), tqdm(total=len(self.train_loader.dataset)) as progress_bar:
    #         self.model.train()
    #         train_loss = []
    #         for i, (
    #             batch_x,
    #             batch_y,
    #             origin_x,
    #             origin_y,
    #             batch_x_date_enc,
    #             batch_y_date_enc,
    #         ) in enumerate(self.train_loader):
    #             start = time.time()
    #             origin_y = origin_y.to(self.device)
    #             self.model_optim.zero_grad()
                
    #             origin_x = origin_x.to(self.device)
    #             origin_y = origin_y.to(self.device)
    #             batch_x = batch_x.to(self.device).float()
    #             batch_y = batch_y.to(self.device).float()
    #             batch_x_date_enc = batch_x_date_enc.to(self.device).float()
    #             batch_y_date_enc = batch_y_date_enc.to(self.device).float()

                
    #             pred, true = self._process_train_batch(
    #                 batch_x, batch_y, batch_x_date_enc, batch_y_date_enc
    #             )
    #             if self.invtrans_loss:
    #                 pred = self.scaler.inverse_transform(pred)
    #                 true = origin_y
    #             loss = self.loss_func(pred, true)
    #             loss.backward()

    #             torch.nn.utils.clip_grad_norm_(
    #                 self.model.parameters(), self.max_grad_norm
    #             )
    #             progress_bar.update(batch_x.size(0))
    #             train_loss.append(loss.item())
    #             progress_bar.set_postfix(
    #                 loss=loss.item(),
    #                 lr=self.model_optim.param_groups[0]["lr"],
    #                 epoch=self.current_epoch,
    #                 refresh=True,
    #             )
    #             self.model_optim.step()

    #         return train_loss

    def _check_run_exist(self, seed: str):
        if not os.path.exists(self.run_save_dir):
            os.makedirs(self.run_save_dir)
            print(f"Creating running results saving dir: '{self.run_save_dir}'.")
        else:
            print(f"result directory exists: {self.run_save_dir}")
        with open(
            os.path.join(self.run_save_dir, "args.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=4)

        exists = os.path.exists(self.run_checkpoint_filepath)
        return exists

    def _load_best_model(self):
        self.model.load_state_dict(
            torch.load(self.best_checkpoint_filepath, map_location=self.device)
        )

    def _run_print(self, *args, **kwargs):
        time = (
            "["
            + str(datetime.datetime.now() + datetime.timedelta(hours=8))[:19]
            + "] -"
        )
        print(*args, **kwargs)
        with open(os.path.join(self.run_save_dir, "output.log"), "a+") as f:
            print(time, *args, flush=True, file=f)

    def _resume_run(self, seed):
        # only train loader rshould be checkedpoint to keep the validation and test consistency
        run_checkpoint_filepath = os.path.join(self.run_save_dir, f"run_checkpoint.pth")
        print(f"resuming from {run_checkpoint_filepath}")

        check_point = torch.load(run_checkpoint_filepath, map_location=self.device)

        self.model.load_state_dict(check_point["model"])
        self.model_optim.load_state_dict(check_point["optimizer"])
        self.current_epoch = check_point["current_epoch"]

        self.early_stopper.set_state(check_point["early_stopping"])

    def _use_wandb(self):
        return hasattr(self, "wandb")

    def run(self, seed=42) -> Dict[str, float]:
        
        if self._use_wandb() and not self._init_wandb(self.project, seed): return {}
        
        self._setup_run(seed)
        if self._check_run_exist(seed):
            self._resume_run(seed)

        self._run_print(f"run : {self.current_run} in seed: {seed}")

        parameter_tables, model_parameters_num = count_parameters(self.model)
        self._run_print(f"parameter_tables: {parameter_tables}")
        self._run_print(f"model parameters: {model_parameters_num}")

        if self._use_wandb():
            wandb.run.summary["parameters"] = model_parameters_num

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
            self.early_stopper(val_result['crps'], model=self.model)

            self._save_run_check_point(seed)

            if self._use_wandb():
                wandb.log({'training_loss' : np.mean(train_losses)}, step=self.current_epoch)
                wandb.log( {f"val_{k}": v for k, v in val_result.items()}, step=self.current_epoch)
                wandb.log( {f"test_{k}": v for k, v in test_result.items()}, step=self.current_epoch)

            # self.scheduler.step()

        self._load_best_model()
        best_test_result = self._test()
        # write ONLY the final (best-model) test metrics to the result file
        self._write_result_file(seed, best_test_result)
        if self._use_wandb():
            for k, v in best_test_result.items(): wandb.run.summary[f"best_test_{k}"] = v

        if self._use_wandb():  wandb.finish()
        return best_test_result

    def _result_descriptor(self, seed) -> str:
        """Human-readable run name (model + config) used as the result header.

        The seed is included BOTH in the descriptor (as `seed{seed}`) and, by the
        caller, prepended explicitly so each line is unambiguously tied to a seed.
        """
        parts = [
            str(getattr(self, "model_type", "model")),
            str(getattr(self, "dataset_type", "data")),
            f"sl{getattr(self, 'windows', '?')}",
            f"ll{getattr(self, 'label_len', '?')}",
            f"pl{getattr(self, 'pred_len', '?')}",
            f"T{getattr(self, 'diffusion_steps', '?')}",
            f"seed{seed}",
        ]
        msm = getattr(self, "msm", None)
        if msm is not None and getattr(msm, "enabled", False):
            parts.append(f"msm-{msm.mode}-w{msm.weight}")
        return "_".join(parts)

    def _write_result_file(self, seed, test_result):
        """Append the FINAL test metrics to a result.txt (Time-Series-Library style).

        Format per run:
            <descriptor>
            mse:.., mae:.., crps:.., crps_sum:.., rmse:.., qice:.., picp:..

        Output path defaults to ./result.txt at the repo root; override via
        self.result_file. Never raises -- failures are reported but don't stop training.
        """
        try:
            name = self._result_descriptor(seed)
            # ordered, only metrics that exist; keep mse/mae/crps first like the TSLib format
            order = ["mse", "mae", "dtw", "crps", "crps_sum", "rmse", "qice", "picp"]
            parts = []
            for k in order:
                if k == "dtw" and "dtw" not in test_result:
                    parts.append("dtw:-999")  # placeholder, matches the sample format
                    continue
                if k in test_result and test_result[k] is not None:
                    parts.append(f"{k}:{test_result[k]}")
            # put seed explicitly at the front of the metrics line too (redundant
            # with the descriptor) so each record is unmistakably tied to its seed
            line = f"seed:{seed}, " + ", ".join(parts)

            # header carries a timestamp + explicit [seed=X] tag for fast scanning
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            header = f"[{ts}] [seed={seed}] {name}"

            path = getattr(self, "result_file", None) or os.path.join(".", "result.txt")
            with open(path, "a", encoding="utf-8") as f:
                f.write(header + "\n")
                f.write(line + "\n\n")
            print(f"[result] appended final metrics (seed={seed}) -> {os.path.abspath(path)}")
        except Exception as exc:
            print(f"[result] failed to write result file: {exc}")
    
    

    def runs(self, seeds: List[int] = [1, 2, 3, 4, 5]):
        results = []
        for i, seed in enumerate(seeds):
            result = self.run(seed=seed)
            results.append(result)

        return results

    def _save_run_check_point(self, seed):
        if not os.path.exists(self.run_save_dir):
            os.makedirs(self.run_save_dir)
        print(f"Saving run checkpoint to '{self.run_save_dir}'.")

        self.run_state = {
            "model": self.model.state_dict(),
            "current_epoch": self.current_epoch,
            "optimizer": self.model_optim.state_dict(),
            "rng_state": torch.get_rng_state(),
            "early_stopping": self.early_stopper.get_state(),
        }

        torch.save(self.run_state, f"{self.run_checkpoint_filepath}")
        print("Run state saved ... ")
