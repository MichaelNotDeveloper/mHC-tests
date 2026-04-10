from __future__ import annotations

import contextlib
import inspect
import math
from pathlib import Path

import torch
import torch.nn as nn
from omegaconf import OmegaConf
from tqdm.auto import tqdm

from modular_hc.metrics import (
    finalize_backward_gains,
    gradient_norm_metrics,
    matrix_image,
    summarize_consecutive_cosines,
    summarize_hyper_connection_records,
)
from modular_hc.utils import ensure_dir, move_batch_to_device


def _supports_fused_adamw() -> bool:
    return "fused" in inspect.signature(torch.optim.AdamW).parameters


class Trainer:
    def __init__(self, cfg, model: nn.Module, loaders, device: torch.device) -> None:
        self.cfg = cfg
        self.model = model.to(device)
        self.runtime_model = self.model
        self.loaders = loaders
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.output_dir = ensure_dir(cfg.output_dir)
        self.checkpoint_dir = ensure_dir(Path(cfg.output_dir) / "checkpoints")

        self._configure_runtime()
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.wandb_module = None
        self.wandb_run = self._init_wandb()

        if bool(cfg.trainer.compile) and hasattr(torch, "compile"):
            self.runtime_model = torch.compile(self.model)

        self.train_iterator = iter(self.loaders["train"])
        self.global_step = 0
        self.best_val_accuracy = float("-inf")

    def _configure_runtime(self) -> None:
        if self.device.type == "cuda":
            if bool(self.cfg.trainer.tf32):
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                torch.set_float32_matmul_precision("high")
            if hasattr(torch.backends.cuda, "enable_flash_sdp"):
                torch.backends.cuda.enable_flash_sdp(True)
                torch.backends.cuda.enable_mem_efficient_sdp(True)
                torch.backends.cuda.enable_math_sdp(True)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        adamw_kwargs = {
            "lr": float(self.cfg.trainer.learning_rate),
            "weight_decay": float(self.cfg.trainer.weight_decay),
        }
        use_fused = (
            self.device.type == "cuda"
            and bool(self.cfg.trainer.fused_adamw)
            and _supports_fused_adamw()
        )
        if use_fused:
            adamw_kwargs["fused"] = True
        return torch.optim.AdamW(self.model.parameters(), **adamw_kwargs)

    def _build_scheduler(self):
        warmup_steps = int(self.cfg.trainer.warmup_steps)
        max_steps = int(self.cfg.trainer.max_steps)
        min_ratio = float(self.cfg.trainer.min_learning_rate_ratio)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(warmup_steps, 1))
            progress = (step - warmup_steps) / float(max(max_steps - warmup_steps, 1))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

    def _autocast_context(self):
        precision = str(self.cfg.trainer.precision).lower()
        if self.device.type != "cuda":
            return contextlib.nullcontext()
        if precision == "bf16":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if precision == "fp16":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def _init_wandb(self):
        if not bool(self.cfg.wandb.enabled):
            return None

        import wandb

        self.wandb_module = wandb

        return wandb.init(
            project=str(self.cfg.wandb.project),
            entity=self.cfg.wandb.entity,
            mode=str(self.cfg.wandb.mode),
            name=str(self.cfg.experiment.name),
            notes=str(self.cfg.experiment.notes),
            tags=list(self.cfg.wandb.tags),
            config=OmegaConf.to_container(self.cfg, resolve=True),
            dir=str(self.output_dir),
        )

    def _next_train_batch(self):
        try:
            batch = next(self.train_iterator)
        except StopIteration:
            self.train_iterator = iter(self.loaders["train"])
            batch = next(self.train_iterator)
        return move_batch_to_device(batch, self.device)

    def _should_log(self) -> bool:
        return self.global_step % int(self.cfg.wandb.log_interval) == 0

    def _should_eval(self) -> bool:
        return self.global_step % int(self.cfg.trainer.eval_every) == 0

    def _should_log_matrices(self) -> bool:
        return self.global_step % int(self.cfg.wandb.matrix_log_interval) == 0

    def _forward_batch(self, batch, collect_diagnostics: bool):
        with self._autocast_context():
            result = self.runtime_model(batch["input_ids"], collect_diagnostics=collect_diagnostics)
            loss = self.criterion(result.logits, batch["labels"])
        predictions = result.logits.argmax(dim=-1)
        accuracy = (predictions == batch["labels"]).float().mean()
        return loss, accuracy, result

    def _log_to_wandb(self, payload: dict[str, float], matrix_payload=None) -> None:
        if self.wandb_run is None or self.wandb_module is None:
            return

        if matrix_payload:
            for name, matrix in matrix_payload.items():
                figure = matrix_image(matrix, title=name)
                payload[name] = self.wandb_module.Image(figure)
                import matplotlib.pyplot as plt

                plt.close(figure)
        self.wandb_module.log(payload, step=self.global_step)

    def _checkpoint(self, tag: str) -> None:
        if not bool(self.cfg.trainer.save_checkpoints):
            return
        state = {
            "step": self.global_step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "config": OmegaConf.to_container(self.cfg, resolve=True),
        }
        torch.save(state, self.checkpoint_dir / f"{tag}.pt")

    def _evaluate_split(self, split: str):
        self.runtime_model.eval()
        loader = self.loaders[split]
        total_loss = 0.0
        total_correct = 0.0
        total_examples = 0
        diagnostic_sums: dict[str, float] = {}
        matrix_sums = {}
        num_diag_batches = 0

        with torch.no_grad():
            for batch in loader:
                batch = move_batch_to_device(batch, self.device)
                loss, accuracy, result = self._forward_batch(batch, collect_diagnostics=True)

                batch_size = batch["labels"].size(0)
                total_loss += float(loss.item()) * batch_size
                total_correct += float(accuracy.item()) * batch_size
                total_examples += batch_size

                diag_metrics, matrix_payload = summarize_hyper_connection_records(result.diagnostics)
                diag_metrics.update(summarize_consecutive_cosines(result.diagnostics))
                for key, value in diag_metrics.items():
                    diagnostic_sums[key] = diagnostic_sums.get(key, 0.0) + value
                for key, value in matrix_payload.items():
                    matrix_sums[key] = matrix_sums.get(key, 0.0) + value
                num_diag_batches += 1

        mean_metrics = {
            f"{split}/loss": total_loss / max(total_examples, 1),
            f"{split}/accuracy": total_correct / max(total_examples, 1),
        }
        if num_diag_batches > 0:
            for key, value in diagnostic_sums.items():
                mean_metrics[f"{split}/{key}"] = value / num_diag_batches
            matrix_sums = {f"{split}/{key}": value / num_diag_batches for key, value in matrix_sums.items()}

        self.runtime_model.train()
        return mean_metrics, matrix_sums

    def fit(self):
        progress = tqdm(range(1, int(self.cfg.trainer.max_steps) + 1), desc=self.cfg.experiment.name)
        self.runtime_model.train()

        for step in progress:
            self.global_step = step
            self.optimizer.zero_grad(set_to_none=True)
            log_this_step = self._should_log()

            running_loss = 0.0
            running_accuracy = 0.0
            result = None

            accumulation_steps = int(self.cfg.trainer.gradient_accumulation_steps)
            for _ in range(accumulation_steps):
                batch = self._next_train_batch()
                loss, accuracy, result = self._forward_batch(batch, collect_diagnostics=log_this_step)
                (loss / accumulation_steps).backward()
                running_loss += float(loss.item())
                running_accuracy += float(accuracy.item())

            grad_clip_value = float(self.cfg.trainer.max_grad_norm)
            if grad_clip_value > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip_value)

            train_payload = {
                "train/loss": running_loss / accumulation_steps,
                "train/accuracy": running_accuracy / accumulation_steps,
                "train/lr": self.scheduler.get_last_lr()[0],
            }

            if log_this_step and result is not None:
                train_payload.update(finalize_backward_gains(result.diagnostics))
                train_payload.update(summarize_consecutive_cosines(result.diagnostics))
                hres_metrics, hres_matrices = summarize_hyper_connection_records(result.diagnostics)
                train_payload.update(hres_metrics)
                if bool(self.cfg.trainer.log_gradient_norms):
                    train_payload.update(gradient_norm_metrics(self.model.named_parameters()))
                self._log_to_wandb(
                    train_payload,
                    matrix_payload=hres_matrices if self._should_log_matrices() else None,
                )

            self.optimizer.step()
            self.scheduler.step()

            progress.set_postfix(loss=f"{train_payload['train/loss']:.4f}", acc=f"{train_payload['train/accuracy']:.4f}")

            if self._should_eval():
                val_metrics, val_matrices = self._evaluate_split("val")
                self._log_to_wandb(
                    val_metrics,
                    matrix_payload=val_matrices if self._should_log_matrices() else None,
                )
                val_accuracy = val_metrics["val/accuracy"]
                if val_accuracy > self.best_val_accuracy:
                    self.best_val_accuracy = val_accuracy
                    self._checkpoint("best")

            if step % int(self.cfg.trainer.checkpoint_every) == 0:
                self._checkpoint(f"step_{step:06d}")

        test_metrics, test_matrices = self._evaluate_split("test")
        self._log_to_wandb(test_metrics, matrix_payload=test_matrices)
        self._checkpoint("last")

        if self.wandb_run is not None:
            self.wandb_run.finish()
        return {
            "best_val_accuracy": self.best_val_accuracy,
            "test_accuracy": test_metrics["test/accuracy"],
            "test_loss": test_metrics["test/loss"],
        }
