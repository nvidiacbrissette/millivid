import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Literal, TypeVar

import numpy as np
import torch
import torch.distributed as dist
import wandb
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import profile

from .dataset import (
    DataLoaderSplitCfg,
    DataLoaderWrapper,
    DatasetCfg,
    get_data_loader_train,
    to_device,
)
from .ddp import gather_to_rank_zero, get_local_rank, is_rank_zero, rank_zero_only
from .logging import Heartbeat
from .model import ModelCfg, get_model
from .model.model import ConfigurableModel, TrainStepOutput
from .optimizer import OptimizerCfg, build_optimizer
from .preemption import PreemptionException, PreemptionManager
from .profiling import nvtx_mark, record_nvtx


@dataclass(frozen=True)
class ProfilingCfg:
    enabled: bool
    wait: int
    warmup: int
    active: int
    skip_first: int


@dataclass(frozen=True)
class CheckpointingCfg:
    save_interval_steps: int
    load_dataset_state: bool
    load: Path | None
    most_recent_to_keep: int


@dataclass(frozen=True)
class OptimizationsCfg:
    enabled: bool
    dataloader_pin_memory: bool
    dataloader_persistent_workers: bool
    dataloader_prefetch_factor: int | None
    non_blocking_device_transfer: bool
    metrics_log_interval_steps: int | None
    grad_stats_interval_steps: int | None
    disable_torch_profiler: bool
    torch_profiler_with_stack: bool


@dataclass(frozen=True)
class TrainingCfg:
    optimizer: OptimizerCfg
    warmup_steps: int
    num_steps: int
    vis_interval_steps: int
    checkpointing: CheckpointingCfg
    profiling: ProfilingCfg
    optimizations: OptimizationsCfg
    heartbeat_seconds: float
    find_unused_parameters: bool


@dataclass
class WandbCfg:
    entity: str | None
    project: str | None
    mode: Literal["online", "offline", "disabled"]
    notes: str | None


@dataclass(frozen=True)
class DataLoaderCfg:
    train: DataLoaderSplitCfg


@dataclass(frozen=True)
class TrainerCfg:
    training: TrainingCfg
    dataset: DatasetCfg
    data_loader: DataLoaderCfg
    model: ModelCfg
    on_existing_workspace: Literal["restore", "overwrite", "throw"]
    wandb: WandbCfg


C = TypeVar("C")  # model config type
TrainBatch = TypeVar("TrainBatch", bound=dict)
VisBatch = TypeVar("VisBatch", bound=dict)
TestBatch = TypeVar("TestBatch", bound=dict)


class NoOpProfiler:
    def __enter__(self) -> "NoOpProfiler":
        return self

    def __exit__(self, *args) -> None:
        return None

    def step(self) -> None:
        pass


class Trainer(Generic[C, TrainBatch, VisBatch, TestBatch]):
    cfg: TrainingCfg
    workspace: Path
    train_step: DDP
    train_loader: DataLoaderWrapper
    step: int
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler

    def __init__(
        self,
        cfg: TrainerCfg,
        workspace: Path,
    ) -> None:
        super().__init__()
        self.cfg = cfg.training
        self.workspace = workspace
        model = get_model(cfg.model).to(self.device)
        self.train_step = DDP(
            model,
            device_ids=[get_local_rank()],
            output_device=get_local_rank(),
            broadcast_buffers=False,
            find_unused_parameters=cfg.training.find_unused_parameters,
        )
        opt = self.cfg.optimizations
        self.train_loader = get_data_loader_train(
            cfg.dataset,
            cfg.data_loader.train,
            pin_memory=opt.enabled and opt.dataloader_pin_memory,
            persistent_workers=opt.enabled and opt.dataloader_persistent_workers,
            prefetch_factor=opt.dataloader_prefetch_factor if opt.enabled else None,
        )
        self.step = 0

        self.optimizer = build_optimizer(model, self.cfg.optimizer)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: min(step / self.cfg.warmup_steps, 1.0),
        )
        if self.cfg.checkpointing.load is not None:
            self.load_checkpoint(
                self.cfg.checkpointing.load,
                self.cfg.checkpointing.load_dataset_state,
            )

    def train(self) -> None:
        logging.info("Starting training.")
        self.handle_existing_workspace()
        preemption_manager = PreemptionManager()

        # Main training loop.
        try:
            heartbeat = Heartbeat(self.cfg.heartbeat_seconds)
            logging.info("Entering training loop.")
            with self.profiler as profiler:
                while self.step < self.cfg.num_steps:
                    next_step = self.step + 1
                    collect_train_metrics = self.should_collect_train_metrics(next_step)
                    collect_grad_stats = self.should_collect_grad_stats(next_step)
                    nvtx_mark(f"train/step_start step={self.step}")

                    # Handle logging a heartbeat.
                    if is_rank_zero():
                        with record_nvtx("train/heartbeat"):
                            heartbeat.step(self.step)
                    with record_nvtx("train/profiler_step"):
                        profiler.step()

                    with record_nvtx("train/data_loading"):
                        with record_nvtx("train/data_loader_next"):
                            batch = next(self.train_loader)
                        with record_nvtx("train/to_device"):
                            batch = to_device(
                                batch,
                                self.device,
                                non_blocking=self.non_blocking_device_transfer,
                            )

                    with record_nvtx("train/zero_grad"):
                        self.optimizer.zero_grad()

                    train_metrics = {}
                    with torch.autocast(
                        device_type="cuda",
                        enabled=True,
                        dtype=torch.bfloat16,
                    ):
                        with record_nvtx("train/forward"):
                            train_step_output: TrainStepOutput = self.train_step(batch)
                            pending_metrics = None
                            if isinstance(train_step_output, tuple):
                                loss, metrics = train_step_output
                                if collect_train_metrics:
                                    if self.cfg.optimizations.enabled:
                                        pending_metrics = metrics
                                    else:
                                        with record_nvtx("train/gather_metrics"):
                                            train_metrics |= gather_to_rank_zero(
                                                metrics
                                            )
                            else:
                                loss = train_step_output
                            if (
                                collect_train_metrics
                                and not self.cfg.optimizations.enabled
                            ):
                                with record_nvtx("train/loss_item"):
                                    train_metrics["loss"] = loss.item()
                            del train_step_output

                    with record_nvtx("train/backward"):
                        loss.backward()

                    # Run the optimizer step.
                    with record_nvtx("train/optimizer_step"):
                        # Delay preemption during the optimizer step, since we don't
                        # want the model to be left in a half-updated state. Preemption
                        # is fine everywhere else.
                        with preemption_manager.atomic():
                            self.optimizer.step()
                            self.scheduler.step()
                            self.step += 1

                    if collect_train_metrics and self.cfg.optimizations.enabled:
                        if pending_metrics is not None:
                            with record_nvtx("train/gather_metrics"):
                                train_metrics |= gather_to_rank_zero(pending_metrics)
                        with record_nvtx("train/loss_item"):
                            train_metrics["loss"] = loss.item()

                    if self.should_run(self.cfg.checkpointing.save_interval_steps):
                        with record_nvtx("train/checkpoint_save"):
                            self.save_checkpoint_to_workspace()

                    # Log gradient statistics.
                    if collect_grad_stats:
                        with torch.no_grad():
                            with record_nvtx("train/grad_stats"):
                                grad_norm = 0
                                grad_num_nan = 0
                                grad_num_inf = 0
                                for p in self.model.parameters():
                                    if p.grad is not None:
                                        grad_norm += p.grad.norm(2).item() ** 2
                                        grad_num_nan += p.grad.isnan().sum().item()
                                        grad_num_inf += p.grad.isinf().sum().item()
                                train_metrics |= {
                                    "grad_norm": grad_norm**0.5,
                                    "grad_num_nan": float(grad_num_nan),
                                    "grad_num_inf": float(grad_num_inf),
                                }
                    if collect_train_metrics:
                        train_metrics["learning_rate"] = self.scheduler.get_last_lr()[0]

                    # Write the train metrics.
                    if train_metrics and is_rank_zero():
                        with record_nvtx("train/wandb_log"):
                            train_metrics = {
                                f"train/{k}": np.mean(v)
                                for k, v in train_metrics.items()
                            }
                            wandb.log(train_metrics, self.step)

                    # Save a checkpoint for visualization, which runs on a separate job.
                    if self.should_run(self.cfg.vis_interval_steps):
                        with record_nvtx("train/visualization_checkpoint"):
                            self.save_visualization_checkpoint()

        except PreemptionException:
            # If your cluster gives you enough time to save a checkpoint before your job
            # is killed, un-comment this:
            # logging.info("Detected preemption. Attempting to save checkpoint.")
            # self.save_checkpoint_to_workspace()

            if is_rank_zero():
                logging.info("Attempting to run wandb.finish")
                wandb.finish(99)

            # Exit gracefully.
            logging.info("Exiting due to preemption.")
            return

        # Ensure that the checkpoint at step == num_steps isn't dropped.
        with record_nvtx("train/final_checkpoint_save"):
            self.save_checkpoint_to_workspace()

    #################
    # Checkpointing #
    #################

    @property
    def checkpoint_path(self) -> Path:
        return self.workspace / "checkpoints"

    @rank_zero_only
    def save_checkpoint(self, path: Path) -> None:
        logging.info(f"Saving checkpoint to {path}")
        path.parent.mkdir(exist_ok=True, parents=True)
        state_dict = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "train_loader": self.train_loader.state_dict(),
            "step": self.step,
        }
        torch.save(state_dict, path)
        logging.info(f"Done saving checkpoint to {path}")

    @rank_zero_only
    def save_visualization_checkpoint(self) -> None:
        # First save to a temp path, then rename, in order to prevent the visualizer
        # from reading partially saved checkpoints.
        path = self.workspace / "vis_checkpoints" / f"{self.step}.ckpt"
        temp_path = path.with_suffix(".tmp")
        self.save_checkpoint(temp_path)
        temp_path.rename(path)

    @rank_zero_only
    def save_checkpoint_to_workspace(self) -> None:
        self.save_checkpoint(self.checkpoint_path_for_step(self.step))

        # Figure out which checkpoints have currently been saved.
        checkpoint_steps = []
        for path in self.checkpoint_path.iterdir():
            if path.suffix != ".ckpt":
                continue
            checkpoint_steps.append(int(path.stem))
        checkpoint_steps = sorted(checkpoint_steps)

        # Figure out which checkpoints to keep.
        c = self.cfg.checkpointing
        keep_after = self.step - c.most_recent_to_keep * c.save_interval_steps
        kept_steps = self.get_kept_steps(keep_after, c.save_interval_steps)

        # Delete the checkpoints that need to go.
        for step in checkpoint_steps:
            if step >= keep_after or step in kept_steps:
                continue
            path = self.checkpoint_path_for_step(step)
            logging.info(f"Deleting checkpoint at {path}")
            if os.access(path, os.W_OK):
                path.unlink()

    def load_checkpoint(self, path: Path, load_dataset_state: bool = True) -> None:
        logging.info(f"Loading checkpoint at {path}")
        state_dict = torch.load(
            path,
            weights_only=True,
            map_location={"cuda:0": str(self.device)},
        )
        self.model.load_state_dict(state_dict["model"])
        self.optimizer.load_state_dict(state_dict["optimizer"])
        self.scheduler.load_state_dict(state_dict["scheduler"])
        self.step = state_dict["step"]
        if load_dataset_state:
            self.train_loader.load_state_dict(state_dict["train_loader"])
        logging.info(f"Done loading checkpoint at {path}")

    def handle_existing_workspace(self):
        # Find the latest checkpoint.
        logging.info("Looking for checkpoints.")
        latest_step = None
        try:
            for path in self.checkpoint_path.iterdir():
                try:
                    step = int(path.stem)
                    latest_step = max(latest_step or 0, step)
                except ValueError:
                    pass
        except FileNotFoundError:
            pass

        # If checkpoints exist, load the latest one.
        if latest_step is None:
            logging.info("No existing checkpoints found.")
        else:
            self.load_checkpoint(
                self.checkpoint_path_for_step(latest_step),
                self.cfg.checkpointing.load_dataset_state,
            )

    def get_kept_steps(self, step: int, base: int) -> list[int]:
        # Ensure that one-off checkpoints (e.g., for preemption) are handled correctly.
        step -= step % base

        # Keep exponentially fewer checkpoints in the distant past.
        result = []
        remaining = step
        power = base
        while remaining >= 0:
            result.append(remaining)
            remaining -= power
            if remaining % (2 * power) == 0:
                power *= 2
        return result

    def checkpoint_path_for_step(self, step: int) -> Path:
        step = str(step).zfill(len(str(self.cfg.num_steps)))
        return self.checkpoint_path / f"{step}.ckpt"

    ###########
    # Logging #
    ###########

    def should_run(self, interval: int | None) -> bool:
        if interval is None or self.step == 0:
            return False
        return self.step % interval == 0

    def should_run_at_step(self, step: int, interval: int | None) -> bool:
        if interval is None or interval <= 0:
            return False
        return step % interval == 0 or step == self.cfg.num_steps

    def should_collect_train_metrics(self, step: int) -> bool:
        if not self.cfg.optimizations.enabled:
            return True
        return self.should_run_at_step(
            step,
            self.cfg.optimizations.metrics_log_interval_steps,
        )

    def should_collect_grad_stats(self, step: int) -> bool:
        if not self.cfg.optimizations.enabled:
            return True
        return self.should_run_at_step(
            step,
            self.cfg.optimizations.grad_stats_interval_steps,
        )

    @property
    def non_blocking_device_transfer(self) -> bool:
        opt = self.cfg.optimizations
        return opt.enabled and opt.non_blocking_device_transfer

    @property
    def profiler(self) -> profile | NoOpProfiler:
        opt = self.cfg.optimizations
        if not self.cfg.profiling.enabled:
            return NoOpProfiler()
        if opt.enabled and opt.disable_torch_profiler:
            return NoOpProfiler()

        return profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(
                wait=self.cfg.profiling.wait,
                warmup=self.cfg.profiling.warmup,
                active=self.cfg.profiling.active,
                skip_first=self.cfg.profiling.skip_first,
                skip_first_wait=True,
                repeat=0,
            ),
            on_trace_ready=self.on_trace_ready,
            profile_memory=False,
            with_stack=not opt.enabled or opt.torch_profiler_with_stack,
            record_shapes=False,
        )

    @property
    def profile_dir(self) -> Path:
        return self.workspace / "profiles"

    def on_trace_ready(self, profiler: profile) -> None:
        logging.info(f"Saving profile at step {self.step}")
        path = self.profile_dir / str(self.step)
        path.mkdir(exist_ok=True, parents=True)
        profiler.export_chrome_trace(str(path / f"trace_{dist.get_rank()}.json.gz"))

    #######
    # DDP #
    #######

    @property
    def device(self) -> torch.device:
        return torch.device(f"cuda:{get_local_rank()}")

    @property
    def model(self) -> ConfigurableModel[C, TrainBatch, VisBatch, TestBatch]:
        return self.train_step.module
