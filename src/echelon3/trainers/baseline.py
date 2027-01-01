from typing import Dict
from collections.abc import Mapping

from tqdm import tqdm
import contextlib
import torch
import re
import numpy as np
from torch.optim.optimizer import Optimizer
from torch.utils.data import DataLoader
from torchmetrics import MeanMetric
from colorama import Fore

from echelon3.checkpoint.manager import (
    CheckpointManager,
    CHECKPOINT_EPOCH_KEYWORD,
    CHECKPOINT_MODEL_KEYWORD,
    CHECKPOINT_OPTIMIZER_KEYWORD,
    CHECKPOINT_SCHEDULER_KEYWORD,
    CHECKPOINT_METRICS_KEYWORD,
    CHECKPOINT_SCALER_KEYWORD,
    CHECKPOINT_GLOBAL_STEP_KEYWORD,
    CHECKPOINT_BEST_METRICS_KEYWORD,
    CHECKPOINT_SCHEDULER_STEPPED_KEYWORD,
)

from echelon3.mlops.basic import MLOpsLogger

from echelon3 import ddp
from echelon3 import runtime
from echelon3 import warncollect
from echelon3.metrics.base import MultiDatasetMetric


def _fmt_metric(v) -> str:
    """Metric/loss → compact number for single-line output.

    Adaptive: ordinary values — up to 4 digits with trailing zeros stripped (``0.0161``,
    ``222.344``), very small/large ones — scientific notation (``8.070e-05``, ``5.400e+06``).
    Without this the console got the tensor repr (``tensor(0.0161, device='cuda:0')``):
    the string ballooned, overflowed the terminal, and tqdm left dangling bar fragments."""
    if isinstance(v, torch.Tensor):
        v = v.detach()
        if v.numel() != 1:
            return str(v.cpu().tolist())
        v = v.item()
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    a = abs(f)
    if a != 0.0 and (a < 1e-4 or a >= 1e6):
        return f"{f:.3e}"
    return f"{f:.4f}".rstrip("0").rstrip(".") or "0"


class _NullLogger:
    """Stub mlops logger for non-main DDP ranks."""

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class Trainer:
    _train_loader: DataLoader = None
    _test_loader: DataLoader = None
    _test_loaders: Dict[str, DataLoader] = None  # several test datasets
    _primary_test_name: str | None = None        # primary test dataset (defaults to "test")

    _net: torch.nn.Module = None
    _losses: Dict[str, torch.nn.Module] = None
    _optimizer: Optimizer = None
    _scheduler = None
    _ckpt_manager: CheckpointManager = None

    _epochs = None
    _keep_best_on = None

    _times_to_validate_per_epoch = None

    _current_epoch = None       # 1-based epoch currently being trained
    _completed_epochs = 0        # epochs fully finished (what save_checkpoint records as `epoch`)

    _device = None

    _metrics = None

    _writer = None

    _tensorboard = None
    _logger: MLOpsLogger = None

    _global_step = None

    _best_metric_to_track = None
    _metric_to_track = None

    _float_labels = None

    _reset = None

    _qconfig = None

    _metrics_on: Dict[str, str] | None = None  # metric_name -> dataset_name

    losses_without_weights = None

    def __init__(
        self,
        epochs: int,
        train_dataloader: DataLoader,
        test_dataloader,
        net: torch.nn.Module,
        losses: Dict[str, torch.nn.Module],
        metrics: Dict[str, torch.nn.Module],
        optimizer: torch.optim.Optimizer,
        scheduler,
        ckpt_manager,
        mlops_logger,
        keep_best_on=None,
        times_to_validate_per_epoch=1,
        float_labels: bool = False,
        reset: bool = False,
        device: torch.device = torch.device("cuda"),
        device_ids: list = None,
        **kwargs,
    ):
        """
        keep_best_on can be:
          * a string / list of names (legacy mode)
          * a dict:
              keep_best_on:
                accuracy:
                  mode: directional
                  direction: high  # high / low
                accuracy_control:
                  mode: tolerance
                  tolerance_value: 0.1%  # or 0.001 (relative tolerance)
                  direction: high  # low / high

        metrics_on:
          accuracy: incidents
          accuracy_control: valA
        """
        self._train_loader = train_dataloader

        # --- support for several test datasets with backward compatibility ---
        if isinstance(test_dataloader, dict):
            self._test_loaders = dict(test_dataloader)
            self._primary_test_name = next(iter(self._test_loaders.keys()), None)
            self._test_loader = (
                self._test_loaders[self._primary_test_name]
                if self._primary_test_name is not None
                else None
            )
        else:
            self._test_loader = test_dataloader
            self._test_loaders = {"test": test_dataloader} if test_dataloader is not None else {}
            self._primary_test_name = "test" if test_dataloader is not None else None

        self._device = device
        net = net.to(device)

        # torch.compile (opt-in): fuses kernels to cut launch overhead — the lever
        # for small nets that under-use big GPUs (bf16 does nothing for launch-bound
        # work). Compiled BEFORE the DDP wrapper; ddp.unwrap() / checkpoints strip
        # the resulting _orig_mod. Off by default.
        self._compiled = bool(kwargs.get("compile", False))
        if self._compiled:
            compile_mode = kwargs.get("compile_mode", None)
            net = torch.compile(net, mode=compile_mode) if compile_mode else torch.compile(net)
            if ddp.is_main():
                print(f"--> torch.compile: on (mode={compile_mode or 'default'}) — "
                      "first steps recompile (warmup)")

        # find_unused_parameters defaults to False (torch's own default). True forces an extra
        # autograd-graph traversal every iteration and torch warns it "can adversely affect
        # performance"; it is only needed when a net genuinely leaves some parameters out of
        # the loss on a step (branchy / conditional heads). If a net does that with the default,
        # DDP raises a clear error telling you to enable it — set trainer.config
        # .ddp_find_unused_parameters: true then.
        self._ddp_find_unused_parameters = bool(kwargs.get("ddp_find_unused_parameters", False))
        # gradient_as_bucket_view=True lets DDP reduce gradients in place in the bucket (less
        # memory, a small speed win); torch recommends it. Default on, overridable.
        self._ddp_gradient_as_bucket_view = bool(kwargs.get("ddp_gradient_as_bucket_view", True))
        if ddp.is_ddp():
            # DDP: one process = one GPU (the net is already on the device).
            self._net = torch.nn.parallel.DistributedDataParallel(
                net,
                device_ids=[device.index] if device.type == "cuda" else None,
                find_unused_parameters=self._ddp_find_unused_parameters,
                gradient_as_bucket_view=self._ddp_gradient_as_bucket_view,
            )
            self._register_ddp_comm_hook(kwargs.get("ddp_comm", "none"))
        else:
            # Single GPU / CPU — no wrapper. DataParallel was removed; multiple GPUs
            # are launched by the built-in DDP launcher (see cli.maybe_launch_ddp),
            # i.e. within each process the net is single-device.
            self._net = net
        self._eval_net = None  # unwrapped net for rank0 validation in DDP
        # Move stateful losses onto the device, like the net and metrics. A loss with a
        # buffer/parameter — CrossEntropyLoss(weight=…), BCEWithLogitsLoss(pos_weight=…),
        # learnable losses like ArcFace — otherwise keeps that state on CPU while
        # predictions are on cuda, and the forward fails with a device mismatch. Stateless
        # losses (MSELoss, plain CrossEntropyLoss) move as a harmless no-op; a non-Module
        # callable loss is left as-is.
        self._losses = {
            name: (loss.to(self._device) if isinstance(loss, torch.nn.Module) else loss, weight)
            for name, (loss, weight) in losses.items()
        }
        self._metrics = metrics
        self._optimizer = optimizer
        # Gradient accumulation: run the optimizer every N micro-batches (effective batch =
        # N × batch_size). Under DDP the gradient all-reduce is skipped (no_sync) on the
        # N-1 non-boundary micro-steps and done ONCE per window — the biggest lever on a
        # bandwidth-limited interconnect (PCIe without NVLink), where the per-step all-reduce
        # is otherwise exposed for small nets. `_micro_step` counts micro-batches within
        # the current epoch.
        # Each epoch is divided into independent windows. A shorter final window is
        # normalized by its actual length and stepped on the epoch's last micro-batch,
        # so pending gradients are neither dropped nor carried into the next epoch.
        # As usual, a smaller final micro-batch is only approximately equivalent to a
        # single larger batch when micro-batch sample counts differ.
        self._grad_accum_steps = max(1, int(kwargs.get("grad_accum_steps", 1)))
        if self._grad_accum_steps > 1 and self._optimizer_uses_closure():
            if ddp.is_main():
                print(f"--> WARNING: grad_accum_steps>1 with {type(self._optimizer).__name__} "
                      "(closure optimizer) is unsupported; using grad_accum_steps=1.")
            self._grad_accum_steps = 1
        if self._grad_accum_steps > 1 and self._ddp_find_unused_parameters and ddp.is_main():
            print("--> WARNING: grad_accum_steps>1 with ddp_find_unused_parameters=true — DDP's "
                  "unused-param detection across a no_sync window can misreduce gradients; "
                  "verify your results or avoid the combination.")
        self._micro_step = 0
        self._current_window_steps = self._grad_accum_steps
        self._scheduler = scheduler
        self._epochs = epochs
        self._keep_best_on = keep_best_on
        if "high_is_better" in kwargs:
            raise ValueError(
                "trainer.config.high_is_better was removed in 0.11.0. keep_best direction is "
                "now per-metric: a loss defaults to 'low' (minimise) and a metric to 'high' "
                "(maximise); override with keep_best_on: {<name>: {direction: high|low}}.")
        self._times_to_validate_per_epoch = int(times_to_validate_per_epoch)
        if self._times_to_validate_per_epoch < 1:
            raise ValueError('times_to_validate_per_epoch must be a positive integer')
        self._ckpt_manager = ckpt_manager
        # Only rank 0 logs (in DDP non-main ranks get a stub).
        self._logger = mlops_logger if (mlops_logger is not None and ddp.is_main()) \
            else _NullLogger()
        self._metrics = {name: m.to(self._device) for name, m in self._metrics.items()}
        self._float_labels = float_labels
        self._reset = reset

        # ---- optional torch.profiler (opt-in: trainer.config.profile) ----
        # Parsed on ALL ranks so the "stop after the profiling window" decision stays in
        # lockstep under DDP (each rank runs the same number of steps). Only the profiling
        # rank(s) actually build a profiler object (see _make_profiler).
        self._profiler = None
        self._profile_steps_done = 0
        self._profile_steps_target = 0
        self._profile_stop_requested = False
        pc = kwargs.get("profile", None)
        pc = dict(pc) if pc else None
        self._profile_on = bool(pc) and pc.get("enabled") is not False
        if self._profile_on:
            self._profile_wait = int(pc.get("wait", 5))
            self._profile_warmup = int(pc.get("warmup", 3))
            self._profile_active = int(pc.get("active", 10))
            self._profile_repeat = max(1, int(pc.get("repeat", 1)))
            self._profile_dir = str(pc.get("dir", "./profiler_traces"))
            self._profile_all_ranks = bool(pc.get("all_ranks", False))
            self._profile_record_shapes = bool(pc.get("record_shapes", True))
            self._profile_memory = bool(pc.get("profile_memory", False))
            self._profile_with_stack = bool(pc.get("with_stack", False))
            self._profile_stop_after = bool(pc.get("stop_after", True))
            self._profile_steps_target = (
                self._profile_wait + self._profile_warmup + self._profile_active
            ) * self._profile_repeat

        # --- mixed precision (AMP) --- bound to the actual device.
        self._amp_dtype = runtime.resolve_amp_dtype(kwargs.get("precision", "auto"), device=self._device)
        # fp16 requires a GradScaler, which is incompatible with closure optimizers
        # (SAM/LBFGS do a double backward + manual gradient arithmetic themselves);
        # we fall back to bf16.
        if self._amp_dtype == torch.float16 and self._optimizer_uses_closure():
            bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            self._amp_dtype = torch.bfloat16 if bf16_ok else None
            if ddp.is_main():
                print(f"--> AMP: fp16 with {type(self._optimizer).__name__} (closure optimizer) "
                      f"is unsupported; using {runtime.precision_label(self._amp_dtype)}")
        self._amp_enabled = self._amp_dtype is not None
        # dtype for autocast; when AMP is off the value is ignored (enabled=False).
        self._autocast_dtype = self._amp_dtype if self._amp_enabled else torch.bfloat16
        self._scaler = torch.amp.GradScaler("cuda", enabled=(self._amp_dtype == torch.float16))
        if ddp.is_main():
            print(f"--> Precision: {runtime.precision_label(self._amp_dtype)} "
                  f"(autocast {'on' if self._amp_enabled else 'off'})")
            if self._amp_enabled:
                print("--> AMP on: numerics differ from fp32 runs "
                      "(set precision: fp32 to disable)")

        # metrics_on may arrive as a DictConfig/Mapping
        raw_metrics_on = kwargs.get("metrics_on", None)
        if raw_metrics_on is None:
            self._metrics_on = None
        elif isinstance(raw_metrics_on, Mapping):
            self._metrics_on = {str(k): str(v) for k, v in raw_metrics_on.items()}
        else:
            self._metrics_on = raw_metrics_on

        # normalized keep_best_on config
        self._keep_best_config = self._build_keep_best_config(keep_best_on)

        # current and best values of ALL tracked metrics
        self._current_metrics_all: Dict[str, float] | None = None
        self._best_metrics_all: Dict[str, float] | None = None
        # keep_best keys we already warned about being absent from the computed metrics
        self._warned_missing_keep_best: set = set()
        self._save_last = kwargs.get('save_last', False)
        self._resume_from = kwargs.get('resume_from', 'latest')
        if not isinstance(self._save_last, bool):
            raise ValueError('save_last must be a boolean')
        if self._resume_from not in ('latest', 'last'):
            raise ValueError("resume_from must be 'latest' (numbered checkpoint) or 'last'")

    def train(self):

        print(f"--> Initializing target...", end="")
        self._ckpt_manager.init_storage()

        ckpts_idxs = self._ckpt_manager.idxs
        if len(ckpts_idxs) == 0 and self._resume_from != 'last':
            print(" Starting from scratch.")
            self._current_epoch = 1
            self._global_step = 0   # nothing trained yet — the initial baseline is step 0
            self.initialize_network()
        else:
            print(f" Found checkpoints {ckpts_idxs}")
            print(f"--> Loading {self._resume_from} checkpoint... ", end="")
            num_loaded = self.load_from_checkpoint()
            print(f" Loaded checkpoint {num_loaded}")
            if self._resume_from != 'last':
                self.recalculate_start_of_epoch_global_step()
            self.initialize_network()

        # Validate before training, at step 0 or the restored step. Scratch and
        # numbered resume establish an initial best baseline; last resume keeps
        # its saved best thresholds instead of promoting the resumed weights.
        #
        # The baseline records COMPLETED epochs: 0 for a fresh run, the loaded count on resume
        # (_current_epoch is the next epoch to run). So the step-0 checkpoint is `epoch=0`, no
        # longer colliding with the `epoch=1` one saved after the first real epoch.
        self._completed_epochs = self._current_epoch - 1
        self.prepare_network_for_validation()
        if self._resume_from == 'last' and not self._reset:
            # Re-evaluate the resumed weights, but do not promote last to a
            # numbered checkpoint merely because a new process was started.
            self.validate()
        else:
            self.validate_and_check_for_saving(initial=True)
        self.prepare_network_for_train()

        self._profiler = self._make_profiler()
        if self._profiler is not None:
            self._profiler.start()
        try:
            while self._current_epoch <= self._epochs:
                self.train_epoch()
                if self._profile_stop_requested:
                    # A dedicated profiling run (profile.stop_after): the window is done, stop
                    # the (throwaway) run without advancing the epoch (train_epoch broke out of
                    # its batch loop mid-epoch). All ranks reach this at the same step, so no
                    # DDP divergence.
                    if ddp.is_main():
                        print("--> Profiler: window complete, stopping run (profile.stop_after).")
                    break
                if self._save_last:
                    # train_epoch has returned after its scheduler step. An
                    # exception or profiling stop cannot overwrite the last
                    # successfully completed epoch.
                    self._completed_epochs = self._current_epoch
                    self.save_last_checkpoint()
                self._current_epoch += 1
        finally:
            if self._profiler is not None:
                self._profiler.stop()
                self._profiler = None

    def _make_profiler(self):
        """Build a torch.profiler when trainer.config.profile is set (opt-in), else None.

        Quantifies where a step's time goes — compute vs NCCL comm vs dataloader wait — e.g.
        to measure DDP scaling on no-NVLink hardware. By default profiles rank 0 only (its
        trace already contains the allreduce/compute/dataloader picture) and stops the run
        after the schedule window; set `all_ranks: true` / `stop_after: false` to change that.
        Traces (Chrome / TensorBoard format) are written to `profile.dir`."""
        if not self._profile_on:
            return None
        if ddp.is_ddp() and not ddp.is_main() and not self._profile_all_ranks:
            return None
        import os
        from torch.profiler import (
            profile, schedule, ProfilerActivity, tensorboard_trace_handler,
        )
        os.makedirs(self._profile_dir, exist_ok=True)
        activities = [ProfilerActivity.CPU]
        if ddp.cuda_available():
            activities.append(ProfilerActivity.CUDA)
        _handler = tensorboard_trace_handler(self._profile_dir)

        def _on_ready(prof):
            _handler(prof)
            if ddp.is_main():
                print(Fore.LIGHTGREEN_EX, end="")
                print(f"--> Profiler: trace written to {self._profile_dir}")
                print(Fore.CYAN, end="")

        return profile(
            activities=activities,
            schedule=schedule(
                wait=self._profile_wait, warmup=self._profile_warmup,
                active=self._profile_active, repeat=self._profile_repeat,
            ),
            on_trace_ready=_on_ready,
            record_shapes=self._profile_record_shapes,
            profile_memory=self._profile_memory,
            with_stack=self._profile_with_stack,
        )

    def _profiler_step(self):
        """Advance the profiler one step (if this rank profiles) and, for a stop_after run,
        request the run to stop once the window is done. The step COUNT is tracked on every
        rank (not just the profiling one), so the stop decision is identical across ranks."""
        if self._profiler is not None:
            self._profiler.step()
        if self._profile_steps_target:
            self._profile_steps_done += 1
            if self._profile_stop_after and self._profile_steps_done >= self._profile_steps_target:
                self._profile_stop_requested = True

    def save_checkpoint(self):
        if not ddp.is_main():
            return
        self._ckpt_manager.save_checkpoint(self._checkpoint_state())

    def _checkpoint_state(self):
        return {
            CHECKPOINT_EPOCH_KEYWORD: self._completed_epochs,
            CHECKPOINT_GLOBAL_STEP_KEYWORD: self._global_step,
            CHECKPOINT_MODEL_KEYWORD: ddp.state_dict_for_save(self._net),
            CHECKPOINT_OPTIMIZER_KEYWORD: self._optimizer.state_dict(),
            CHECKPOINT_SCHEDULER_KEYWORD: self._scheduler.state_dict() if self._scheduler is not None else None,
            CHECKPOINT_METRICS_KEYWORD: self._metrics,
            CHECKPOINT_SCALER_KEYWORD: self._scaler.state_dict(),
        }

    def save_last_checkpoint(self):
        if not ddp.is_main():
            return
        state = self._checkpoint_state()
        state[CHECKPOINT_BEST_METRICS_KEYWORD] = self._best_metrics_all
        state[CHECKPOINT_SCHEDULER_STEPPED_KEYWORD] = True
        self._ckpt_manager.save_last_checkpoint(state)

    def recalculate_start_of_epoch_global_step(self):
        try:
            batches_per_epoch = len(self._train_loader)
        except TypeError:
            total_size = len(self._train_loader.dataset)
            batches_per_epoch = (
                (total_size + self._train_loader.batch_size - 1)
                // self._train_loader.batch_size
            ) if self._train_loader.batch_size is not None else \
                self._train_loader.total_batches()
        self._global_step = batches_per_epoch * (self._current_epoch - 1)

    def _optimizer_uses_closure(self) -> bool:
        name = self._optimizer.__class__.__name__
        return name in ("SAMOptimizer", "ASAM", "LBFGS")

    def close(self):
        """Stop persistent DataLoader workers even while a traceback holds the iterator."""
        loaders = [self._train_loader] + list(self._test_loaders.values())
        for loader in loaders:
            try:
                it = getattr(loader, "_iterator", None)
                if it is not None:
                    # Dropping loader._iterator is insufficient: an interrupted
                    # next() or a caller can still hold it. Shut down and join the
                    # workers before the CLI's hard exit, without relying on GC.
                    shutdown = getattr(it, "_shutdown_workers", None)
                    if callable(shutdown):
                        shutdown()
                    loader._iterator = None
            except Exception:
                pass

    def compute_losses(self, source, labels, net=None):
        """Forward pass + per-loss values — the trainer's extension seam.

        Override this to customize how inputs are fed to the network or how losses
        map to its outputs (paired inputs, multi-output heads, name-routed losses,
        …). It runs INSIDE the trainer's autocast context; the base keeps ownership
        of scaler / backward / closure / optimizer-step and logging, so subclasses
        never re-implement the precision path. Returns
        ``(predictions, {name: (loss_tensor, weight)})``. ``net`` lets validation
        pass its (unwrapped) eval network; it defaults to the training network.
        """
        net = net if net is not None else self._net
        predictions = net(source)

        if isinstance(predictions, torch.Tensor) and isinstance(labels, torch.Tensor) \
                and len(predictions.shape) > len(labels.shape):
            while predictions.dim() > labels.dim() and predictions.size(-1) == 1:
                predictions = predictions.squeeze(-1)

        losses_values = {
            name: (
                loss[0](predictions, labels.float() if self._float_labels else labels),
                loss[1],
            )
            for name, loss in self._losses.items()
        }
        return predictions, losses_values

    def _log_train_step_data(self, source, labels, predictions):
        """Per-step data hook for the mlops logger (images/boxes/heatmaps). Overridable so
        trainers with non-tensor shapes (e.g. MultiHeadTrainer's dict labels/predictions,
        which the tensor-oriented loggers can't render) can skip it without touching the
        precision/scaler/backward path in one_step_train."""
        self._logger.log_train_data(self._global_step, source, labels, predictions)

    def _log_test_step_data(self, source, labels, predictions):
        """Validation counterpart of :meth:`_log_train_step_data`."""
        self._logger.log_test_data(self._global_step, source, labels, predictions)

    @staticmethod
    def _loader_num_batches(loader):
        """Number of batches in a loader (this rank's shard under DDP) — the unit for progress
        bars. Falls back for custom loaders without ``__len__`` (e.g. MultiPartDataLoader)."""
        try:
            return len(loader)
        except TypeError:
            bs = getattr(loader, "batch_size", None)
            if bs is not None:
                return int(np.ceil(1.0 * len(loader.dataset) / bs))
            return loader.total_batches()

    def _register_ddp_comm_hook(self, comm):
        """Optional DDP gradient-compression comm hook. `bf16`/`fp16` halve the all-reduce
        payload — a direct win on a bandwidth-limited interconnect (PCIe without NVLink).
        `none`/`fp32` (default) keeps the full-precision all-reduce."""
        comm = str(comm or "none").lower()
        if comm in ("none", "", "fp32"):
            return
        try:
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as _h
            hook = {"bf16": getattr(_h, "bf16_compress_hook", None),
                    "fp16": getattr(_h, "fp16_compress_hook", None)}.get(comm)
            if hook is None:
                if ddp.is_main():
                    print(f"--> WARNING: ddp_comm='{comm}' unsupported here; using fp32 all-reduce.")
                return
            self._net.register_comm_hook(state=None, hook=hook)
            if ddp.is_main():
                print(f"--> DDP comm hook: {comm} gradient compression (halved all-reduce payload)")
        except Exception as e:
            if ddp.is_main():
                print(f"--> WARNING: could not register ddp_comm hook '{comm}': {e}")

    def one_step_train(self, source, labels):
        accum = self._grad_accum_steps
        window_steps = self._current_window_steps
        # The final window of an epoch may be shorter. Its last micro-batch must
        # synchronize DDP gradients and take an optimizer step just like a full window.
        at_boundary = ((self._micro_step % accum) + 1 == window_steps)
        window_start = (self._micro_step % accum == 0)        # zero grads here

        def closure(**kwargs):
            if window_start:
                self._optimizer.zero_grad(set_to_none=True)
            # DDP: skip the all-reduce on the N-1 non-boundary micro-steps (no_sync), so
            # gradients are reduced ONCE per accumulation window instead of every micro-step.
            sync_ctx = (self._net.no_sync()
                        if (accum > 1 and not at_boundary and ddp.is_ddp()
                            and hasattr(self._net, "no_sync"))
                        else contextlib.nullcontext())
            with sync_ctx:
                with torch.autocast("cuda", dtype=self._autocast_dtype, enabled=self._amp_enabled):
                    predictions, losses_values = self.compute_losses(source, labels)
                    total_loss = torch.sum(
                        torch.stack([ls[0] * ls[1] for ls in losses_values.values()])
                    )
                    if window_steps > 1:
                        total_loss = total_loss / window_steps
                # backward — outside autocast; for fp16 we scale gradients with the scaler.
                if self._scaler.is_enabled():
                    self._scaler.scale(total_loss).backward()
                else:
                    total_loss.backward()
            self.losses_without_weights = {m: v[0] for m, v in losses_values.items()}
            self._log_train_step_data(source, labels, predictions)
            self._logger.log_train_losses(self._global_step, self.losses_without_weights)
            return total_loss

        if self._optimizer_uses_closure():
            # SAM/LBFGS: the scaler is always off (fp16 falls back to bf16), so the
            # double forward/backward inside the closure works as before. accum is forced
            # to 1 for closure optimizers (see __init__), so every step is a boundary.
            self._optimizer.step(closure)
        else:
            _ = closure()
            if at_boundary:
                if self._scaler.is_enabled():
                    self._scaler.step(self._optimizer)
                    self._scaler.update()
                else:
                    self._optimizer.step()
        self._micro_step += 1

    def initialize_network(self):
        self._net.to(self._device)

    def prepare_network_for_train(self):
        self._net.train(True)

    def prepare_network_for_validation(self):
        self._net.train(False)

    def train_epoch(self):
        # len(DataLoader) is correct both for DDP (a DistributedSampler shard) and without it
        # (equivalent to ceil(dataset/batch)); the fallback is for custom loaders.
        try:
            total_batches = len(self._train_loader)
        except TypeError:
            total_size = len(self._train_loader.dataset)
            total_batches = int(
                np.ceil(1.0 * total_size / self._train_loader.batch_size)
            ) if self._train_loader.batch_size is not None else \
                self._train_loader.total_batches()

        sampler = getattr(self._train_loader, "sampler", None)
        if isinstance(sampler, torch.utils.data.distributed.DistributedSampler):
            sampler.set_epoch(self._current_epoch)

        train_progress = tqdm(
            initial=0,
            total=total_batches,
            desc=f"--> Training epoch {self._current_epoch}",
            ncols=0,
            dynamic_ncols=True,
            leave=False,   # erase the live bar; the summary is the "Trained …" line below
            disable=not ddp.is_main(),
        )
        self._last_trained_batch = -1   # dedup guard for the "Trained …" line per epoch

        self.prepare_network_for_train()
        if self._resume_from != 'last':
            self.recalculate_start_of_epoch_global_step()

        # Accumulation windows never cross an epoch boundary. Resetting the local
        # micro-step also makes a resumed run independent of stale, unsaved gradients.
        self._micro_step = 0
        batches_done = 0
        validations_per_epoch = max(1, min(self._times_to_validate_per_epoch, total_batches))
        train_iterator = iter(self._train_loader)
        for batch, (source, labels) in enumerate(train_iterator):

            source, labels = self.set_to_device(source, labels)

            window_start_batch = (batch // self._grad_accum_steps) * self._grad_accum_steps
            self._current_window_steps = min(
                self._grad_accum_steps, total_batches - window_start_batch
            )
            self.one_step_train(source, labels)

            self._global_step += 1
            batches_done += 1
            self._profiler_step()

            if self.losses_without_weights is not None:
                train_progress.set_postfix(
                    {
                        l: f"{float(v.detach() if isinstance(v, torch.Tensor) else v):.4f}"
                        for l, v in self.losses_without_weights.items()
                    }
                )
            train_progress.update(1)
            if self._profile_stop_requested:
                break   # dedicated profiling run: window done (see train())

            if (
                (batch + 1 - (total_batches % validations_per_epoch)) != 0
                and (batch + 1 - (total_batches % validations_per_epoch))
                % max(1, total_batches // validations_per_epoch)
                == 0
            ):

                train_progress.close()
                self._log_trained(batch + 1, total_batches)

                # Epoch is finished only when this validation is the last batch; a mid-epoch
                # checkpoint records the PREVIOUS completed epoch (resume replays this one).
                self._completed_epochs = (
                    self._current_epoch if (batch + 1 == total_batches)
                    else self._current_epoch - 1
                )
                self.prepare_network_for_validation()
                self.validate_and_check_for_saving()
                self.prepare_network_for_train()

                # A new bar — only if there are STILL batches left in the epoch. On the last
                # iteration (T=1: validation at the end of the epoch) the epoch is already done, and
                # recreating it produced a spurious "Training epoch N" line AFTER
                # "Evaluating" (before "Training epoch N+1").
                if batch + 1 < total_batches:
                    train_progress = tqdm(
                        initial=batch + 1,
                        total=total_batches,
                        desc=f"--> Training epoch {self._current_epoch}",
                        ncols=0,
                        dynamic_ncols=True,
                        leave=False,
                        disable=not ddp.is_main(),
                    )

        train_progress.close()
        self._log_trained(batches_done, total_batches)
        if self._profile_stop_requested:
            self._finish_profile_loader(train_iterator)
            return
        if self._scheduler is not None:
            self._scheduler.step()

    def _finish_profile_loader(self, iterator):
        """Finish only in-flight prefetch before the normal profiling stop.

        Immediate worker shutdown can leave multiprocessing queue feeder threads
        serializing tensors as workers exit. Exhaust the already dispatched work
        without scheduling the rest of the epoch, then join and verify workers.
        This deliberately does not run on Ctrl-C or exception cleanup.
        """
        from torch.utils.data.dataloader import _MultiProcessingDataLoaderIter
        if not isinstance(iterator, _MultiProcessingDataLoaderIter):
            return
        iterator._sampler_iter = iter(())
        for _ in iterator:
            pass
        workers = list(iterator._workers)
        iterator._shutdown_workers()
        failed = [(w.pid, w.exitcode) for w in workers if w.is_alive() or w.exitcode != 0]
        if failed:
            raise RuntimeError(f'Profiler stop: DataLoader workers did not exit cleanly: {failed}')
        if getattr(self._train_loader, '_iterator', None) is iterator:
            self._train_loader._iterator = None

    def _log_trained(self, batches_done: int, total_batches: int):
        """Summary line for every closed train bar (it is leave=False, so it was erased):
        how far we got in the epoch, the current lr and the latest losses. Printed once per
        reached batch (dedup — the end of the epoch may coincide with validation)."""
        if not ddp.is_main() or batches_done == self._last_trained_batch:
            return
        self._last_trained_batch = batches_done
        pct = int(round(100.0 * batches_done / max(1, total_batches)))
        lr = self._optimizer.param_groups[0]["lr"]
        parts = [f"lr={lr:.2e}"]
        if self.losses_without_weights:
            parts += [f"{k}={_fmt_metric(v)}" for k, v in self.losses_without_weights.items()]
        tqdm.write(
            f"--> Trained epoch {self._current_epoch}: {pct}% "
            f"({batches_done}/{total_batches}), " + ", ".join(parts)
        )

    # =========================
    #   KEEP_BEST_ON LOGIC
    # =========================

    def _build_keep_best_config(self, keep_best_on):
        """Normalise keep_best_on into ``{name: {mode, direction[, tolerance_value]}}``.

        Direction (0.11.0): a LOSS defaults to ``low`` (minimise), a metric to ``high``
        (maximise); override with an explicit ``direction: high|low``. Every name must be a
        known metric or loss — otherwise it is never computed and checkpoints would never save,
        so it is a hard error. The removed ``value`` / ``high_is_better`` keys raise a clear
        migration error.

        Forms: ``keep_best_on: name`` / ``[name, …]`` (bare, per-type default direction);
        ``{name: high|low}`` (shorthand — the value IS the direction); ``{name: {mode,
        direction, tolerance_value}}`` (full)."""
        if keep_best_on is None:
            return None

        known = set(self._losses) | set(self._metrics)   # names that actually get computed

        def _default_direction(name):
            return "low" if name in self._losses else "high"

        def _check_known(name):
            if name not in known:
                raise ValueError(
                    f"keep_best_on['{name}'] is neither a metric nor a loss — it is never "
                    f"computed, so a checkpoint would never be saved. Available metrics: "
                    f"{sorted(self._metrics)}; losses: {sorted(self._losses)}. Remove the stray "
                    f"key (e.g. a base recipe's keep_best_on merged into this run).")

        def _as_direction(v, name):
            d = str(v).lower()
            if d not in ("high", "low"):
                raise ValueError(
                    f"keep_best_on['{name}']: direction must be 'high' or 'low', got {v!r}.")
            return d

        if isinstance(keep_best_on, Mapping):
            cfg = {}
            for raw_name, v in keep_best_on.items():
                name = str(raw_name)
                _check_known(name)
                if isinstance(v, Mapping):
                    if "value" in v:
                        raise ValueError(
                            f"keep_best_on['{name}']: the 'value' key was removed in 0.11.0 — use "
                            f"'direction: high|low' (directional) or 'tolerance_value: <n>' "
                            f"(tolerance).")
                    mode = str(v.get("mode", "directional")).lower()
                    direction = (_as_direction(v["direction"], name)
                                 if v.get("direction") is not None else _default_direction(name))
                    entry = {"mode": mode, "direction": direction}
                    if mode == "tolerance":
                        if "tolerance_value" not in v:
                            raise ValueError(
                                f"keep_best_on['{name}']: mode='tolerance' needs 'tolerance_value' "
                                f"(e.g. 0.1% or 0.001).")
                        entry["tolerance_value"] = v["tolerance_value"]
                    cfg[name] = entry
                else:
                    # shorthand {name: high|low}: the mapping value IS the direction
                    cfg[name] = {"mode": "directional", "direction": _as_direction(v, name)}
            return cfg

        # bare string / list → directional with the per-type default direction
        cfg = {}
        for n in self._normalize_keep_best_names(keep_best_on):
            _check_known(n)
            cfg[n] = {"mode": "directional", "direction": _default_direction(n)}
        return cfg

    def _normalize_keep_best_names(self, value):
        if value is None:
            return []
        if isinstance(value, str):
            parts = re.split(r"[,\s;]+", value.strip())
            return [p for p in parts if p]
        try:
            return list(value)
        except TypeError:
            return [str(value)]

    def _parse_tolerance(self, raw):
        if isinstance(raw, str) and raw.endswith("%"):
            num = float(raw[:-1])
            return num / 100.0
        return float(raw)

    def _metric_condition(self, name: str, current: float, best: float) -> bool:
        cfg = self._keep_best_config.get(name)
        if cfg is None:
            return False
        if best is None:
            return True

        direction = cfg["direction"]        # always resolved by _build_keep_best_config

        # ---------- tolerance: improve, or stay within tolerance of the best ----------
        if cfg["mode"] == "tolerance":
            tol = self._parse_tolerance(cfg["tolerance_value"])
            denom = max(abs(best), 1e-12)
            if direction == "low":
                return True if current <= best else (current - best) / denom <= tol
            return True if current >= best else (best - current) / denom <= tol

        # ---------- directional ----------
        return current > best if direction == "high" else current < best

    def _all_metrics_improved(self) -> bool:
        if self._keep_best_config is None or not self._keep_best_config:
            return True

        # Every keep_best key is a known loss/metric (checked at build), but it may still be
        # absent here if it is not computed on its resolved dataset (e.g. metrics_on routes it to
        # a loader that does not run it). That would silently never save — make it loud instead.
        computed = self._current_metrics_all or {}
        missing = [n for n in self._keep_best_config if n not in computed]
        if missing:
            self._warn_missing_keep_best(missing)
            return False

        if self._best_metrics_all is None:
            return True

        for name in self._keep_best_config.keys():
            cur = computed[name]
            best = self._best_metrics_all.get(name)
            if not self._metric_condition(name, cur, best):
                return False

        return True

    def _warn_missing_keep_best(self, missing):
        fresh = [n for n in missing if n not in self._warned_missing_keep_best]
        if not fresh or not ddp.is_main():
            return
        self._warned_missing_keep_best.update(fresh)
        print(Fore.YELLOW, end="")
        print(f"--> WARNING: keep_best_on key(s) {fresh} are declared losses/metrics but were "
              f"NOT computed at validation (check metrics_on / the test dataset that runs them). "
              f"No checkpoint can be saved while they are missing.")
        print(Fore.CYAN, end="")

    def validate_and_check_for_saving(self, initial=False):
        self.validate()

        # After the dist sync of metrics the values are identical on all ranks — the keep-best
        # logic runs the same everywhere, and saving is gated in save_checkpoint.

        # A declared key that produced no value must never fall through the initial
        # baseline branch and silently turn into save-on-every-validation.
        if self._keep_best_config:
            computed = self._current_metrics_all or {}
            missing = [name for name in self._keep_best_config if name not in computed]
            if missing:
                self._warn_missing_keep_best(missing)
                return

        # if keep_best_on is not set — save every time
        if self._keep_best_config is None or not self._keep_best_config:
            if initial and ddp.is_main():
                # Otherwise the initial baseline saves silently here (the "Initial …" message
                # lived only in the keep_best branch), so it looked like it wasn't saved.
                print(Fore.LIGHTGREEN_EX, end="")
                print(f"--> Initial baseline (epoch {self._completed_epochs}). Saving checkpoint.")
                print(Fore.CYAN, end="")
            self.save_checkpoint()
            return

        # first iteration: treat the current values as best and save
        if self._best_metrics_all is None:
            self._best_metrics_all = (
                dict(self._current_metrics_all)
                if self._current_metrics_all is not None
                else None
            )
            self._best_metric_to_track = self._metric_to_track
            print(Fore.LIGHTGREEN_EX, end="")
            if self._current_metrics_all:
                metrics_str = ", ".join(
                    f"{k}={_fmt_metric(v)}" for k, v in self._current_metrics_all.items()
                )
                print(
                    f"--> Initial metrics baseline for [{metrics_str}]. Saving checkpoint."
                )
            else:
                print(f"--> Initial metrics baseline. Saving checkpoint.")
            print(Fore.CYAN, end="")
            self.save_checkpoint()
            return

        # check for simultaneous "improvement" across all conditions
        if self._all_metrics_improved():
            self._best_metrics_all = (
                dict(self._current_metrics_all)
                if self._current_metrics_all is not None
                else None
            )
            self._best_metric_to_track = self._metric_to_track

            print(Fore.LIGHTGREEN_EX, end="")
            if self._current_metrics_all:
                metrics_str = ", ".join(
                    f"{k}={_fmt_metric(v)}" for k, v in self._current_metrics_all.items()
                )
                print(
                    f"--> Obtained better values for [{metrics_str}]. Saving checkpoint."
                )
            else:
                print(f"--> Obtained better values. Saving checkpoint.")
            print(Fore.CYAN, end="")
            self.save_checkpoint()

    def one_step_validate(self, source, labels):
        net = self._eval_net if self._eval_net is not None else self._net
        with torch.autocast("cuda", dtype=self._autocast_dtype, enabled=self._amp_enabled):
            predictions, losses_values = self.compute_losses(source, labels, net=net)
        # Compute metrics in fp32: after autocast the outputs may be bf16/fp16.
        predictions = runtime.to_float32(predictions)
        self._log_test_step_data(source, labels, predictions)
        return predictions, losses_values

    def set_to_device(self, source, labels):
        # Sources arrive in three shapes:
        #   * a single batched tensor (classification/segmentation) -> move it;
        #   * an (base, query) tuple of *already batched* 4D tensors
        #     (image_in_image, pair_collate_fn) -> move each, keep the tuple;
        #   * a tuple of per-sample 3D image tensors (detection, VariableDataLoader
        #     collates variable-count labels, so images are not stacked) -> stack
        #     into one (N, C, H, W) batch tensor.
        if isinstance(source, (list, tuple)):
            same_sized_samples = (
                len(source) > 0
                and all(isinstance(s, torch.Tensor) and s.dim() == 3 for s in source)
                and all(s.shape == source[0].shape for s in source)
            )
            if same_sized_samples:
                source = torch.stack(list(source), dim=0).to(self._device, non_blocking=True)
            else:
                source = [
                    s.to(self._device, non_blocking=True) if isinstance(s, torch.Tensor) else s
                    for s in source
                ]
        else:
            source = source.to(self._device, non_blocking=True)

        # Labels may be a tensor, an (src, tgt) tuple of tensors, or — for detection
        # — a tuple of per-image Python lists of boxes. Only move tensors; leave the
        # box lists on CPU (the loss/metric consume them there and move as needed).
        if isinstance(labels, torch.Tensor):
            labels = labels.to(self._device, non_blocking=True)
        elif isinstance(labels, (list, tuple)):
            labels = [
                l.to(self._device, non_blocking=True) if isinstance(l, torch.Tensor) else l
                for l in labels
            ]

        return source, labels

    def validate(self):
        """
        Supports:
          * a single test_loader (legacy mode),
          * several test_loaders (new mode: dict[name -> DataLoader]).

        metrics_on:
          - if not set -> compute all metrics on all datasets;
          - if set -> each metric is computed only on its own dataset.
        """
        # A brief summary of accumulated warnings before validation (rank 0),
        # so they are not lost in quiet mode and do not break the progress bar.
        if ddp.is_main():
            warncollect.flush()

        if not self._test_loaders:
            return

        # DDP: validation is SYMMETRIC — every rank runs its own test shard
        # (DistributedSampler in the creator) with the unwrapped net (no DDP collectives in
        # forward), and torchmetrics itself aggregates state across ranks on
        # compute() (dist_reduce_fx="sum"). No barriers/per-rank branches —
        # the previous asymmetric scheme (rank 0 computes, the rest wait) caused
        # desync of the NCCL collective queues and hung the run.
        if ddp.is_ddp():
            self._eval_net = ddp.unwrap(self._net)

        # Two families of metrics. A plain Metric is computed within a SINGLE loader
        # (reset->update->compute inside its loop). A MultiDatasetMetric spans several
        # loaders at once and is computed ONCE after iterating over all of them (e.g.
        # retrieval: queries+gallery) — it has its own orchestration below.
        single_metrics = {n: m for n, m in self._metrics.items()
                          if not isinstance(m, MultiDatasetMetric)}
        multi_metrics = {n: m for n, m in self._metrics.items()
                         if isinstance(m, MultiDatasetMetric)}

        # Guard: a multi-metric must declare a non-empty dataset roster, and every declared
        # dataset must be among the test loaders. Otherwise update() never fires (loader_name
        # is never `in` an empty/mismatched roster) and compute() silently runs over empty
        # buffers — a garbage value could then drive keep_best/checkpointing with no error.
        for mname, mm in multi_metrics.items():
            declared = list(getattr(mm, "datasets", []) or [])
            if not declared:
                raise ValueError(
                    f"MultiDatasetMetric '{mname}' declares no datasets (empty `datasets`). "
                    f"Set them in the metric (e.g. from query_dataset/gallery_dataset). "
                    f"Available test loaders: {list(self._test_loaders.keys())}.")
            missing = [d for d in declared if self._test_loaders.get(d) is None]
            if missing:
                raise ValueError(
                    f"MultiDatasetMetric '{mname}' declares datasets {declared}, "
                    f"but they are missing (or None) among the test loaders: {missing}. "
                    f"Available: {list(self._test_loaders.keys())}.")

        metrics_routing: Dict[str, set] | None = None
        if isinstance(self._metrics_on, Mapping) and len(self._metrics_on) > 0:
            metrics_routing = {}
            for metric_name, ds_name in self._metrics_on.items():
                if ds_name is None:
                    continue
                if metric_name in multi_metrics:      # multi-metrics declare their own datasets
                    continue
                if ds_name not in self._test_loaders:
                    continue
                metrics_routing.setdefault(ds_name, set()).add(metric_name)

        # Multi-metrics: reset ONCE before iterating over all of their datasets.
        for mm in multi_metrics.values():
            mm.reset()
        multi_metrics_values: Dict[str, float] = {}

        metrics_all_loaders: Dict[str, Dict[str, float]] = {}
        loss_metrics_all_loaders: Dict[str, Dict[str, float]] = {}

        with torch.no_grad():
            for loader_name, loader in self._test_loaders.items():
                if loader is None:
                    continue

                if metrics_routing is not None:
                    active_metric_names = metrics_routing.get(loader_name, set())
                    metrics_for_loader = {
                        name: m for name, m in single_metrics.items()
                        if name in active_metric_names
                    }
                else:
                    metrics_for_loader = dict(single_metrics)

                # Progress in BATCHES (not samples): a non-tensor source (a dataclass, a
                # variable-size graph batch) has no .size(0), so a sample-based step would
                # advance by 1 per batch against a sample total and look like validation
                # stopped early (silent truncation). Batches are uniform across source shapes
                # and match the training bar.
                total_batches = self._loader_num_batches(loader)

                train_progress = tqdm(
                    initial=0,
                    total=total_batches,
                    desc=f"--> Evaluating [{loader_name}]",
                    ncols=0,
                    dynamic_ncols=True,
                    leave=False,   # erase the live bar; the summary is the "Evaluated …" line
                    disable=not ddp.is_main(),
                )

                self._net.train(False)
                loss_metrics = {
                    name: MeanMetric().to(self._device) for name in self._losses.keys()
                }
                for m in metrics_for_loader.values():
                    m.reset()
                for m in loss_metrics.values():
                    m.reset()

                for batch, (source, labels) in enumerate(loader):
                    source, labels = self.set_to_device(source, labels)

                    predictions, losses_values = self.one_step_validate(source, labels)

                    losses_without_weights = {m: v[0] for m, v in losses_values.items()}
                    for k, m in loss_metrics.items():
                        m.update(losses_without_weights[k])

                    for k, m in metrics_for_loader.items():
                        preds_for_metric = predictions
                        if isinstance(preds_for_metric, torch.Tensor) and isinstance(
                            labels, torch.Tensor
                        ):
                            # Remove singleton non-batch dimensions (e.g. a binary
                            # channel), never dimension 0: batch size 1 is still a batch.
                            for dim in range(preds_for_metric.dim() - 1, 0, -1):
                                if preds_for_metric.dim() <= labels.dim():
                                    break
                                if preds_for_metric.size(dim) == 1:
                                    preds_for_metric = preds_for_metric.squeeze(dim)
                        m.update(preds_for_metric, labels)

                    # MultiDatasetMetric whose roster includes the current loader: accumulate
                    # with the source tag (compute happens later, after all datasets). Pass raw
                    # predictions/labels — the metric owns any reshaping (e.g. embeddings).
                    for mm in multi_metrics.values():
                        if loader_name in getattr(mm, "datasets", []):
                            mm.update(predictions, labels, dataset=loader_name)

                    train_progress.update(1)

                # DDP: reduce the distributed state of custom metrics across ranks
                # BEFORE compute() (validation is sharded via DistributedSampler).
                # The collective is called on ALL ranks symmetrically. torchmetrics
                # (loss_metrics and torchmetrics metrics) reduce themselves; custom
                # Metric objects — via their own dist_reduce (the base is a no-op).
                if ddp.is_ddp():
                    for m in metrics_for_loader.values():
                        dr = getattr(m, "dist_reduce", None)
                        if callable(dr):
                            dr()

                loss_metrics_values = {k: m.compute() for k, m in loss_metrics.items()}
                metrics_values = {k: m.compute() for k, m in metrics_for_loader.items()}

                # The live bar (leave=False) was erased; print one summary line —
                # elapsed time "Evaluated", losses+metrics as compact numbers
                # (not tensor(..., device='cuda:0'), otherwise the string overflows the terminal).
                train_progress.close()
                if ddp.is_main():
                    summary = {**loss_metrics_values, **metrics_values}
                    parts = ", ".join(f"{k}={_fmt_metric(v)}" for k, v in summary.items())
                    tqdm.write(f"--> Evaluated [{loader_name}]: {parts}")

                prefixed_losses = {f"{loader_name}/{k}": v for k, v in loss_metrics_values.items()}
                prefixed_metrics = {f"{loader_name}/{k}": v for k, v in metrics_values.items()}
                self._logger.log_test_losses(self._global_step, prefixed_losses)
                self._logger.log_test_metrics(self._global_step, prefixed_metrics)

                metrics_all_loaders[loader_name] = {
                    k: float(v.detach().cpu()) if isinstance(v, torch.Tensor) else float(v)
                    for k, v in metrics_values.items()
                }
                loss_metrics_all_loaders[loader_name] = {
                    k: float(v.detach().cpu()) if isinstance(v, torch.Tensor) else float(v)
                    for k, v in loss_metrics_values.items()
                }

            # ---- MultiDatasetMetric: finalize after iterating over ALL datasets ----
            # One dist_reduce + one compute per metric (not per loader). Ordinary metrics
            # are already fully computed above; this only runs the cross-dataset step.
            if multi_metrics:
                if ddp.is_main():
                    tqdm.write("--> Finalizing multi-dataset metrics...")
                if ddp.is_ddp():
                    # Gather each metric's buffers across ranks BEFORE compute — symmetric
                    # on all ranks (each saw only its DistributedSampler shard per dataset).
                    for mm in multi_metrics.values():
                        dr = getattr(mm, "dist_reduce", None)
                        if callable(dr):
                            dr()
                for mname, mm in multi_metrics.items():
                    val = mm.compute()
                    multi_metrics_values[mname] = (
                        float(val.detach().cpu()) if isinstance(val, torch.Tensor) else float(val)
                    )
                self._logger.log_test_metrics(
                    self._global_step,
                    {f"multi/{k}": v for k, v in multi_metrics_values.items()},
                )
                if ddp.is_main() and multi_metrics_values:
                    parts = ", ".join(f"{k}={_fmt_metric(v)}"
                                      for k, v in multi_metrics_values.items())
                    tqdm.write(f"--> Finalized multi-dataset metrics: {parts}")

        # ---- build the tracked-metrics dict honouring metrics_on ----
        if self._keep_best_config is not None and len(self._keep_best_config) > 0:
            current: Dict[str, float] = {}
            for name in self._keep_best_config.keys():
                if name in multi_metrics_values:      # cross-dataset metric — looked up by name
                    current[name] = multi_metrics_values[name]
                    continue
                ds_name = None
                if isinstance(self._metrics_on, Mapping):
                    ds_name = self._metrics_on.get(name, None)
                if ds_name is None:
                    ds_name = self._primary_test_name

                if (
                    ds_name in metrics_all_loaders
                    and name in metrics_all_loaders[ds_name]
                ):
                    current[name] = metrics_all_loaders[ds_name][name]
                elif (
                    ds_name in loss_metrics_all_loaders
                    and name in loss_metrics_all_loaders[ds_name]
                ):
                    current[name] = loss_metrics_all_loaders[ds_name][name]

            self._current_metrics_all = current if current else None
        else:
            self._current_metrics_all = None

        # ---- legacy _metric_to_track (single key, single dataset) ----
        key_for_legacy = None
        if self._keep_best_config is not None and len(self._keep_best_config) > 0:
            key_for_legacy = next(iter(self._keep_best_config.keys()))
        elif isinstance(self._keep_best_on, str):
            key_for_legacy = self._keep_best_on

        if key_for_legacy is not None:
            value_for_legacy = None
            if key_for_legacy in multi_metrics_values:      # cross-dataset metric — by name
                value_for_legacy = multi_metrics_values[key_for_legacy]
            else:
                ds_name = None
                if isinstance(self._metrics_on, Mapping):
                    ds_name = self._metrics_on.get(key_for_legacy, None)
                if ds_name is None:
                    ds_name = self._primary_test_name

                if (
                    ds_name in metrics_all_loaders
                    and key_for_legacy in metrics_all_loaders[ds_name]
                ):
                    value_for_legacy = metrics_all_loaders[ds_name][key_for_legacy]
                elif (
                    ds_name in loss_metrics_all_loaders
                    and key_for_legacy in loss_metrics_all_loaders[ds_name]
                ):
                    value_for_legacy = loss_metrics_all_loaders[ds_name][key_for_legacy]

            if value_for_legacy is not None:
                self._metric_to_track = value_for_legacy
                if self._best_metric_to_track is None:
                    self._best_metric_to_track = self._metric_to_track

        if ddp.is_ddp():
            self._eval_net = None

    _OPT_HPARAMS = ("lr", "weight_decay", "betas", "momentum", "eps",
                    "nesterov", "dampening", "amsgrad", "alpha", "rho", "lr_decay")

    def _warn_config_hparams_overridden(self, cfg_groups, loaded_groups):
        """On resume, the checkpoint's optimizer state (lr, weight_decay, …) overrides the
        config values the optimizer was just built from. Meanwhile non-optimizer config
        (e.g. batch_size) DOES apply — so a run can silently mix new and old settings and
        still look like it honoured the new config. Warn per overridden hyperparameter,
        pointing at `trainer.config.reset: true`. Rank 0 only."""
        if not ddp.is_main():
            return

        def _scalar(v):
            return v.item() if torch.is_tensor(v) and v.numel() == 1 else v

        def _differs(a, b):
            a, b = _scalar(a), _scalar(b)          # fused/capturable opts store lr as a tensor
            if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
                return list(a) != list(b)          # betas may round-trip tuple<->list
            return a != b

        # With an LR scheduler the live `lr` is the DECAYED value it last set, and the
        # checkpoint legitimately restores that trajectory — comparing it to the config's
        # base LR would warn on every scheduled resume. So compare the BASE LR (`initial_lr`,
        # which the scheduler stamps on each group) instead: warn only when the config's base
        # LR actually changed. weight_decay/betas/… are untouched by LR schedulers.
        has_sched = self._scheduler is not None
        diffs = []
        for i, (cg, lg) in enumerate(zip(cfg_groups, loaded_groups)):
            for k in self._OPT_HPARAMS:
                key = "initial_lr" if (k == "lr" and has_sched) else k
                if key in cg and key in lg and _differs(cg[key], lg[key]):
                    grp = f" (param group {i})" if len(loaded_groups) > 1 else ""
                    diffs.append(f"{k}{grp}: config {_scalar(cg[key])} -> checkpoint {_scalar(lg[key])}")
        if not diffs:
            return
        print(Fore.YELLOW, end="")
        print("--> WARNING: resume restored optimizer state from the checkpoint, so these "
              "config optimizer hyperparameters were NOT applied:")
        for d in diffs:
            print(f"      - {d}")
        print("    Other config (e.g. batch_size) DID apply, so the run mixes new and old "
              "settings. Set trainer.config.reset: true to start fresh from the config "
              "hyperparameters while keeping the checkpoint weights.")
        print(Fore.CYAN, end="")

    def load_from_checkpoint(self):
        if self._resume_from == 'last':
            ckpt, num = self._ckpt_manager.load_last_checkpoint(), 'last'
        else:
            ckpt, num = self._ckpt_manager.load_latest_checkpoint()
        # Strips the obsolete 'module.' prefix (old DataParallel/DDP checkpoints).
        ddp.load_state_dict_flexible(self._net, ckpt[CHECKPOINT_MODEL_KEYWORD])

        if self._reset:
            print("--> Resetting.\n")
            self._current_epoch = 1
            self._global_step = 0
        else:
            if self._resume_from == 'last':
                self._best_metrics_all = ckpt.get(CHECKPOINT_BEST_METRICS_KEYWORD)
            new_format = CHECKPOINT_GLOBAL_STEP_KEYWORD in ckpt
            if new_format:
                # New format (>= 0.10.7): stored `epoch` is COMPLETED epochs, so resume the
                # NEXT one — a finished epoch N no longer re-runs. Last resume keeps
                # global_step verbatim; numbered resume retains its legacy recalculation.
                self._current_epoch = int(ckpt[CHECKPOINT_EPOCH_KEYWORD]) + 1
                self._global_step = int(ckpt[CHECKPOINT_GLOBAL_STEP_KEYWORD])
            else:
                # Legacy checkpoint: stored `epoch` is the in-progress epoch — keep the old
                # semantics so an existing run resumes exactly as before (no epoch skipped).
                self._current_epoch = int(ckpt[CHECKPOINT_EPOCH_KEYWORD])
            # Snapshot the config-built hyperparameters BEFORE the checkpoint overwrites them,
            # then warn on every value the resume silently overrides (see the method).
            cfg_groups = [dict(g) for g in self._optimizer.param_groups]
            self._optimizer.load_state_dict(ckpt[CHECKPOINT_OPTIMIZER_KEYWORD])
            self._warn_config_hparams_overridden(cfg_groups, self._optimizer.param_groups)
            if self._scheduler is not None:
                sched_state = ckpt.get(CHECKPOINT_SCHEDULER_KEYWORD) or self._scheduler.state_dict()
                self._scheduler.load_state_dict(sched_state)
                if new_format and not ckpt.get(CHECKPOINT_SCHEDULER_STEPPED_KEYWORD, False):
                    # An end-of-epoch checkpoint is saved BEFORE that epoch's scheduler.step()
                    # (step is at the end of train_epoch, after the save), so the stored
                    # scheduler lags the completed-epoch count by one. The old resume re-ran the
                    # epoch and its trailing step() caught up; resuming at N+1 must reconcile it
                    # here, or every post-resume epoch trains one LR step behind. The scheduler
                    # is stepped once per completed epoch, so last_epoch == completed epochs;
                    # advance it by the shortfall (0 for mid-epoch/initial, 1 for end-of-epoch).
                    completed = int(ckpt[CHECKPOINT_EPOCH_KEYWORD])
                    last = int(getattr(self._scheduler, "last_epoch", completed))
                    import warnings as _warnings
                    with _warnings.catch_warnings():
                        _warnings.simplefilter("ignore")  # "step before optimizer.step" is expected here
                        for _ in range(max(0, completed - last)):
                            self._scheduler.step()
            if ckpt.get(CHECKPOINT_SCALER_KEYWORD):
                try:
                    self._scaler.load_state_dict(ckpt[CHECKPOINT_SCALER_KEYWORD])
                except Exception:
                    pass

        return num
