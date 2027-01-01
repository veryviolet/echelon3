# Anatomy of a Run

Once `echelon3 train` has assembled the components (see
[How It Works](how-it-works.md)), control passes to the trainer's `train()` method.
This page describes what the built-in `echelon3.trainers.baseline.Trainer` does, so
that the `trainer` section of a config makes sense.

## Resume-or-start

`train()` first asks the checkpoint manager what already exists under `target.path`:

- **No checkpoints** → start from scratch at epoch 1, initialize the network.
- **Checkpoints present** → load the latest, recompute the global step, re-run
  validation to re-establish the "best so far" metrics, then continue.

Before the first training epoch, the trainer validates the initial (or restored)
weights and saves a numbered baseline whose recorded completed-epoch count is 0.
Each checkpoint stores completed epochs, `global_step`, model/optimizer/scheduler/
scaler state, and metric objects. Re-running the same command
against a populated `target.path` therefore *resumes*; point it at a fresh
directory to start over.

With `trainer.config.save_last: true`, a separate `last.tar` also captures every
complete epoch after its scheduler step, including best-metric thresholds. Explicit
`trainer.config.resume_from: last` restores that snapshot; the default remains the
highest numbered checkpoint. An interrupted partial epoch never overwrites `last.tar`.

## The epoch loop

For each epoch the trainer iterates the train dataloader and, at each step, calls
`one_step_train`. A step:

1. zeroes gradients at the start of an accumulation window,
2. runs the forward pass,
3. computes each configured loss and multiplies it by its weight,
4. sums them, backpropagates, and steps the optimizer at the window boundary,
5. logs per-loss values.

With `grad_accum_steps: N`, gradients synchronize and the optimizer steps every N
micro-batches. A shorter final window uses its actual length and is also stepped at
epoch end; windows never leak into the next epoch.

!!! note "Optimizers that need a closure"
    Optimizers whose class name is `SAMOptimizer`, `ASAM`, or `LBFGS` are stepped with a
    closure (they evaluate the model more than once per step); everything else uses
    the standard `loss.backward(); optimizer.step()` path. This is detected
    automatically from the optimizer you configured.

Predictions with trailing singleton dimensions are squeezed to line up with the
labels, so a network that emits `(N, C, 1, 1)` still matches `(N,)` class labels
without extra config.

At the end of each epoch the LR scheduler is stepped.

## Validation and keep-best

Validation runs several times per epoch, controlled by
`trainer.config.times_to_validate_per_epoch`. Each validation pass resets the
metrics, runs the test loader(s), and logs the results. With multiple named test
sets (see the [config schema](../reference/config-schema.md)), metrics are logged
per set as `{set_name}/{metric}`.

Checkpoints are saved based on `keep_best_on`. It can be:

- a single metric or loss name (metrics default to maximise, losses to minimise),
- a list of metric names,
- or a mapping with per-metric modes — `directional` (`direction: high|low`) or
  `tolerance` (`tolerance_value`: permits a relative regression within the specified band).

When several metrics are tracked they are combined with **AND** — there is no OR,
weighted, or priority mode: a checkpoint is saved only on a validation where **all**
of them improve together, so multi-metric saves are rare. The checkpoint manager keeps
the most recent `target.checkpoints_to_keep` files.

## A minimal `trainer` section

```yaml
trainer:
  module: echelon3.trainers.baseline
  type: Trainer
  config:
    epochs: 50
    times_to_validate_per_epoch: 1
    keep_best_on:
      accuracy:
        mode: directional
        direction: high
```

## Multi-GPU and logging

- Multiple GPUs run as `DistributedDataParallel` — one process per GPU, spawned by
  echelon3's built-in launcher (`gpus=[...]`) or by `torchrun`; a single GPU / CPU
  runs in-process. (DataParallel was removed in 0.5.0.) See
  [Multi-GPU (DDP)](../guide/ddp.md).
- Logging and checkpoint writing happen on rank 0 only. Non-main ranks get a
  no-op logger, so nothing is double-written.

## Other trainers

`echelon3.trainers.multihead.MultiHeadTrainer` handles networks that emit a dict of
per-head predictions with matching dict labels (multi-head binary segmentation).
`echelon3.trainers.pair.PairTrainer` handles two-image inputs. The estimator family
for fit/predict tabular models is documented in
[Tabular & Fit/Predict Models](../guide/tabular.md).
Select it the same way — by pointing the `trainer` section at it. Custom trainers
in your own repo work identically; subclass `Trainer` and reference it by import
path.
