# Agent demo evidence

This is an edited evidence log for the `echelon3-agent-demo.mp4` and `.gif`
highlights. It records a real OpenClaw task and an independent checkpoint check;
it is not a synthetic training log.

## Prompt given to the agent

> Use the echelon3 skill. In this isolated demo project, create `digits.yaml` for
> the existing `DigitsDataset` and `DigitsNet` (do not edit their Python files).
> Configure 20 epochs, CPU, CrossEntropyLoss, MulticlassAccuracy, AdamW 0.002,
> CosineAnnealingLR, best-accuracy checkpoints and `last.tar`. Run training with
> the public echelon3 0.14.3 release, verify accuracy >= 0.90 and the artifacts.

## What the agent created and ran

The agent wrote `/tmp/echelon3-agent-demo/digits.yaml` with the requested
components, then ran from `/tmp/echelon3-agent-demo`:

```bash
/tmp/echelon3-agent-demo-venv/bin/echelon3 train -cd . -cn digits device=cpu
```

The environment was created with `uv` and contained the public
`echelon3==0.14.3` wheel. The agent did not modify `digits_data.py` or
`digits_net.py` and did not install additional packages.

## Agent's final report

- Config: `/tmp/echelon3-agent-demo/digits.yaml`.
- Best validation accuracy: **0.9688** at epoch 13 (`ce=0.1435`).
- Final-epoch validation accuracy: **0.9619** (`ce=0.1364`).
- Artifacts: `/tmp/echelon3-agent-demo/out/digits/checkpoint-13.tar` and
  `/tmp/echelon3-agent-demo/out/digits/last.tar`.

## Independent verification (not written by the agent)

`checkpoint-13.tar` was loaded into a fresh `DigitsNet` and evaluated against all
450 held-out images. Result:

```text
independent best-checkpoint accuracy: 0.9688888888888889
epoch/global_step: 13 286
saved best: {'accuracy': 0.9688182473182678}
```

The numbered checkpoint's recorded completed epoch is 13; its global step is 286.
The saved best-metric value and the independent forward pass agree to four
decimal places. The agent exceeded the required `0.90` threshold.
