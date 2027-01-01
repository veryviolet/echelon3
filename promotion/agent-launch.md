# Agent-community launch kit

## Core message

**Agent-ready PyTorch training: YAML in, trained model out.**

In a real OpenClaw run, the agent wrote a training config, used the public
`echelon3==0.14.3` wheel, and reached **0.9688 validation accuracy** on the real
Digits dataset. A separate fresh-model evaluation confirmed the same result to
four decimal places.

- 32-second video: https://github.com/veryviolet/echelon3/blob/master/docs/assets/echelon3-agent-demo.mp4
- Evidence log: https://github.com/veryviolet/echelon3/blob/master/docs/assets/echelon3-agent-demo.md
- Framework and quickstarts: https://github.com/veryviolet/echelon3
- Real examples: https://veryviolet.github.io/echelon3/guide/real-examples/
- Agent skill: https://clawhub.ai/veryviolet/skills/echelon3

## OpenClaw / ClawHub post

**Agent-ready PyTorch training: YAML in, trained model out**

I asked OpenClaw to create an echelon3 config, train on real handwritten digits,
and verify the result. It produced `digits.yaml`, used the public 0.14.3 wheel,
and reached **0.9688 validation accuracy**. I independently loaded the best
checkpoint and got the same score.

echelon3 is a config-driven PyTorch/tabular training framework with no component
registry: every piece is `module` + `type` + `config`. It includes DDP,
checkpoints/resume, ONNX, inference bundles, and agent plugins for five harnesses.

The shared skill is now on ClawHub and passed its security audit:

```bash
openclaw skills install @veryviolet/echelon3 --version 0.1.25
```

32-second demo: https://github.com/veryviolet/echelon3/blob/master/docs/assets/echelon3-agent-demo.mp4
Quickstart and verified metrics: https://veryviolet.github.io/echelon3/guide/real-examples/
Try it and tell me which component/workflow you want next.

## Codex post

**Your coding agent can now write and run echelon3 training configs**

A real agent-run shows config creation → CPU training → best-checkpoint
verification, with `0.9688` accuracy on real images and an evidence log.

Why echelon3:

- no component registry or training-loop boilerplate;
- your own PyTorch classes load via `module`/`type`/`config`;
- DDP, resume, best/last checkpoints and ONNX export;
- tabular fit/predict with self-contained inference bundles;
- one shared skill for Codex, Claude Code, Grok, Kimi Code and OpenClaw.

```bash
codex plugin marketplace add veryviolet/echelon3-agent-skills
codex plugin add echelon3@veryviolet
```

Then ask:

> Create an echelon3 config for my dataset, train on CPU, validate the result,
> and export the best model to ONNX.

Demo: https://github.com/veryviolet/echelon3/blob/master/docs/assets/echelon3-agent-demo.mp4
Docs: https://veryviolet.github.io/echelon3/guide/real-examples/

## Claude Code post

**Claude Code + echelon3: YAML in, trained model out**

The agent writes the config, runs public echelon3 0.14.3 and verifies the best
checkpoint. In the recorded Digits run it reached `0.9688` validation accuracy;
an independent evaluation confirmed it.

Install the shared skill in Claude Code:

```text
/plugin marketplace add veryviolet/echelon3-agent-skills
/plugin install echelon3@veryviolet
```

Useful first prompt:

> Inspect my dataset and training goal, write an echelon3 YAML config, run a
> small CPU baseline, explain the metric, and export the best checkpoint.

32-second demo: https://github.com/veryviolet/echelon3/blob/master/docs/assets/echelon3-agent-demo.mp4
Verified real examples: https://veryviolet.github.io/echelon3/guide/real-examples/
Security-audited OpenClaw skill: https://clawhub.ai/veryviolet/skills/echelon3

## Evidence suitable for captions

- Agent-written `digits.yaml`, no edits to dataset/model Python files.
- Best validation accuracy `0.9688` at epoch 13; final epoch `0.9619`.
- Independent evaluation of all 450 held-out images: `0.9688889`.
- Separate example exports: Digits `0.9598` train / `0.9600` ONNX; Breast Cancer
  ROC AUC `0.9977` with self-contained inference bundle.
