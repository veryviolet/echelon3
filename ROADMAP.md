# Roadmap

echelon3 is developed in small, backward-compatible releases. Priorities are driven
by reproducible user workflows rather than a fixed calendar.

## Current focus

- Reliable custom PyTorch training: checkpoint/resume correctness, DDP behavior,
  profiling, metrics, and predictable resource cleanup.
- Reproducible examples with real datasets and documented metrics for computer
  vision and fit/predict tabular models.
- Clear component/config reference, migration guidance, and agent-facing skills.
- Easy installation and verification across supported Python versions and CPU/GPU
  environments.

## Next candidates

- More real-world, small-footprint example projects and benchmark comparisons.
- Better checkpoint metadata and safer weight-only interchange options.
- Additional tests for optional extras and heterogeneous distributed setups.
- More reusable exporters/evaluators where the existing component model is a good fit.
- Wider verification of the shared skill across agent harnesses.

## Explicitly out of scope for the core

Standard LLM/VLM SFT and post-training (LoRA/QLoRA, DPO, GRPO) are better served by
specialized ecosystems such as TRL, Unsloth, and ms-swift. echelon3 remains focused
on custom PyTorch architectures, computer vision, and fit/predict models; it does
not aim to replicate those model zoos and optimization stacks.

Feature requests are welcome through GitHub issues. Inclusion depends on a concrete
use case, maintenance cost, and compatibility with the component model.
