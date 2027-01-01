# Contributing to echelon3

Thanks for helping improve echelon3. Small, reproducible changes are easiest to
review: a focused pull request, a short config, and a test that demonstrates the
behavior.

## Set up a development environment

Python 3.10+ is supported. The project uses `uv` for Python environments:

```bash
git clone https://github.com/veryviolet/echelon3.git
cd echelon3
uv venv
uv pip install -e '.[test,export,docs]'
```

On a CPU-only host, install the CPU PyTorch wheels into that environment first:

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -e '.[test,export,docs]'
```

## Before opening a pull request

Run the checks relevant to your change:

```bash
uv run pytest -q
uv build
uv run mkdocs build --strict
```

For a bug fix, add a regression test that fails on the previous version and passes
with your change. Do not weaken an existing test merely to make it pass. For a new
component, include a minimal YAML example and document its injected arguments and
input/output shapes.

If you change agent-facing behavior, update **both** files in
[echelon3-agent-skills](https://github.com/veryviolet/echelon3-agent-skills):
`echelon3-core.md` (source) and `plugins/echelon3/skills/echelon3/SKILL.md`
(frontmatter plus the same body). Validate their diff, JSON manifests, and the
relevant harness installation when possible.

## Pull request guidelines

- Keep the public API and existing configs backward compatible unless the change
  explicitly discusses a migration.
- Use English for code comments, docs, commit messages, and examples.
- Explain the failure scenario, the chosen fix, and what you actually tested.
  Separate CPU/GPU and single-/multi-GPU verification when relevant.
- Avoid unrelated formatting or generated artifacts (`site/`, `dist/`, `targets/`,
  outputs, virtual environments, and `__pycache__`).
- Link the issue your PR addresses, or describe a self-contained reproduction if no
  issue exists.

Maintainers handle version bumps, tags, PyPI publication, and docs deployment. Do
not include a version bump in a routine contribution unless asked.

## Reporting problems

Use the **Bug report** issue form and include your echelon3/Python/PyTorch versions,
a minimal config, the command, and the complete error. Remove private data, access
tokens, internal hostnames, and credentials before posting. Do not upload
untrusted checkpoints: full training checkpoints and estimator bundles contain
pickled Python objects.
