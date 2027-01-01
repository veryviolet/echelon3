# Examples

## Real datasets, verified metrics

- [`digits/`](digits/) — handwritten images → MLP → best validation accuracy
  `0.9598` on CPU, and `0.9600` with ONNX export.
- [`tabular/breast_cancer.yaml`](tabular/breast_cancer.yaml) — Breast Cancer
  Wisconsin → logistic regression → validation ROC AUC `0.9977` and a
  self-contained inference bundle.

See the [real-dataset guide](https://veryviolet.github.io/echelon3/guide/real-examples/)
for commands and artifact examples.

## Synthetic smoke workflows

- `configs/smoke.yaml` + `gen_smoke_data.py` — tiny classifier used in CI.
- `detector/` — CenterNet-style detection with generated boxes.
- `segmentation/` — semantic segmentation with generated masks.
- `tabular/credit_*.yaml` + `gen_tabular_data.py` — fit/predict engine swapping
  on a synthetic credit-scoring-like table.

Every example includes a config and a data generator or a dataset bundled with
scikit-learn, so no private data is needed.
