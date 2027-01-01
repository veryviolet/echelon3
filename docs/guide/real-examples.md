# Real Dataset Examples

These examples use real datasets bundled with scikit-learn, so they need no
external data download and reproduce on CPU.

## 32-second agent demo

Edited highlights from a real OpenClaw run: the agent writes `digits.yaml`, trains
with the public echelon3 0.14.3 wheel, reports `0.9688` validation accuracy, and
verifies the artifacts. An independent fresh-model evaluation confirms the same
accuracy to four decimal places.

![Real OpenClaw agent demo](../assets/echelon3-agent-demo.gif)

[Watch MP4](../assets/echelon3-agent-demo.mp4) ·
[Read the evidence log](../assets/echelon3-agent-demo.md)

## Digits: images → MLP → ONNX

The `examples/digits` project trains a small MLP on 1,347 handwritten-digit
images and validates on 450 held-out images (fixed stratified split).

```bash
cd examples/digits
echelon3 train -cd . -cn digits device=cpu
```

Verified with echelon3 0.14.3:

- **Best validation accuracy:** `0.9598`.
- **ONNX validation accuracy after export:** `0.9600` (one additional correct
  prediction from the exported best checkpoint, `432/450`).
- 20 epochs, a best checkpoint plus `last.tar`, and no external data download.

Export with `echelon3[export]` installed:

```bash
echelon3 export -cd . -cn digits device=cpu
```

See the [example README](https://github.com/veryviolet/echelon3/tree/master/examples/digits)
for files and output overrides.

## Breast Cancer Wisconsin: fit/predict → inference bundle

The `examples/tabular/breast_cancer.yaml` config trains logistic regression on
426 diagnostic rows and validates on 143. The preprocessing pipeline is fitted on
training data only and stored with the model.

```bash
cd examples/tabular
echelon3 train -cd . -cn breast_cancer device=cpu
```

Verified with echelon3 0.14.3:

- **ROC AUC:** `0.9977`.
- **Gini:** `0.9954`; **KS:** `0.9811`; **LogLoss:** `0.0679`.
- A self-contained `checkpoint-N.tar` with the model, fitted feature transform,
  feature names, target metadata, and reported metrics.

Load the trusted bundle and predict on new rows:

```python
from echelon3.inference.tabular import load_bundle, predict

bundle = load_bundle("./targets/breast_cancer")
scores = predict(bundle, "new_rows.csv")
```

See the [tabular examples](https://github.com/veryviolet/echelon3/tree/master/examples/tabular)
for the full config and additional engines.
