# Real image example: Digits CNN

Train a small multilayer perceptron on the **real handwritten Digits dataset**
(1,797 grayscale 8×8 images, 10 classes) bundled with scikit-learn. No dataset
download or external service is required.

## Train and validate on CPU

From this directory:

```bash
echelon3 train -cd . -cn digits device=cpu
```

The fixed stratified split has 1,347 training and 450 validation images. Training
runs for 20 epochs and saves the best checkpoint by accuracy plus `last.tar`.
The verified best validation accuracy is **0.9598** on CPU (expect **above 0.95**). Checkpoints and
TensorBoard events are written to `./targets/digits`; override the location with
`DIGITS_TARGET=/tmp/digits-demo`.

## Export to ONNX

After training, with `echelon3[export]` installed:

```bash
echelon3 export -cd . -cn digits device=cpu
```

This writes `./targets/digits/digits.onnx`, accepting an NCHW `uint8` image tensor
and applying the same `/16` scaling used by the dataset. Verified ONNX validation
accuracy: **0.9600** (`432/450`).

## Files

- `digits_data.py` — deterministic stratified split and tensor conversion.
- `digits_net.py` — a small dependency-free MLP baseline.
- `digits.yaml` — data, model, losses, metric, optimizer, scheduler, trainer,
  checkpoint retention, and ONNX export in one config.
