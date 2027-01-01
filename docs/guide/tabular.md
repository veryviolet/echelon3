# Tabular & Fit/Predict Models

echelon3 has a second training path for models that are **fit once rather than
trained by SGD**: sklearn estimators, gradient-boosted trees, and sklearn-compatible
tabular models. It uses the same YAML component model and the same `echelon3 train`
command, but replaces `net`, `optimizer`, `loss`, `dataloaders`, and `scheduler` with
a `model` section.

## Run the included example

From a source checkout:

```bash
cd examples/tabular
python gen_tabular_data.py --root ./tab_data
echelon3 train -cd . -cn credit_hgb device=cpu
```

This trains sklearn's `HistGradientBoostingClassifier`; no extra ML dependency is
needed. Other configs in the same directory switch only the `model:` block to
CatBoost, XGBoost, LightGBM, RandomForest, or logistic regression.

## A complete config

```yaml
model:
  module: sklearn.ensemble
  type: HistGradientBoostingClassifier
  config: { max_iter: 150, learning_rate: 0.1, max_depth: 6 }

data:
  train:
    module: echelon3.data.tabular
    type: TabularDataset
    config: { path: tab_data/train.csv, target: default }
  test:
    module: echelon3.data.tabular
    type: TabularDataset
    config: { path: tab_data/test.csv, target: default }

metrics:
  - auc: { module: echelon3.metrics.tabular, type: AUC }
  - logloss: { module: echelon3.metrics.tabular, type: LogLoss }

trainer:
  module: echelon3.trainers.estimator
  type: EstimatorTrainer
  config: { keep_best_on: auc }

target: { path: ./out_tab, checkpoints_to_keep: 1 }
```

The objective belongs to the model (for example, CatBoost's `loss_function`), not to
a separate `loss:` section. `trainer.config.keep_best_on` selects values to report;
there is only one fit and one saved bundle, so it does not choose among SGD epochs.

`TabularDataset` reads CSV, TSV, Parquet, Feather, and JSON files, an in-memory
`frame:`, or SQL (`source: sql`, `sql:`/`table:`, and `connection:`). A connection
string requires SQLAlchemy; an already-open DBAPI connection works without it.
Parquet/Feather support additionally requires the corresponding pandas engine.

## Feature preprocessing

Use `feature_transform:` when an engine needs numeric, imputed, encoded, or scaled
features:

```yaml
feature_transform:
  module: echelon3.data.tabular
  type: TabularPreprocessor
  config:
    num_impute: median
    scale: true
    cat_impute: most_frequent
    encode: onehot       # or ordinal
```

`TabularPreprocessor` wraps a sklearn `ColumnTransformer`. It is fitted on training
data only, then applied to validation/test data and saved in the inference bundle.
When `trainer.config.eval_set: true` passes the first test set to `model.fit` for
early stopping, its features go through the same fitted transform.

For CatBoost's native categorical handling, set
`trainer.config.use_categorical: true` and declare the columns in the dataset's
`categorical:` list; normally leave `feature_transform` off in that case.
`trainer.config.fit_kwargs` adds explicit keyword arguments to `model.fit`.

## Multiple targets

Set the dataset target to a list and use `MultiTargetEstimatorTrainer`. The trainer
clones the model per target and fits each one only on rows where that target is not
NaN:

```yaml
data:
  train:
    module: echelon3.data.tabular
    type: TabularDataset
    config: { path: train.csv, target: [solubility, toxicity] }
  test:
    module: echelon3.data.tabular
    type: TabularDataset
    config: { path: test.csv, target: [solubility, toxicity] }
metrics:
  - mae: { module: echelon3.metrics.tabular, type: MAE }
  - r2: { module: echelon3.metrics.tabular, type: R2 }
trainer:
  module: echelon3.trainers.estimator
  type: MultiTargetEstimatorTrainer
target: { path: ./out_multi, checkpoints_to_keep: 1 }
```

A target with no labelled training rows is skipped. Regression metrics are computed
per target and per test set. `fit_kwargs` are forwarded; a 1-D `sample_weight` is
masked to each target's labelled rows. Automatic `eval_set` and `use_categorical`
are not supported by the multi-target trainer and raise a clear error.

## Inference

The saved `checkpoint-N.tar` is a self-contained bundle with the fitted model(s),
feature pipeline, feature names, target metadata, and reported metrics:

```python
from echelon3.inference.tabular import load_bundle, predict

bundle = load_bundle("./out_tab")       # directory or an explicit checkpoint file
scores = predict(bundle, "new_rows.csv")
```

`predict` also accepts a pandas DataFrame or an ndarray. Single-target bundles return
an ndarray; multi-target bundles return `{target: ndarray}`. Classifiers return the
positive-class probability for binary `predict_proba` output; regressors return raw
predictions.

!!! warning "Load only trusted bundles"
    Estimator bundles contain pickled Python models and are loaded with
    `torch.load(..., weights_only=False)`. Do not load bundles from untrusted sources.

See [Config Schema](../reference/config-schema.md) for the SGD sections and
[Built-in Components](../reference/components.md) for the tabular catalog.
