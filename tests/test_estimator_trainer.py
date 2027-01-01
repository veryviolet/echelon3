"""P0: fit/predict path (EstimatorTrainer) — table -> fit -> eval -> save bundle ->
inference from the bundle. Model is sklearn (no external dependencies)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from echelon3.data.tabular import TabularDataset
from echelon3.metrics.tabular import AUC, Gini, KS, LogLoss
from echelon3.trainers.estimator import EstimatorTrainer
from echelon3.checkpoint.manager import CheckpointManager
from echelon3.inference.tabular import load_bundle, predict


class _RecordingModel:
    """Picklable estimator double that captures the exact fit/eval_set features."""

    def fit(self, X, y, eval_set=None):
        self.train_features = np.asarray(X)
        self.eval_features = np.asarray(eval_set[0][0])
        self.eval_target = np.asarray(eval_set[0][1])
        return self

    def predict(self, X):
        return np.zeros(len(X))


class _NoEvalSetModel:
    def __init__(self):
        self.fit_calls = 0

    def fit(self, X, y):
        self.fit_calls += 1
        return self

    def predict(self, X):
        return np.zeros(len(X))


class _BrokenFitModel:
    def __init__(self):
        self.fit_calls = 0

    def fit(self, X, y, eval_set=None):
        self.fit_calls += 1
        raise TypeError("internal fitting failure")


class _MultiRecordingModel:
    fit_calls = []

    def get_params(self, deep=True):
        return {}

    def fit(self, X, y, sample_weight=None):
        type(self).fit_calls.append((list(y), sample_weight))
        return self

    def predict(self, X):
        return np.zeros(len(X))


class _SupervisedTransform:
    seen_y = None

    def fit_transform(self, X, y):
        type(self).seen_y = y
        return X.to_numpy()

    def transform(self, X):
        return X.to_numpy()


def _frame(n, seed):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    p = 1.0 / (1.0 + np.exp(-(1.5 * x1 - 1.0 * x2)))
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def test_estimator_end_to_end(tmp_path):
    train = TabularDataset(target="y", frame=_frame(600, 0))
    test = TabularDataset(target="y", frame=_frame(300, 1))
    assert train.feature_names == ["x1", "x2"]  # target excluded

    trainer = EstimatorTrainer(
        model=LogisticRegression(),
        train_data=train, test_data=test,
        metrics={"auc": AUC(), "gini": Gini(), "ks": KS(), "ll": LogLoss()},
        ckpt_manager=CheckpointManager(path=str(tmp_path), checkpoints_to_keep=1),
        keep_best_on=["auc"],
    )
    results = trainer.train()

    assert "test" in results
    assert 0.5 < results["test"]["auc"] <= 1.0        # separable signal -> better than chance
    assert abs(results["test"]["gini"] - (2 * results["test"]["auc"] - 1)) < 1e-9

    # requirement #3: saved bundle is a self-contained inference artifact
    # Unrelated files must not masquerade as a newer numbered checkpoint.
    (tmp_path / "checkpoint-backup-999.tar").write_text("not a checkpoint")
    bundle = load_bundle(str(tmp_path))
    assert bundle["features"] == ["x1", "x2"] and bundle["target"] == "y"
    preds = predict(bundle, _frame(40, 2))
    assert preds.shape[0] == 40 and preds.min() >= 0.0 and preds.max() <= 1.0


def _frame_cat(n, seed):
    """Categorical string column + missing values — raw data that LogReg cannot digest."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    home = rng.choice(["own", "rent", "mortgage"], size=n)
    bump = np.where(home == "own", 0.8, np.where(home == "rent", -0.5, 0.2))
    p = 1.0 / (1.0 + np.exp(-(1.2 * x1 + bump)))
    y = (rng.random(n) < p).astype(int)
    x1 = x1.copy()
    x1[::37] = np.nan  # missing values
    return pd.DataFrame({"x1": x1, "home": home, "y": y})


def test_feature_transform_enables_categorical(tmp_path):
    from echelon3.data.tabular import TabularPreprocessor
    trainer = EstimatorTrainer(
        model=LogisticRegression(max_iter=200),
        train_data=TabularDataset(target="y", frame=_frame_cat(600, 0)),
        test_data=TabularDataset(target="y", frame=_frame_cat(300, 1)),
        metrics={"auc": AUC()},
        ckpt_manager=CheckpointManager(path=str(tmp_path), checkpoints_to_keep=1),
        feature_transform=TabularPreprocessor(scale=True),   # impute+scale num, impute+onehot cat
    )
    results = trainer.train()   # without feature_transform this would fail (strings + NaN)
    assert results["test"]["auc"] > 0.5

    # inference from the bundle re-applies the same fitted transform
    bundle = load_bundle(str(tmp_path))
    assert bundle["feature_transform"] is not None
    preds = predict(bundle, _frame_cat(50, 2))
    assert preds.shape[0] == 50 and 0.0 <= preds.min() and preds.max() <= 1.0


def test_feature_transform_is_applied_to_eval_set(tmp_path):
    """Early-stopping validation features must match the transformed training features."""
    from echelon3.data.tabular import TabularPreprocessor

    train_frame = _frame(80, 3)
    test_frame = _frame(30, 4)
    model = _RecordingModel()
    trainer = EstimatorTrainer(
        model=model,
        train_data=TabularDataset(target="y", frame=train_frame),
        test_data=TabularDataset(target="y", frame=test_frame),
        metrics={},
        ckpt_manager=CheckpointManager(path=str(tmp_path), checkpoints_to_keep=1),
        feature_transform=TabularPreprocessor(scale=True),
        eval_set=True,
    )
    trainer.train()

    train_x = train_frame[["x1", "x2"]]
    test_x = test_frame[["x1", "x2"]]
    expected = (test_x - train_x.mean()) / train_x.std(ddof=0)
    np.testing.assert_allclose(model.eval_features, expected.to_numpy())
    np.testing.assert_array_equal(model.eval_target, test_frame["y"].to_numpy())


def test_unsupported_auto_eval_set_retries_without_it(tmp_path):
    model = _NoEvalSetModel()
    trainer = EstimatorTrainer(
        model=model,
        train_data=TabularDataset(target="y", frame=_frame(40, 5)),
        test_data=TabularDataset(target="y", frame=_frame(20, 6)),
        metrics={}, ckpt_manager=CheckpointManager(path=str(tmp_path)), eval_set=True,
    )
    trainer.train()
    assert model.fit_calls == 1


def test_internal_fit_type_error_is_not_retried(tmp_path):
    import pytest
    model = _BrokenFitModel()
    trainer = EstimatorTrainer(
        model=model,
        train_data=TabularDataset(target="y", frame=_frame(40, 5)),
        test_data=TabularDataset(target="y", frame=_frame(20, 6)),
        metrics={}, ckpt_manager=CheckpointManager(path=str(tmp_path)), eval_set=True,
    )
    with pytest.raises(TypeError, match="internal fitting failure"):
        trainer.train()
    assert model.fit_calls == 1


def test_categorical_names_cannot_target_transformed_matrix(tmp_path):
    import pytest
    from echelon3.data.tabular import TabularPreprocessor
    trainer = EstimatorTrainer(
        model=LogisticRegression(),
        train_data=TabularDataset(target="y", frame=_frame_cat(40, 0), categorical=["home"]),
        test_data=None, metrics={}, ckpt_manager=CheckpointManager(path=str(tmp_path)),
        feature_transform=TabularPreprocessor(), use_categorical=True,
    )
    with pytest.raises(ValueError, match="use_categorical.*feature_transform"):
        trainer.train()


def test_multitarget_all_nan_target_skipped(tmp_path):
    """M1: a target that is all-NaN in train must not crash the whole run — we skip it."""
    import pytest
    from sklearn.linear_model import LinearRegression
    from echelon3.trainers.estimator import MultiTargetEstimatorTrainer
    from echelon3.metrics.tabular import MAE

    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["ta"] = df["x1"] + rng.normal(0, 0.1, n)
    df["tb"] = np.nan                                   # endpoint with no measurements
    trainer = MultiTargetEstimatorTrainer(
        model=LinearRegression(),
        train_data=TabularDataset(target=["ta", "tb"], frame=df),
        test_data=TabularDataset(target=["ta", "tb"], frame=df.copy()),
        metrics={"mae": MAE()},
        ckpt_manager=CheckpointManager(path=str(tmp_path), checkpoints_to_keep=1),
    )
    trainer.train()                                     # does not crash on tb
    assert set(load_bundle(str(tmp_path))["models"]) == {"ta"}   # tb skipped


def test_multitarget_string_labels_supervised_transform_and_weights(tmp_path):
    from echelon3.trainers.estimator import MultiTargetEstimatorTrainer

    train = pd.DataFrame({"x": [1.0, 2.0, 3.0], "label": ["cat", None, "dog"]})
    test = pd.DataFrame({"x": [4.0, 5.0], "label": ["cat", None]})
    _MultiRecordingModel.fit_calls = []
    trainer = MultiTargetEstimatorTrainer(
        model=_MultiRecordingModel(),
        train_data=TabularDataset(target=["label"], frame=train),
        test_data=TabularDataset(target=["label"], frame=test),
        metrics={}, ckpt_manager=CheckpointManager(path=str(tmp_path)),
        feature_transform=_SupervisedTransform(), fit_kwargs={"sample_weight": [1, 2, 3]},
    )
    trainer.train()
    labels, weights = _MultiRecordingModel.fit_calls[0]
    assert labels == ["cat", "dog"]
    np.testing.assert_array_equal(weights, [1, 3])
    assert _SupervisedTransform.seen_y is not None
    seen_labels = _SupervisedTransform.seen_y["label"]
    assert seen_labels.iloc[0] == "cat" and seen_labels.iloc[2] == "dog"
    assert pd.isna(seen_labels.iloc[1])  # pandas 3 may normalize None to NaN


def test_multitarget_rejects_silently_ignored_fit_options(tmp_path):
    import pytest
    from echelon3.trainers.estimator import MultiTargetEstimatorTrainer
    trainer = MultiTargetEstimatorTrainer(
        model=LogisticRegression(),
        train_data=TabularDataset(target=["label"], frame=pd.DataFrame({"x": [1], "label": [0]})),
        test_data=None, metrics={}, ckpt_manager=CheckpointManager(path=str(tmp_path)),
        eval_set=True,
    )
    with pytest.raises(ValueError, match="eval_set"):
        trainer.train()


def test_estimator_rejects_multitarget(tmp_path):
    """m2: a single EstimatorTrainer must not silently train on only the first of a list of targets."""
    import pytest
    df = pd.DataFrame({"x": np.arange(20.0), "y1": np.arange(20.0), "y2": np.arange(20.0)})
    trainer = EstimatorTrainer(
        model=LogisticRegression(),
        train_data=TabularDataset(target=["y1", "y2"], frame=df),
        test_data=None, metrics={},
        ckpt_manager=CheckpointManager(path=str(tmp_path), checkpoints_to_keep=1),
    )
    with pytest.raises(ValueError):
        trainer.train()


def test_multi_test_sets(tmp_path):
    trainer = EstimatorTrainer(
        model=LogisticRegression(),
        train_data=TabularDataset(target="y", frame=_frame(400, 0)),
        test_data={"a": TabularDataset(target="y", frame=_frame(150, 1)),
                   "b": TabularDataset(target="y", frame=_frame(150, 2))},
        metrics={"auc": AUC()},
        ckpt_manager=CheckpointManager(path=str(tmp_path), checkpoints_to_keep=1),
    )
    results = trainer.train()
    assert set(results) == {"a", "b"}
