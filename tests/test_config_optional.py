"""Parameters with sensible defaults are optional in the config: create_* and Trainer
do not fail when a section/key is omitted (echelon3 0.7.3)."""
import sys
import pytest
import torch
from omegaconf import OmegaConf

from echelon3 import creator
from echelon3.trainers.baseline import Trainer

from tests._fixtures import tiny_loader


def _c(d):
    return OmegaConf.create(d)


# ---- the config block is optional for ANY component (a single rule) ----
def test_create_net_without_config():
    net = creator.create_net(_c({"module": "torch.nn", "type": "Identity"}))
    assert isinstance(net, torch.nn.Identity)


def test_create_single_dataset_without_config():
    ds = creator.create_single_dataset(
        _c({"module": "tests._fixtures", "type": "TinyPairs"}),
        augment=None, preprocess=None,
    )
    assert len(ds) == 8


def test_create_scheduler_without_config():
    opt = torch.optim.SGD(torch.nn.Linear(2, 2).parameters(), lr=0.1)
    sch = creator.create_scheduler(
        _c({"module": "torch.optim.lr_scheduler", "type": "ConstantLR"}), opt,
    )
    assert sch is not None


def test_create_single_dataloader_without_config():
    dl = creator.create_single_dataloader(
        _c({"module": "torch.utils.data", "type": "DataLoader"}),
        dataset=[1, 2, 3],
    )
    assert dl is not None


def test_component_config_may_be_explicit_null():
    net = creator.create_net(_c({"module": "torch.nn", "type": "Identity", "config": None}))
    assert isinstance(net, torch.nn.Identity)


def test_file_component_is_registered_during_import(tmp_path):
    path = tmp_path / 'local_component.py'
    path.write_text('class Component:\n    pass\n')
    try:
        component = creator.get_attr_from_module(str(path), 'Component')
        assert component.__module__ == 'local_component'
        assert isinstance(sys.modules['local_component'], type(sys))
    finally:
        sys.modules.pop('local_component', None)


def test_package_import_error_preserves_original_cause(tmp_path, monkeypatch):
    package = tmp_path / 'broken_component_package'
    package.mkdir()
    (package / '__init__.py').write_text('raise ImportError("missing optional dependency")\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with pytest.raises(RuntimeError, match='failed to import module') as caught:
            creator.get_attr_from_module('broken_component_package', 'Component')
        assert isinstance(caught.value.__cause__, ImportError)
        assert 'missing optional dependency' in str(caught.value.__cause__)
    finally:
        sys.modules.pop('broken_component_package', None)


def test_create_dataloaders_allows_no_test_dataset():
    cfg = _c({
        "train": {"module": "torch.utils.data", "type": "DataLoader",
                  "config": {"batch_size": 2}},
    })
    train, test = creator.create_dataloaders(cfg, list(range(4)), None)
    assert len(train) == 2 and test is None


def test_null_net_weights_does_not_require_a_loader(tmp_path):
    from echelon3.cli.train import _train
    cfg = _c({
        "device": "cpu",
        "net": {"module": "torch.nn", "type": "Linear",
                "config": {"in_features": 4, "out_features": 4}, "weights": None},
        "data": {
            "train": {"module": "tests._fixtures", "type": "TinyPairs", "config": {"n": 2}},
            "test": {"module": "tests._fixtures", "type": "TinyPairs", "config": {"n": 2}},
        },
        "dataloaders": {
            "train": {"module": "torch.utils.data", "type": "DataLoader",
                      "config": {"batch_size": 2, "num_workers": 0}},
            "test": {"module": "torch.utils.data", "type": "DataLoader",
                     "config": {"batch_size": 2, "num_workers": 0}},
        },
        "loss": [{"l1": {"module": "torch.nn", "type": "L1Loss"}}],
        "optimizer": {"module": "torch.optim", "type": "SGD", "config": {"lr": 0.01}},
        "trainer": {"module": "echelon3.trainers.baseline", "type": "Trainer",
                    "config": {"epochs": 1, "precision": "fp32"}},
        "target": {"path": str(tmp_path)},
    })
    _train(cfg)
    assert (tmp_path / 'checkpoint-2.tar').is_file()


# ---- create_metrics: the section is omitted ----------------------------
def test_create_metrics_none_is_empty():
    assert creator.create_metrics(None) == {}


# ---- create_augments / create_preprocesses: the transform section is omitted ---
def test_create_augments_none_defaults():
    train_aug, test_aug = creator.create_augments(None)
    assert train_aug is not None and test_aug is not None


def test_create_preprocesses_none():
    train_pp, test_pp = creator.create_preprocesses(None)
    assert train_pp is None and test_pp is None


def test_create_preprocesses_purpose_without_preprocess_key():
    train_pp, test_pp = creator.create_preprocesses(_c({"train": {}, "test": {}}))
    assert train_pp is None and test_pp is None


# ---- create_loss: weight defaults to 1.0, config is optional -----------
def test_create_loss_defaults_weight_to_one():
    losses = creator.create_loss(_c([{"main": {"module": "torch.nn", "type": "L1Loss"}}]))
    loss_fn, weight = losses["main"]
    assert isinstance(loss_fn, torch.nn.L1Loss)
    assert weight == 1.0


# ---- Trainer: keep_best_on and scheduler are optional ------------------
def test_trainer_optional_keep_best_and_scheduler():
    net = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    trainer = Trainer(
        epochs=1,
        train_dataloader=tiny_loader(),
        test_dataloader=None,
        net=net,
        losses={},
        metrics={},
        optimizer=opt,
        scheduler=None,          # optional
        ckpt_manager=None,
        mlops_logger=None,
        device=torch.device("cpu"),
        # keep_best_on omitted -> None
    )
    assert trainer._scheduler is None
    assert trainer._keep_best_config is None
