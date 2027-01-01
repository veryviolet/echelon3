"""Regression: times_to_validate_per_epoch greater than the number of batches in an epoch caused
a ZeroDivisionError (total_batches // ttv == 0 -> ... % 0) on small datasets.
Fix: max(1, total_batches // ttv)."""
import torch
import pytest
from torch.utils.data import DataLoader, TensorDataset

from echelon3.trainers.baseline import Trainer
from echelon3.checkpoint.manager import CheckpointManager


def test_train_survives_more_validations_than_batches(tmp_path):
    # 2 batches per epoch, asked to validate 5 times — this used to crash on batch 0.
    x = torch.zeros(128, 4)
    y = torch.zeros(128, 4)
    loader = DataLoader(TensorDataset(x, y), batch_size=64, drop_last=True)  # 2 batches
    net = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(net.parameters(), lr=0.01)
    trainer = Trainer(
        epochs=1,
        train_dataloader=loader,
        test_dataloader=None,
        net=net,
        losses={"l1": (torch.nn.L1Loss(), 1.0)},
        metrics={},
        optimizer=opt,
        scheduler=None,
        ckpt_manager=CheckpointManager(path=str(tmp_path), checkpoints_to_keep=1),
        mlops_logger=None,
        device=torch.device("cpu"),
        times_to_validate_per_epoch=5,
    )
    trainer.train()  # must validate the epoch end, not only an intermediate batch
    assert trainer._completed_epochs == 1


@pytest.mark.parametrize('times', [0, -1])
def test_validation_frequency_must_be_positive(tmp_path, times):
    loader = DataLoader(TensorDataset(torch.zeros(2, 4), torch.zeros(2, 4)), batch_size=1)
    net = torch.nn.Linear(4, 4)
    with pytest.raises(ValueError, match='times_to_validate_per_epoch'):
        Trainer(
            epochs=1, train_dataloader=loader, test_dataloader=None, net=net,
            losses={'l1': (torch.nn.L1Loss(), 1.0)}, metrics={},
            optimizer=torch.optim.SGD(net.parameters(), lr=0.01), scheduler=None,
            ckpt_manager=CheckpointManager(path=str(tmp_path)), mlops_logger=None,
            device=torch.device('cpu'), times_to_validate_per_epoch=times,
        )


def test_validation_keeps_batch_dimension_for_single_classification_sample(tmp_path):
    from torchmetrics.classification import MulticlassAccuracy

    net = torch.nn.Linear(4, 3)
    loader = DataLoader(TensorDataset(torch.randn(1, 4), torch.tensor([1])), batch_size=1)
    trainer = Trainer(
        epochs=1, train_dataloader=loader, test_dataloader=loader, net=net,
        losses={"ce": (torch.nn.CrossEntropyLoss(), 1.0)},
        metrics={"accuracy": MulticlassAccuracy(num_classes=3)},
        optimizer=torch.optim.SGD(net.parameters(), lr=0.01), scheduler=None,
        ckpt_manager=CheckpointManager(path=str(tmp_path), checkpoints_to_keep=1),
        mlops_logger=None, device=torch.device("cpu"),
    )
    trainer.validate()  # must not turn [1, 3] predictions into an unbatched [3] tensor
