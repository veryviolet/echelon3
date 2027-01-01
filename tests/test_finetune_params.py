"""Fine-tuning parameter selection and trainable_only optimizer filtering."""
import torch
from omegaconf import OmegaConf

from echelon3.creator import create_optimizer
from echelon3.utils.param_groups import head_only_params


def test_head_only_excludes_frozen_parameters():
    class HeadNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(4, 4)
            self.backbone = torch.nn.Linear(4, 4)

    net = HeadNet()
    for parameter in net.head.parameters():
        parameter.requires_grad_(False)
    assert head_only_params(net) == []


def test_trainable_only_filters_parameter_group_dicts():
    net = torch.nn.Linear(4, 4)
    net.weight.requires_grad_(False)
    groups = [
        {'params': [net.weight], 'lr': 0.1},
        {'params': [net.bias], 'lr': 0.01},
    ]
    cfg = OmegaConf.create({
        'module': 'torch.optim', 'type': 'SGD',
        'config': {'lr': 0.01, 'trainable_only': True},
    })
    optimizer = create_optimizer(cfg, groups)
    assert len(optimizer.param_groups) == 1
    assert optimizer.param_groups[0]['params'] == [net.bias]
    assert optimizer.param_groups[0]['lr'] == 0.01
