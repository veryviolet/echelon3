"""Runner device selection and optional export pipeline regressions."""
import pytest
import torch
from omegaconf import OmegaConf

from echelon3.checkpoint.manager import CheckpointManager
from echelon3.cli.run import runner_app


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, x):
        return x * self.weight


class RecordingRunner:
    calls = []

    def process(self, model, preprocess, postprocess):
        type(self).calls.append((model, preprocess, postprocess))


def _config(tmp_path):
    CheckpointManager(path=str(tmp_path)).save_checkpoint({
        'model_state_dict': TinyNet().state_dict(),
    })
    return OmegaConf.create({
        'device': 'cpu',
        'net': {'module': __name__, 'type': 'TinyNet'},
        'runner': {'module': __name__, 'type': 'RecordingRunner'},
        'target': {'path': str(tmp_path)},
        # No export section: preprocess/postprocess/wrapper must default to identity.
    })


def _forbidden(*args, **kwargs):
    pytest.fail('CPU runner touched CUDA/autocast')


def test_cpu_run_without_export_never_touches_cuda(tmp_path, monkeypatch):
    RecordingRunner.calls = []
    for attr in ('is_available', 'set_device', '_lazy_init', 'is_bf16_supported'):
        monkeypatch.setattr(torch.cuda, attr, _forbidden)
    monkeypatch.setattr(torch, 'autocast', _forbidden)

    runner_app(_config(tmp_path))

    assert len(RecordingRunner.calls) == 1
    model, preprocess, postprocess = RecordingRunner.calls[0]
    assert isinstance(model, TinyNet)
    assert isinstance(preprocess, torch.nn.Identity)
    assert isinstance(postprocess, torch.nn.Identity)


def test_run_binds_selected_gpu_before_construction(tmp_path, monkeypatch):
    import echelon3.cli.run as cli

    cfg = _config(tmp_path)
    cfg.device = 'cuda'
    cfg.gpus = [6]
    events = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda dev: events.append(('bind', str(dev))))
    monkeypatch.setattr(cli.runtime, 'setup_fast_matmul', lambda **kwargs: None)
    monkeypatch.setattr(cli.runtime, 'resolve_amp_dtype', lambda *args, **kwargs: None)
    original_create = cli.create_net

    def create_net(spec):
        assert events == [('bind', 'cuda:6')]
        net = original_create(spec)
        net.to = lambda dev: events.append(('net', str(dev))) or net
        return net

    monkeypatch.setattr(cli, 'create_net', create_net)
    original_load = torch.load

    def load(*args, **kwargs):
        assert str(kwargs['map_location']) == 'cpu'
        events.append(('checkpoint', 'cpu'))
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, 'load', load)
    runner_app(cfg)
    assert ('checkpoint', 'cpu') in events
    assert events[0] == ('bind', 'cuda:6')
