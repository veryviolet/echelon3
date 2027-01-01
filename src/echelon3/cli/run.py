import torch
from contextlib import nullcontext
from omegaconf import DictConfig
from colorama import Fore, Style

from echelon3.checkpoint.manager import CHECKPOINT_MODEL_KEYWORD
from echelon3 import __title__, __version__
from echelon3 import ddp
from echelon3 import runtime
from echelon3.cli import add_cwd_to_sys_path, build_cli, resolve_single_device

from echelon3.creator import create_net, create_checkpoint_manager
from echelon3.creator import create_single_preprocess, create_universal, create_wrapper


def runner_app(cfg: DictConfig):

    # Match evaluate: explicit CPU avoids CUDA probing; gpus[0] selects the device
    # before network construction, checkpoint loading, and AMP capability checks.
    cpu_requested = str(cfg.get('device', '')).startswith('cpu')
    device = resolve_single_device(cfg, False if cpu_requested else torch.cuda.is_available())
    if device.type == 'cuda' and device.index is not None:
        torch.cuda.set_device(device)

    print(Fore.CYAN)

    print(f'\n\n{__title__} {__version__}: runner.\n\n')

    print(f'--> Initializing network... ')
    net = create_net(cfg.net)
    net.to(device)
    print(Fore.LIGHTGREEN_EX, end='')
    print('        {}({})'.format(type(net).__name__, cfg.net.get('config', {})))
    print(Fore.CYAN, end='')

    if 'target' in cfg.keys():
        print(f'--> Initializing checkpoint manager... ')
        ckpt_manager = create_checkpoint_manager(cfg.target)
        print(Fore.LIGHTGREEN_EX, end='')
        print(f'        {type(ckpt_manager).__name__}({cfg.target})')
        print(Fore.CYAN, end='')

        print(f'--> Loading latest checkpoint... ')
        print(Fore.LIGHTGREEN_EX, end='')
        ckpt, num = ckpt_manager.load_latest_checkpoint(cpu_only=True)
        # Strips the stale 'module.' prefix of old DataParallel/DDP checkpoints.
        ddp.load_state_dict_flexible(net, ckpt[CHECKPOINT_MODEL_KEYWORD])

        net.to(device)
        net.eval()
        print(f'--> Loaded {num} checkpoint. ')
        print(Fore.CYAN, end='')
    else:
        print(f'--> No target specified. Omitting checkpoint loading. ')

    print(f'--> Creating preprocess... ')
    export_cfg = cfg.get('export')
    preprocess = create_single_preprocess(export_cfg.preprocess) \
        if export_cfg is not None and 'preprocess' in export_cfg else torch.nn.Identity()
    preprocess = preprocess.to(device)
    print(f'--> Creating postprocess... ')
    postprocess = create_single_preprocess(export_cfg.postprocess) \
        if export_cfg is not None and 'postprocess' in export_cfg else torch.nn.Identity()
    postprocess = postprocess.to(device)

    print(f'--> Creating wrapper... ')
    net = create_wrapper(export_cfg.wrapper, net) \
        if export_cfg is not None and 'wrapper' in export_cfg else net

    print(f'--> Creating runner... ')
    runner = create_universal(cfg.runner)

    print(f'--> Processing ... ')
    # TF32 + AMP inference (bf16 by default; precision: fp32 to disable).
    if device.type == 'cuda':
        runtime.setup_fast_matmul(
            tf32=cfg.get('tf32', True), cudnn_benchmark=cfg.get('cudnn_benchmark', True)
        )
    _dtype = runtime.resolve_amp_dtype(cfg.get('precision', 'auto'), device=device)
    print(f'--> Precision: {runtime.precision_label(_dtype)}')
    with (torch.autocast(device.type, dtype=_dtype) if _dtype is not None else nullcontext()):
        runner.process(model=net, preprocess=preprocess, postprocess=postprocess)

    print(Style.RESET_ALL)


main = build_cli(runner_app)  # click CLI + OmegaConf overrides (in place of @hydra.main)


if __name__ == "__main__":
    main()
