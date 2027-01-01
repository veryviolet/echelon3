"""Fast contracts for the public real-dataset examples (no long training run)."""
from pathlib import Path

import torch
from omegaconf import OmegaConf

from echelon3.creator import create_single_preprocess, create_universal


ROOT = Path(__file__).resolve().parents[1]


def test_digits_dataset_and_export_scaling():
    import sys
    sys.path.insert(0, str(ROOT / 'examples' / 'digits'))
    from digits_data import DigitsDataset

    train, test = DigitsDataset(split='train'), DigitsDataset(split='test')
    assert len(train) == 1347 and len(test) == 450
    image, label = train[0]
    assert image.shape == (1, 8, 8) and image.dtype == torch.float32
    assert 0 <= label < 10 and float(image.max()) <= 1.0

    cfg = OmegaConf.load(ROOT / 'examples' / 'digits' / 'digits.yaml')
    preprocess = create_single_preprocess(cfg.export.preprocess)
    scaled = preprocess(torch.tensor([0, 8, 16], dtype=torch.uint8))
    torch.testing.assert_close(scaled, torch.tensor([0.0, 0.5, 1.0]))


def test_breast_cancer_dataset_split():
    import sys
    sys.path.insert(0, str(ROOT / 'examples' / 'tabular'))
    cfg = OmegaConf.load(ROOT / 'examples' / 'tabular' / 'breast_cancer.yaml')
    for split, expected in [('train', 426), ('test', 143)]:
        cfg.data.test.config.split = split
        dataset = create_universal(cfg.data.test)
        assert len(dataset) == expected
        assert len(dataset.feature_names) == 30
        X, y = dataset.Xy()
        assert X.shape == (expected, 30) and y.shape == (expected,)
