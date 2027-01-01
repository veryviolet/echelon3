"""Real handwritten-digit images bundled with scikit-learn (8x8 grayscale)."""
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


class DigitsDataset(Dataset):
    def __init__(self, split="train", limit=None, augment=None, preprocess=None):
        digits = load_digits()
        train_x, test_x, train_y, test_y = train_test_split(
            digits.images, digits.target, test_size=0.25, random_state=42,
            stratify=digits.target,
        )
        images, labels = (train_x, train_y) if split == "train" else (test_x, test_y)
        self.images = np.asarray(images, dtype=np.float32) / 16.0
        self.labels = np.asarray(labels, dtype=np.int64)
        self.limit = len(self.labels) if limit is None else min(int(limit), len(self.labels))

    def __len__(self):
        return self.limit

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index]).unsqueeze(0)
        return image, int(self.labels[index])
