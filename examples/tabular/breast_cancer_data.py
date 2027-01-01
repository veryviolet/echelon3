"""Breast Cancer Wisconsin Diagnostic dataset bundled with scikit-learn."""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from echelon3.data.tabular import TabularDataset


class BreastCancerDataset(TabularDataset):
    def __init__(self, split="train"):
        frame = load_breast_cancer(as_frame=True)
        features = frame.data.copy()
        features["target"] = frame.target
        train, test = train_test_split(
            features, test_size=0.25, random_state=42,
            stratify=features["target"],
        )
        super().__init__(target="target", frame=train if split == "train" else test)
