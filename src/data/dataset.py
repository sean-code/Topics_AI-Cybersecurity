import numpy as np
import torch
from torch.utils.data import Dataset


class TabularFlowDataset(Dataset):
    def __init__(self, X: np.ndarray, y_cls: np.ndarray, y_bin: np.ndarray) -> None:
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.y_cls = torch.from_numpy(np.asarray(y_cls, dtype=np.int64))
        self.y_bin = torch.from_numpy(np.asarray(y_bin, dtype=np.int64))

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.y_cls[idx], self.y_bin[idx]
