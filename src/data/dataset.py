from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class FlowDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y_cls: np.ndarray,
        y_bin: np.ndarray,
        attacks: Optional[np.ndarray] = None,
    ) -> None:
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.y_cls = torch.from_numpy(np.asarray(y_cls, dtype=np.int64))
        self.y_bin = torch.from_numpy(np.asarray(y_bin, dtype=np.int64))
        self.attacks = np.asarray(attacks) if attacks is not None else None

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y_cls[idx], self.y_bin[idx]


@dataclass
class LoadedDataBundle:
    X_train: np.ndarray
    y_train_cls: np.ndarray
    y_train_bin: np.ndarray
    attack_train: np.ndarray

    X_val: np.ndarray
    y_val_cls: np.ndarray
    y_val_bin: np.ndarray
    attack_val: np.ndarray

    X_val_normal: np.ndarray

    X_test: np.ndarray
    y_test_cls: np.ndarray
    y_test_bin: np.ndarray
    attack_test: np.ndarray

    metadata: Dict


def load_prepared_bundle(processed_dir: Path = Path("data/processed")) -> LoadedDataBundle:
    npz_path = processed_dir / "unsw_prepared.npz"
    meta_path = processed_dir / "metadata.json"

    if not npz_path.exists():
        raise FileNotFoundError(f"Missing prepared dataset at {npz_path}. Run src/data/preprocessing.py first.")

    data = np.load(npz_path, allow_pickle=True)
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    return LoadedDataBundle(
        X_train=data["X_train"],
        y_train_cls=data["y_train_cls"],
        y_train_bin=data["y_train_bin"],
        attack_train=data["attack_train"],
        X_val=data["X_val"],
        y_val_cls=data["y_val_cls"],
        y_val_bin=data["y_val_bin"],
        attack_val=data["attack_val"],
        X_val_normal=data["X_val_normal"],
        X_test=data["X_test"],
        y_test_cls=data["y_test_cls"],
        y_test_bin=data["y_test_bin"],
        attack_test=data["attack_test"],
        metadata=metadata,
    )


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)


def build_dataloaders(
    bundle: LoadedDataBundle,
    batch_size: int = 256,
    seed: int = 42,
    num_workers: int = 2,
    pin_memory: bool = False,
    normal_only_train: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    if normal_only_train:
        normal_mask = bundle.attack_train == "Normal"
        X_tr = bundle.X_train[normal_mask]
        y_tr_cls = bundle.y_train_cls[normal_mask]
        y_tr_bin = bundle.y_train_bin[normal_mask]
        att_tr = bundle.attack_train[normal_mask]
    else:
        X_tr = bundle.X_train
        y_tr_cls = bundle.y_train_cls
        y_tr_bin = bundle.y_train_bin
        att_tr = bundle.attack_train

    train_ds = FlowDataset(X_tr, y_tr_cls, y_tr_bin, att_tr)
    val_ds = FlowDataset(bundle.X_val, bundle.y_val_cls, bundle.y_val_bin, bundle.attack_val)
    test_ds = FlowDataset(bundle.X_test, bundle.y_test_cls, bundle.y_test_bin, bundle.attack_test)

    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=gen,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader