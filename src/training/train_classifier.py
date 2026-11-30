import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.data.dataset import build_dataloaders, load_prepared_bundle
from src.models.cnn import FlowCNN1D
from src.models.mlp import TabularMLP
from src.models.transformer import FTTransformer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device_arg: str = "auto") -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_classifier(model_name: str, input_dim: int, num_classes: int, dropout: float = 0.25) -> nn.Module:
    name = model_name.lower()
    if name == "mlp":
        return TabularMLP(input_dim=input_dim, num_classes=num_classes, hidden_dims=(256, 128), dropout=dropout)
    if name == "cnn":
        return FlowCNN1D(input_dim=input_dim, num_classes=num_classes, channels=(64, 128), kernel_size=3, dropout=dropout)
    if name == "transformer":
        return FTTransformer(
            input_dim=input_dim,
            num_classes=num_classes,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported classifier model: {model_name}. Choose from mlp, cnn, transformer.")


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader,
    device: torch.device,
    criterion: nn.Module,
    num_classes: int,
) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_targets = []

    for x, y_cls, _ in loader:
        known_mask = y_cls < num_classes
        if not torch.any(known_mask):
            continue

        x_known = x[known_mask].to(device)
        y_known = y_cls[known_mask].to(device)

        logits = model(x_known)
        loss = criterion(logits, y_known)

        batch_n = y_known.size(0)
        total_loss += loss.item() * batch_n
        total_samples += batch_n

        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(y_known.cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1)
    y_pred = np.concatenate(all_preds, axis=0) if all_preds else np.array([], dtype=np.int64)
    y_true = np.concatenate(all_targets, axis=0) if all_targets else np.array([], dtype=np.int64)
    return avg_loss, y_true, y_pred


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a supervised intrusion classifier on UNSW-NB15.")
    parser.add_argument("--model", type=str, required=True, choices=["mlp", "cnn", "transformer"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--results-dir", type=Path, default=Path("experiments/results"))
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    print(f"Training {args.model} | seed={args.seed} | device={device}")

    bundle = load_prepared_bundle(args.processed_dir)
    input_dim = int(bundle.X_train.shape[1])
    num_classes = int(bundle.metadata.get("num_known_classes", int(bundle.y_train_cls.max()) + 1))

    pin_memory = device.type == "cuda"
    train_loader, val_loader, test_loader = build_dataloaders(
        bundle=bundle,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        normal_only_train=False,
    )

    model = build_classifier(args.model, input_dim=input_dim, num_classes=num_classes, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    run_tag = f"{args.model}_seed{args.seed}"
    best_ckpt_path = args.ckpt_dir / f"{run_tag}_best.pt"

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    epochs_no_improve = 0
    history = []

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for x, y_cls, _ in train_loader:
            x = x.to(device)
            y_cls = y_cls.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y_cls)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y_cls.size(0)
            seen += y_cls.size(0)

        train_loss = running_loss / max(seen, 1)
        # val_loss, y_val_true, y_val_pred = evaluate_loader(model, val_loader, device, criterion)
        val_loss, y_val_true, y_val_pred = evaluate_loader(model, val_loader, device, criterion, num_classes)
        val_metrics = compute_classification_metrics(y_val_true, y_val_pred)

        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_macro_f1": val_metrics["macro_f1"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | val_acc={val_metrics['accuracy']:.4f}"
        )

        improved = (val_metrics["macro_f1"] > best_val_f1 + 1e-5) or (
            abs(val_metrics["macro_f1"] - best_val_f1) <= 1e-5 and val_loss < best_val_loss
        )
        if improved:
            best_val_f1 = val_metrics["macro_f1"]
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(
                {
                    "model_name": args.model,
                    "seed": args.seed,
                    "input_dim": input_dim,
                    "num_classes": num_classes,
                    "model_state_dict": model.state_dict(),
                    "metadata": bundle.metadata,
                },
                best_ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping triggered at epoch {epoch} (patience={args.patience}).")
                break

    train_seconds = time.perf_counter() - t0

    # Reload best checkpoint and evaluate on test set
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    inf_start = time.perf_counter()
    # test_loss, y_test_true, y_test_pred = evaluate_loader(model, test_loader, device, criterion)
    test_loss, y_test_true, y_test_pred = evaluate_loader(model, test_loader, device, criterion, num_classes)
    inf_seconds = time.perf_counter() - inf_start
    test_metrics = compute_classification_metrics(y_test_true, y_test_pred)

    num_test = len(y_test_true)
    latency_ms_per_sample = (inf_seconds / max(num_test, 1)) * 1000.0
    param_count = sum(p.numel() for p in model.parameters())

    summary = {
        "model": args.model,
        "seed": args.seed,
        "device": str(device),
        "parameters": int(param_count),
        "train_seconds": float(train_seconds),
        "best_val_macro_f1": float(best_val_f1),
        "best_val_loss": float(best_val_loss),
        "test_loss": float(test_loss),
        "test_metrics": test_metrics,
        "test_latency_ms_per_sample": float(latency_ms_per_sample),
        "checkpoint": str(best_ckpt_path),
        "history": history,
    }

    out_json = args.results_dir / f"{run_tag}_classifier_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved checkpoint: {best_ckpt_path}")
    print(f"Saved results:    {out_json}")
    print(f"Test macro F1: {test_metrics['macro_f1']:.4f} | Test acc: {test_metrics['accuracy']:.4f} | Latency: {latency_ms_per_sample:.4f} ms/sample")


if __name__ == "__main__":
    main()