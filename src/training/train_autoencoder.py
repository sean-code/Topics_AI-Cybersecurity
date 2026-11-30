import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.data.dataset import build_dataloaders, load_prepared_bundle
from src.models.autoencoder import TrafficAutoencoder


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


@torch.no_grad()
def compute_reconstruction_errors(model: TrafficAutoencoder, X: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    errors = []
    for start in range(0, len(X), batch_size):
        batch = torch.from_numpy(np.asarray(X[start : start + batch_size], dtype=np.float32)).to(device)
        errs = model.reconstruction_error(batch).cpu().numpy()
        errors.append(errs)
    return np.concatenate(errors, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train normal-traffic Autoencoder and calibrate anomaly threshold.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--results-dir", type=Path, default=Path("experiments/results"))
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    print(f"Training Autoencoder (normal-only) | seed={args.seed} | device={device}")

    bundle = load_prepared_bundle(args.processed_dir)
    input_dim = int(bundle.X_train.shape[1])

    pin_memory = device.type == "cuda"
    train_loader, _, _ = build_dataloaders(
        bundle=bundle,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        normal_only_train=True,
    )

    model = TrafficAutoencoder(
        input_dim=input_dim,
        hidden_dims=(128, 64),
        latent_dim=args.latent_dim,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    run_tag = f"autoencoder_seed{args.seed}"
    best_ckpt_path = args.ckpt_dir / f"{run_tag}_best.pt"

    best_val_norm_mse = float("inf")
    epochs_no_improve = 0
    history = []

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for x, _, _ in train_loader:
            x = x.to(device)
            optimizer.zero_grad()
            recon = model(x)
            loss = criterion(recon, x)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            seen += x.size(0)

        train_mse = running_loss / max(seen, 1)
        val_norm_errs = compute_reconstruction_errors(model, bundle.X_val_normal, device)
        val_norm_mse = float(np.mean(val_norm_errs))

        history.append({"epoch": epoch, "train_mse": float(train_mse), "val_normal_mse": val_norm_mse})
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | train_mse={train_mse:.5f} | val_normal_mse={val_norm_mse:.5f}")

        if val_norm_mse < best_val_norm_mse - 1e-6:
            best_val_norm_mse = val_norm_mse
            epochs_no_improve = 0
            tau = float(np.percentile(val_norm_errs, args.percentile))
            torch.save(
                {
                    "model_name": "autoencoder",
                    "seed": args.seed,
                    "input_dim": input_dim,
                    "latent_dim": args.latent_dim,
                    "threshold_tau": tau,
                    "percentile": args.percentile,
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

    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    tau = float(ckpt["threshold_tau"])

    val_norm_errs = compute_reconstruction_errors(model, bundle.X_val_normal, device)
    test_errs = compute_reconstruction_errors(model, bundle.X_test, device)

    test_normal_mask = bundle.attack_test == "Normal"
    test_withheld_mask = np.isin(bundle.attack_test, bundle.metadata.get("withheld_categories", ["Analysis", "Backdoor"]))
    test_known_attack_mask = (bundle.y_test_bin == 1) & (~test_withheld_mask)

    test_fpr = float(np.mean(test_errs[test_normal_mask] > tau)) if np.any(test_normal_mask) else 0.0
    test_withheld_recall = float(np.mean(test_errs[test_withheld_mask] > tau)) if np.any(test_withheld_mask) else 0.0
    test_known_attack_flag_rate = float(np.mean(test_errs[test_known_attack_mask] > tau)) if np.any(test_known_attack_mask) else 0.0

    summary = {
        "model": "autoencoder",
        "seed": args.seed,
        "device": str(device),
        "threshold_tau": tau,
        "percentile": args.percentile,
        "train_seconds": float(train_seconds),
        "val_normal_mean_mse": float(np.mean(val_norm_errs)),
        "test_normal_fpr_at_tau": test_fpr,
        "test_withheld_recall_at_tau": test_withheld_recall,
        "test_known_attack_flag_rate_at_tau": test_known_attack_flag_rate,
        "checkpoint": str(best_ckpt_path),
        "history": history,
    }

    out_json = args.results_dir / f"{run_tag}_autoencoder_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Calibrated tau (Q{args.percentile}): {tau:.5f}")
    print(f"Test Normal FPR@tau: {test_fpr:.4f} | Test Withheld Recall@tau: {test_withheld_recall:.4f}")
    print(f"Saved results: {out_json}")


if __name__ == "__main__":
    main()