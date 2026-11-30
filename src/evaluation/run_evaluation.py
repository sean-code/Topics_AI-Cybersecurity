import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from src.data.dataset import load_prepared_bundle
from src.evaluation.metrics import compute_multiclass_summary, compute_per_class_report
from src.evaluation.robustness import evaluate_distribution_shifts
from src.evaluation.unseen_attacks import evaluate_unseen_protocol
from src.models.autoencoder import TrafficAutoencoder
from src.training.train_classifier import build_classifier, get_device


def load_trained_classifier(ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, Dict]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Classifier checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    model_name = ckpt["model_name"]
    input_dim = int(ckpt["input_dim"])
    num_classes = int(ckpt["num_classes"])

    model = build_classifier(model_name=model_name, input_dim=input_dim, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def load_trained_autoencoder(ckpt_path: Path, device: torch.device) -> Tuple[TrafficAutoencoder, float]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Autoencoder checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    input_dim = int(ckpt["input_dim"])
    latent_dim = int(ckpt.get("latent_dim", 32))
    tau = float(ckpt["threshold_tau"])

    model = TrafficAutoencoder(input_dim=input_dim, hidden_dims=(128, 64), latent_dim=latent_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, tau


def make_classifier_predictor(model: torch.nn.Module, device: torch.device, batch_size: int = 1024):
    @torch.no_grad()
    def predict_fn(X: np.ndarray) -> np.ndarray:
        preds = []
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(np.asarray(X[start : start + batch_size], dtype=np.float32)).to(device)
            logits = model(batch)
            preds.append(torch.argmax(logits, dim=1).cpu().numpy())
        return np.concatenate(preds, axis=0)

    return predict_fn


def make_ae_error_fn(model: TrafficAutoencoder, device: torch.device, batch_size: int = 1024):
    @torch.no_grad()
    def error_fn(X: np.ndarray) -> np.ndarray:
        errs = []
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(np.asarray(X[start : start + batch_size], dtype=np.float32)).to(device)
            errs.append(model.reconstruction_error(batch).cpu().numpy())
        return np.concatenate(errs, axis=0)

    return error_fn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full CHUAD evaluation for a classifier + autoencoder pair.")
    parser.add_argument("--classifier-ckpt", type=Path, required=True)
    parser.add_argument("--ae-ckpt", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("experiments/results"))
    args = parser.parse_args()

    device = get_device(args.device)
    bundle = load_prepared_bundle(args.processed_dir)

    clf_model, clf_ckpt = load_trained_classifier(args.classifier_ckpt, device)
    ae_model, tau = load_trained_autoencoder(args.ae_ckpt, device)

    raw_idx_to_class = bundle.metadata.get("idx_to_class", {})
    idx_to_class = {int(k): v for k, v in raw_idx_to_class.items()}
    if not idx_to_class:
        idx_to_class = {i: str(i) for i in range(int(clf_ckpt["num_classes"]))}

    withheld = bundle.metadata.get("withheld_categories", ["Analysis", "Backdoor"])

    predict_fn = make_classifier_predictor(clf_model, device)
    error_fn = make_ae_error_fn(ae_model, device)

    t0 = time.perf_counter()
    test_cls_preds = predict_fn(bundle.X_test)
    clf_inf_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    test_recon_errs = error_fn(bundle.X_test)
    ae_inf_sec = time.perf_counter() - t1

    num_known = int(clf_ckpt["num_classes"])
    all_label_indices = sorted(
        set(np.unique(bundle.y_test_cls).tolist())
        | set(np.unique(test_cls_preds).tolist())
        | set(range(num_known))
    )
    label_names = [
        idx_to_class.get(i, "Withheld_Unseen" if i >= num_known else f"cls_{i}")
        for i in all_label_indices
    ]

    cls_summary = compute_multiclass_summary(bundle.y_test_cls, test_cls_preds)
    per_class = compute_per_class_report(
        bundle.y_test_cls,
        test_cls_preds,
        label_names=label_names,
        labels=all_label_indices,
    )



    unseen_report = evaluate_unseen_protocol(
        classifier_pred_indices=test_cls_preds,
        idx_to_class=idx_to_class,
        reconstruction_errors=test_recon_errs,
        threshold_tau=tau,
        attack_labels=bundle.attack_test,
        withheld_categories=withheld,
        normal_class_name="Normal",
    )

    robustness_report = evaluate_distribution_shifts(
        X_test=bundle.X_test,
        y_test_cls=bundle.y_test_cls,
        attack_test=bundle.attack_test,
        idx_to_class=idx_to_class,
        withheld_categories=withheld,
        threshold_tau=tau,
        predict_cls_fn=predict_fn,
        recon_err_fn=error_fn,
        seed=args.seed,
    )

    n_test = max(len(bundle.X_test), 1)
    model_name = clf_ckpt.get("model_name", "classifier")

    full_report = {
        "model": model_name,
        "seed": args.seed,
        "device": str(device),
        "classifier_checkpoint": str(args.classifier_ckpt),
        "autoencoder_checkpoint": str(args.ae_ckpt),
        "efficiency": {
            "classifier_params": int(sum(p.numel() for p in clf_model.parameters())),
            "autoencoder_params": int(sum(p.numel() for p in ae_model.parameters())),
            "classifier_latency_ms_per_sample": float((clf_inf_sec / n_test) * 1000.0),
            "autoencoder_latency_ms_per_sample": float((ae_inf_sec / n_test) * 1000.0),
        },
        "classification_summary": cls_summary,
        "per_class_classification": per_class,
        "unseen_and_hybrid_evaluation": unseen_report,
        "distribution_shift_robustness": robustness_report,
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.results_dir / f"{model_name}_chuad_eval_seed{args.seed}.json"
    out_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    hm = unseen_report["hybrid_metrics"]
    print(f"Saved evaluation report: {out_path}")
    print(f"[{model_name} | seed={args.seed}] Test Acc={cls_summary['accuracy']:.4f} | Macro F1={cls_summary['macro_f1']:.4f}")
    print(
        f"  Hybrid Withheld Recall={hm['withheld_attack_detection_rate']:.4f} "
        f"(Suspicious escalations={hm['withheld_suspicious_escalation_rate']:.4f}) | "
        f"Normal FPR={hm['normal_false_positive_rate']:.4f}"
    )


if __name__ == "__main__":
    main()