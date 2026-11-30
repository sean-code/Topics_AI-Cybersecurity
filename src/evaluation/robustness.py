from typing import Callable, Dict, List
import numpy as np

from src.evaluation.metrics import compute_hybrid_detection_metrics, compute_multiclass_summary
from src.hybrid.detector import apply_chuad_hybrid_rule


def apply_gaussian_noise(X: np.ndarray, sigma: float = 0.25, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=sigma, size=X.shape).astype(np.float32)
    return X + noise


def apply_feature_masking(X: np.ndarray, mask_prob: float = 0.15, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    keep_mask = (rng.random(size=X.shape) >= mask_prob).astype(np.float32)
    return X * keep_mask


def apply_feature_scale_shift(X: np.ndarray, scale: float = 1.15, shift: float = 0.2) -> np.ndarray:
    return (X * np.float32(scale) + np.float32(shift)).astype(np.float32)


def evaluate_distribution_shifts(
    X_test: np.ndarray,
    y_test_cls: np.ndarray,
    attack_test: np.ndarray,
    idx_to_class: Dict[int, str],
    withheld_categories: List[str],
    threshold_tau: float,
    predict_cls_fn: Callable[[np.ndarray], np.ndarray],
    recon_err_fn: Callable[[np.ndarray], np.ndarray],
    seed: int = 42,
) -> Dict[str, Dict]:
    conditions: Dict[str, np.ndarray] = {
        "clean": X_test,
        "gaussian_noise_sigma_0.25": apply_gaussian_noise(X_test, sigma=0.25, seed=seed),
        "gaussian_noise_sigma_0.50": apply_gaussian_noise(X_test, sigma=0.50, seed=seed + 1),
        "feature_masking_p_0.15": apply_feature_masking(X_test, mask_prob=0.15, seed=seed + 2),
        "feature_scale_shift_1.15_0.2": apply_feature_scale_shift(X_test, scale=1.15, shift=0.2),
    }

    report: Dict[str, Dict] = {}
    for cond_name, X_perturbed in conditions.items():
        cls_preds = predict_cls_fn(X_perturbed)
        recon_errs = recon_err_fn(X_perturbed)

        cls_summary = compute_multiclass_summary(y_test_cls, cls_preds)
        hybrid_out = apply_chuad_hybrid_rule(
            classifier_pred_indices=cls_preds,
            idx_to_class=idx_to_class,
            reconstruction_errors=recon_errs,
            threshold_tau=threshold_tau,
            normal_label="Normal",
        )
        hybrid_summary = compute_hybrid_detection_metrics(
            decisions=hybrid_out.decisions,
            attack_labels=attack_test,
            withheld_categories=withheld_categories,
            normal_label="Normal",
        )

        report[cond_name] = {
            "classification": cls_summary,
            "hybrid": hybrid_summary,
            "mean_reconstruction_error": float(np.mean(recon_errs)),
        }

    return report