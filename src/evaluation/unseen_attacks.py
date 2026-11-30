from typing import Dict, List
import numpy as np

from src.evaluation.metrics import compute_hybrid_detection_metrics
from src.hybrid.detector import apply_chuad_hybrid_rule


def evaluate_unseen_protocol(
    classifier_pred_indices: np.ndarray,
    idx_to_class: Dict[int, str],
    reconstruction_errors: np.ndarray,
    threshold_tau: float,
    attack_labels: np.ndarray,
    withheld_categories: List[str],
    normal_class_name: str = "Normal",
) -> Dict:
    cls_preds = np.asarray(classifier_pred_indices, dtype=np.int64)
    att_arr = np.asarray(attack_labels)

    # Standalone supervised baseline: predicts "Normal" vs non-Normal
    standalone_pred_names = np.array([idx_to_class.get(int(i), "Unknown") for i in cls_preds])
    standalone_flagged = standalone_pred_names != normal_class_name

    # CHUAD hybrid decision
    hybrid_out = apply_chuad_hybrid_rule(
        classifier_pred_indices=cls_preds,
        idx_to_class=idx_to_class,
        reconstruction_errors=reconstruction_errors,
        threshold_tau=threshold_tau,
        normal_label=normal_class_name,
    )
    hybrid_metrics = compute_hybrid_detection_metrics(
        decisions=hybrid_out.decisions,
        attack_labels=att_arr,
        withheld_categories=withheld_categories,
        normal_label=normal_class_name,
    )

    normal_mask = att_arr == normal_class_name
    standalone_normal_fpr = float(np.mean(standalone_flagged[normal_mask])) if np.any(normal_mask) else 0.0

    per_category_breakdown: Dict[str, Dict[str, float]] = {}
    for cat in sorted(set(att_arr.tolist())):
        mask = att_arr == cat
        if not np.any(mask):
            continue
        dec_sub = np.asarray(hybrid_out.decisions)[mask]
        per_category_breakdown[cat] = {
            "count": int(np.sum(mask)),
            "standalone_flagged_rate": float(np.mean(standalone_flagged[mask])),
            "hybrid_flagged_rate": float(np.mean(dec_sub != "Normal")),
            "hybrid_known_attack_rate": float(np.mean(dec_sub == "Known attack")),
            "hybrid_suspicious_rate": float(np.mean(dec_sub == "Suspicious")),
            "hybrid_normal_rate": float(np.mean(dec_sub == "Normal")),
            "mean_recon_error": float(np.mean(reconstruction_errors[mask])),
        }

    withheld_summary: Dict[str, Dict[str, float]] = {}
    for w_cat in withheld_categories:
        if w_cat in per_category_breakdown:
            withheld_summary[w_cat] = per_category_breakdown[w_cat]

    return {
        "threshold_tau": float(threshold_tau),
        "standalone_normal_fpr": standalone_normal_fpr,
        "hybrid_metrics": hybrid_metrics,
        "withheld_categories_detail": withheld_summary,
        "per_category_breakdown": per_category_breakdown,
    }