from dataclasses import dataclass
from typing import Dict, List
import numpy as np


@dataclass
class HybridDecisionOutput:
    decisions: List[str]
    predicted_class_names: List[str]
    reconstruction_errors: np.ndarray
    is_anomalous: np.ndarray
    threshold_tau: float


def apply_chuad_hybrid_rule(
    classifier_pred_indices: np.ndarray,
    idx_to_class: Dict[int, str],
    reconstruction_errors: np.ndarray,
    threshold_tau: float,
    normal_label: str = "Normal",
) -> HybridDecisionOutput:
    cls_preds = np.asarray(classifier_pred_indices, dtype=np.int64)
    recon_errs = np.asarray(reconstruction_errors, dtype=np.float64)

    if cls_preds.shape[0] != recon_errs.shape[0]:
        raise ValueError(
            f"Mismatched sample counts: classifier_pred_indices={cls_preds.shape[0]} vs "
            f"reconstruction_errors={recon_errs.shape[0]}"
        )

    pred_names = [idx_to_class.get(int(idx), "Unknown") for idx in cls_preds]
    is_anomalous = recon_errs > float(threshold_tau)

    decisions: List[str] = []
    for cls_name, anom_flag in zip(pred_names, is_anomalous):
        if cls_name != normal_label:
            decisions.append("Known attack")
        elif bool(anom_flag):
            decisions.append("Suspicious")
        else:
            decisions.append("Normal")

    return HybridDecisionOutput(
        decisions=decisions,
        predicted_class_names=pred_names,
        reconstruction_errors=recon_errs,
        is_anomalous=is_anomalous,
        threshold_tau=float(threshold_tau),
    )