from typing import Dict, List, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


def compute_multiclass_summary(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


# def compute_per_class_report(
#     y_true: np.ndarray,
#     y_pred: np.ndarray,
#     label_names: Optional[List[str]] = None,
# ) -> Dict:
#     return classification_report(
#         y_true,
#         y_pred,
#         target_names=label_names,
#         output_dict=True,
#         zero_division=0,
#     )



def compute_per_class_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: Optional[List[str]] = None,
    labels: Optional[List[int]] = None,
) -> Dict:
    return classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )


def compute_hybrid_detection_metrics(
    decisions: List[str],
    attack_labels: np.ndarray,
    withheld_categories: List[str],
    normal_label: str = "Normal",
) -> Dict[str, float]:
    dec_arr = np.asarray(decisions)
    att_arr = np.asarray(attack_labels)

    normal_mask = att_arr == normal_label
    withheld_mask = np.isin(att_arr, withheld_categories)
    known_attack_mask = (~normal_mask) & (~withheld_mask)
    any_attack_mask = ~normal_mask

    flagged_as_threat = dec_arr != "Normal"
    escalated_suspicious = dec_arr == "Suspicious"

    normal_fpr = float(np.mean(flagged_as_threat[normal_mask])) if np.any(normal_mask) else 0.0
    normal_suspicious_rate = float(np.mean(escalated_suspicious[normal_mask])) if np.any(normal_mask) else 0.0

    withheld_detected_rate = float(np.mean(flagged_as_threat[withheld_mask])) if np.any(withheld_mask) else 0.0
    withheld_suspicious_rate = float(np.mean(escalated_suspicious[withheld_mask])) if np.any(withheld_mask) else 0.0

    known_attack_recall = float(np.mean(flagged_as_threat[known_attack_mask])) if np.any(known_attack_mask) else 0.0
    overall_attack_recall = float(np.mean(flagged_as_threat[any_attack_mask])) if np.any(any_attack_mask) else 0.0

    return {
        "normal_false_positive_rate": normal_fpr,
        "normal_suspicious_rate": normal_suspicious_rate,
        "withheld_attack_detection_rate": withheld_detected_rate,
        "withheld_suspicious_escalation_rate": withheld_suspicious_rate,
        "known_attack_detection_rate": known_attack_recall,
        "overall_attack_detection_rate": overall_attack_recall,
    }