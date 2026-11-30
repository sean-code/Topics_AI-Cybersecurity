import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List
import numpy as np


def load_eval_reports(results_dir: Path) -> List[Dict]:
    reports = []
    for p in sorted(results_dir.glob("*_chuad_eval_seed*.json")):
        reports.append(json.loads(p.read_text(encoding="utf-8")))
    return reports


def fmt_mean_std(vals: List[float]) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return "N/A"
    if len(arr) == 1:
        return f"{arr[0]:.4f}"
    return f"{np.mean(arr):.4f} ± {np.std(arr):.4f}"


def main() -> None:
    results_dir = Path("experiments/results")
    reports = load_eval_reports(results_dir)
    if not reports:
        print("No *_chuad_eval_seed*.json files found yet.")
        return

    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for r in reports:
        grouped[r["model"]].append(r)

    print("\n=== Main CHUAD Comparison (Mean ± Std across seeds) ===")
    header = f"{'Model':<14} | {'Seeds':<5} | {'Test Acc':<17} | {'Macro F1':<17} | {'Withheld Rec':<17} | {'Normal FPR':<17} | {'Latency (ms)':<12}"
    print(header)
    print("-" * len(header))

    summary_rows = {}
    for model, runs in sorted(grouped.items()):
        accs = [x["classification_summary"]["accuracy"] for x in runs]
        f1s = [x["classification_summary"]["macro_f1"] for x in runs]
        w_rec = [x["unseen_and_hybrid_evaluation"]["hybrid_metrics"]["withheld_attack_detection_rate"] for x in runs]
        fprs = [x["unseen_and_hybrid_evaluation"]["hybrid_metrics"]["normal_false_positive_rate"] for x in runs]
        lats = [x["efficiency"]["classifier_latency_ms_per_sample"] for x in runs]

        print(
            f"{model:<14} | {len(runs):<5} | {fmt_mean_std(accs):<17} | {fmt_mean_std(f1s):<17} | "
            f"{fmt_mean_std(w_rec):<17} | {fmt_mean_std(fprs):<17} | {fmt_mean_std(lats):<12}"
        )

        summary_rows[model] = {
            "num_seeds": len(runs),
            "accuracy": fmt_mean_std(accs),
            "macro_f1": fmt_mean_std(f1s),
            "withheld_attack_detection_rate": fmt_mean_std(w_rec),
            "normal_false_positive_rate": fmt_mean_std(fprs),
            "latency_ms_per_sample": fmt_mean_std(lats),
        }

    print("\n=== Distribution Shift Robustness (Macro F1 / Withheld Recall) ===")
    shift_keys = [
        "clean",
        "gaussian_noise_sigma_0.25",
        "gaussian_noise_sigma_0.50",
        "feature_masking_p_0.15",
        "feature_scale_shift_1.15_0.2",
    ]
    for model, runs in sorted(grouped.items()):
        print(f"\nModel: {model}")
        for sk in shift_keys:
            s_f1 = [x["distribution_shift_robustness"][sk]["classification"]["macro_f1"] for x in runs]
            s_wr = [x["distribution_shift_robustness"][sk]["hybrid"]["withheld_attack_detection_rate"] for x in runs]
            s_fpr = [x["distribution_shift_robustness"][sk]["hybrid"]["normal_false_positive_rate"] for x in runs]
            print(f"  {sk:<30} -> Macro F1: {fmt_mean_std(s_f1)} | Withheld Rec: {fmt_mean_std(s_wr)} | FPR: {fmt_mean_std(s_fpr)}")

    out_summary = results_dir / "aggregated_summary.json"
    out_summary.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"\nSaved aggregated summary to {out_summary}")


if __name__ == "__main__":
    main()