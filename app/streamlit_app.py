import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import torch



import sys
from pathlib import Path

# Add robust-intrusion-detection/ to sys.path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))



from src.data.dataset import load_prepared_bundle
from src.evaluation.robustness import (
    apply_feature_masking,
    apply_feature_scale_shift,
    apply_gaussian_noise,
)
from src.hybrid.detector import apply_chuad_hybrid_rule
from src.models.autoencoder import TrafficAutoencoder
from src.training.train_classifier import build_classifier

st.set_page_config(page_title="CyberGuard AI — CHUAD Threat Detection", layout="wide")


@st.cache_resource
def load_assets(seed: int = 42) -> Tuple[Dict[str, torch.nn.Module], TrafficAutoencoder, float, Dict]:
    device = torch.device("cpu")
    bundle = load_prepared_bundle(Path("data/processed"))

    models: Dict[str, torch.nn.Module] = {}
    for name in ["mlp", "cnn", "transformer"]:
        ckpt_path = Path(f"artifacts/checkpoints/{name}_seed{seed}_best.pt")
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=device)
            m = build_classifier(name, int(ckpt["input_dim"]), int(ckpt["num_classes"]))
            m.load_state_dict(ckpt["model_state_dict"])
            m.eval()
            models[name] = m

    ae_path = Path(f"artifacts/checkpoints/autoencoder_seed{seed}_best.pt")
    if not ae_path.exists():
        raise FileNotFoundError(f"Missing Autoencoder checkpoint: {ae_path}")
    ae_ckpt = torch.load(ae_path, map_location=device)
    ae = TrafficAutoencoder(
        input_dim=int(ae_ckpt["input_dim"]),
        hidden_dims=(128, 64),
        latent_dim=int(ae_ckpt.get("latent_dim", 32)),
    )
    ae.load_state_dict(ae_ckpt["model_state_dict"])
    ae.eval()
    tau = float(ae_ckpt["threshold_tau"])

    return models, ae, tau, bundle.metadata


@st.cache_data
def get_test_arrays():
    bundle = load_prepared_bundle(Path("data/processed"))
    return bundle.X_test, bundle.attack_test, bundle.y_test_cls


@torch.no_grad()
def run_inference(
    models: Dict[str, torch.nn.Module],
    ae: TrafficAutoencoder,
    tau: float,
    X_batch: np.ndarray,
    idx_to_class: Dict[int, str],
) -> Dict[str, Dict]:
    tensor_x = torch.from_numpy(np.asarray(X_batch, dtype=np.float32))
    recon_errs = ae.reconstruction_error(tensor_x).numpy()

    outputs = {}
    for name, model in models.items():
        logits = model(tensor_x)
        probs = torch.softmax(logits, dim=1).numpy()
        preds = np.argmax(probs, axis=1)
        hybrid = apply_chuad_hybrid_rule(
            classifier_pred_indices=preds,
            idx_to_class=idx_to_class,
            reconstruction_errors=recon_errs,
            threshold_tau=tau,
            normal_label="Normal",
        )
        outputs[name] = {
            "preds": preds,
            "probs": probs,
            "decisions": hybrid.decisions,
            "pred_names": hybrid.predicted_class_names,
            "recon_errors": recon_errs,
            "is_anomalous": hybrid.is_anomalous,
        }
    return outputs


st.title("CyberGuard AI — Calibrated Hybrid Unseen-Attack Detection (CHUAD)")
st.caption("Evaluates preprocessed UNSW-NB15 network flow records using PyTorch classifiers + Autoencoder anomaly scoring.")

seed = st.sidebar.selectbox("Checkpoint Seed", options=[42, 123, 2026], index=0)

try:
    models, ae, tau, metadata = load_assets(seed=seed)
    X_test, attack_test, _ = get_test_arrays()
except Exception as exc:
    st.error(f"Could not load checkpoints or processed data: {exc}")
    st.stop()

if not models:
    st.warning(f"No classifier checkpoints found for seed {seed}. Run training first.")
    st.stop()

idx_to_class = {int(k): v for k, v in metadata.get("idx_to_class", {}).items()}
withheld = metadata.get("withheld_categories", ["Analysis", "Backdoor"])

st.sidebar.metric("Calibrated Threshold (τ)", f"{tau:.5f}")
st.sidebar.write("Loaded Models:", ", ".join(m.upper() for m in models.keys()))
st.sidebar.write("Withheld Attack Categories:", ", ".join(withheld))

tab1, tab2, tab3, tab4 = st.tabs(
    ["1. Traffic Inspector", "2. Model Comparison", "3. Threat Analysis", "4. Robustness Lab"]
)

with tab1:
    st.subheader("Inspect Individual Test Flows")
    filter_cat = st.selectbox(
        "Filter test records by ground-truth category",
        options=["All"] + sorted(set(attack_test.tolist())),
    )
    if filter_cat == "All":
        candidate_indices = np.arange(len(X_test))
    else:
        candidate_indices = np.where(attack_test == filter_cat)[0]

    pos = st.slider("Select record index within filter", 0, max(len(candidate_indices) - 1, 0), 0)
    rec_idx = int(candidate_indices[pos])
    sample_x = X_test[rec_idx : rec_idx + 1]
    true_cat = str(attack_test[rec_idx])

    st.info(f"**Selected Test Row:** `{rec_idx}` | **Ground-Truth Category:** `{true_cat}` {'(Withheld Unseen Category)' if true_cat in withheld else ''}")

    res = run_inference(models, ae, tau, sample_x, idx_to_class)
    cols = st.columns(len(res))
    for col, (m_name, out) in zip(cols, res.items()):
        with col:
            st.markdown(f"### {m_name.upper()}")
            st.metric("CHUAD Decision", out["decisions"][0])
            st.write(f"**Classifier Prediction:** {out['pred_names'][0]}")
            st.write(f"**Reconstruction Error:** `{out['recon_errors'][0]:.5f}` (τ = `{tau:.5f}`)")

with tab2:
    st.subheader("Saved Experiment Results Comparison")
    summary_path = Path("experiments/results/aggregated_summary.json")
    if summary_path.exists():
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        st.dataframe(pd.DataFrame.from_dict(summary_data, orient="index"), use_container_width=True)
    else:
        st.info("Run `python -m src.evaluation.summarize_results` after evaluation to populate the multi-seed comparison table.")

with tab3:
    st.subheader("Batch Threat & Anomaly Breakdown (500-Sample Slice)")
    batch_size = st.slider("Sample slice size", 100, 2000, 500, step=100)
    selected_model = st.selectbox("Select Classifier", options=list(models.keys()))
    res_batch = run_inference({selected_model: models[selected_model]}, ae, tau, X_test[:batch_size], idx_to_class)[selected_model]

    df_view = pd.DataFrame(
        {
            "Ground Truth": attack_test[:batch_size],
            "Is Withheld": np.isin(attack_test[:batch_size], withheld),
            "Classifier Pred": res_batch["pred_names"],
            "Recon Error": res_batch["recon_errors"],
            "CHUAD Decision": res_batch["decisions"],
        }
    )
    st.dataframe(df_view.head(50), use_container_width=True)
    st.bar_chart(df_view["CHUAD Decision"].value_counts())

with tab4:
    st.subheader("Distribution-Shift Robustness Lab")
    perturbation = st.selectbox(
        "Perturbation Type",
        options=["None (Clean)", "Gaussian Noise (σ=0.25)", "Gaussian Noise (σ=0.50)", "Feature Masking (p=0.15)", "Feature Scale/Shift (1.15x + 0.2)"],
    )
    rob_model = st.selectbox("Model to Stress-Test", options=list(models.keys()), key="rob_model")
    X_slice = X_test[:1000]
    y_slice_att = attack_test[:1000]

    if perturbation == "Gaussian Noise (σ=0.25)":
        X_mod = apply_gaussian_noise(X_slice, sigma=0.25, seed=seed)
    elif perturbation == "Gaussian Noise (σ=0.50)":
        X_mod = apply_gaussian_noise(X_slice, sigma=0.50, seed=seed)
    elif perturbation == "Feature Masking (p=0.15)":
        X_mod = apply_feature_masking(X_slice, mask_prob=0.15, seed=seed)
    elif perturbation == "Feature Scale/Shift (1.15x + 0.2)":
        X_mod = apply_feature_scale_shift(X_slice, scale=1.15, shift=0.2)
    else:
        X_mod = X_slice

    out_rob = run_inference({rob_model: models[rob_model]}, ae, tau, X_mod, idx_to_class)[rob_model]
    dec_arr = np.asarray(out_rob["decisions"])
    withheld_mask = np.isin(y_slice_att, withheld)
    normal_mask = y_slice_att == "Normal"

    c1, c2, c3 = st.columns(3)
    c1.metric("Withheld Attack Recall", f"{np.mean(dec_arr[withheld_mask] != 'Normal'):.4f}")
    c2.metric("Normal False Positive Rate", f"{np.mean(dec_arr[normal_mask] != 'Normal'):.4f}")
    c3.metric("Mean Reconstruction Error", f"{np.mean(out_rob['recon_errors']):.5f}")