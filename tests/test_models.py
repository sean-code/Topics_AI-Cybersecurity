import numpy as np
import torch

from src.hybrid.detector import apply_chuad_hybrid_rule
from src.models.autoencoder import TrafficAutoencoder
from src.models.cnn import FlowCNN1D
from src.models.mlp import TabularMLP
from src.models.transformer import FTTransformer


def test_classifier_output_shapes() -> None:
    x = torch.randn(8, 194)
    for model in [
        TabularMLP(194, 8),
        FlowCNN1D(194, 8),
        FTTransformer(194, 8, d_model=32, nhead=4, num_layers=1, dim_feedforward=64),
    ]:
        out = model(x)
        assert out.shape == (8, 8)


def test_autoencoder_and_hybrid_rule() -> None:
    x = torch.randn(4, 194)
    ae = TrafficAutoencoder(194, latent_dim=16)
    errs = ae.reconstruction_error(x).detach().numpy()
    assert errs.shape == (4,)

    idx_to_class = {0: "DoS", 4: "Normal"}
    res = apply_chuad_hybrid_rule(
        classifier_pred_indices=np.array([0, 4, 4, 0]),
        idx_to_class=idx_to_class,
        reconstruction_errors=np.array([0.01, 0.20, 0.01, 0.20]),
        threshold_tau=0.05,
        normal_label="Normal",
    )
    assert res.decisions == ["Known attack", "Suspicious", "Normal", "Known attack"]