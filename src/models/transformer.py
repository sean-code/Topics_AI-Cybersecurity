import torch
import torch.nn as nn


class FTTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")

        self.input_dim = input_dim
        self.d_model = d_model

        # Per-feature linear tokenizer: weight and bias per input feature
        self.token_weights = nn.Parameter(torch.randn(input_dim, d_model) * 0.02)
        self.token_biases = nn.Parameter(torch.zeros(input_dim, d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        self.token_dropout = nn.Dropout(p=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, input_dim) -> tokens: (batch, input_dim, d_model)
        tokens = x.unsqueeze(-1) * self.token_weights.unsqueeze(0) + self.token_biases.unsqueeze(0)
        batch_size = x.size(0)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)

        seq = torch.cat([cls_tokens, tokens], dim=1)
        seq = self.token_dropout(seq)
        encoded = self.encoder(seq)

        cls_out = self.norm(encoded[:, 0, :])
        return self.head(cls_out)