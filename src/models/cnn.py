from typing import Sequence
import torch
import torch.nn as nn


class FlowCNN1D(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        channels: Sequence[int] = (64, 128),
        kernel_size: int = 3,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if len(channels) < 1:
            raise ValueError("channels must contain at least one channel width.")

        padding = kernel_size // 2
        blocks = []
        in_ch = 1
        for out_ch in channels:
            blocks.append(nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False))
            blocks.append(nn.BatchNorm1d(out_ch))
            blocks.append(nn.ReLU(inplace=True))
            blocks.append(nn.MaxPool1d(kernel_size=2, stride=2))
            blocks.append(nn.Dropout(p=dropout))
            in_ch = out_ch

        self.conv_blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, input_dim) -> (batch, 1, input_dim)
        seq = x.unsqueeze(1)
        feat = self.conv_blocks(seq)
        pooled = self.pool(feat).squeeze(-1)
        return self.classifier(pooled)