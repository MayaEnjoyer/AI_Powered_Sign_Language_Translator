from __future__ import annotations

import torch
import torch.nn as nn


class LandmarkGRUClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        num_classes: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.30,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()

        gru_dropout = dropout if num_layers > 1 else 0.0
        output_size = hidden_size * 2 if bidirectional else hidden_size

        self.input_norm = nn.LayerNorm(input_size)
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
            bidirectional=bidirectional,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(output_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        _, hidden = self.gru(x)

        if self.gru.bidirectional:
            forward_hidden = hidden[-2]
            backward_hidden = hidden[-1]
            features = torch.cat([forward_hidden, backward_hidden], dim=1)
        else:
            features = hidden[-1]

        features = self.dropout(features)
        return self.classifier(features)
