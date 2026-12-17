import torch
import torch.nn as nn


class TransformerEEG(nn.Module):

    def __init__(
        self,
        patch=16,
        hidden=64,
        camadas=2,
        n_classes=5,
        dropout=0.3
    ):
        super().__init__()

        self.patch = patch

        self.embedding = nn.Linear(patch, hidden)

        self.posicao = nn.Parameter(
            torch.zeros(1, 32, hidden)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=128,
            dropout=dropout,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=camadas
        )

        self.dropout = nn.Dropout(dropout)

        self.saida = nn.Linear(hidden, n_classes)

    def forward(self, x):

        x = x.reshape(x.shape[0], -1, self.patch)

        x = self.embedding(x)

        x = x + self.posicao

        x = self.transformer(x)

        x = x.mean(dim=1)

        return self.saida(self.dropout(x))
    
class LSTMEEG(nn.Module):

    def __init__(
        self,
        patch=16,
        hidden=64,
        camadas=2,
        n_classes=5,
        dropout=0.3
    ):
        super().__init__()

        self.patch = patch

        self.lstm = nn.LSTM(
            input_size=patch,
            hidden_size=hidden,
            num_layers=camadas,
            batch_first=True,
            dropout=dropout if camadas > 1 else 0.0
        )

        self.dropout = nn.Dropout(dropout)

        self.saida = nn.Linear(hidden, n_classes)

    def forward(self, x):

        # Convert windows into sequences of patches
        x = x.reshape(x.shape[0], -1, self.patch)

        _, (h_n, _) = self.lstm(x)

        # Use the last hidden state
        h = h_n[-1]

        return self.saida(self.dropout(h))