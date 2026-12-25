"""
Modul Arsitektur Simple Recurrent Neural Network (Simple RNN)
untuk klasifikasi citra 28x28 grayscale (MNIST, Fashion-MNIST, KMNIST).

Input citra (batch, 1, 28, 28) diubah menjadi sekuens (batch, 28, 28),
di mana:
- seq_len = 28 (baris piksel dari atas ke bawah)
- input_size = 28 (nilai piksel sepanjang satu baris)
"""

from typing import Dict

import torch
import torch.nn as nn


class SimpleRNNClassifier(nn.Module):
    """
    Model klasifikasi berbasis Simple RNN (Elman RNN / nn.RNN) yang fleksibel
    untuk eksperimen hyperparameter:
    - hidden_size   : jumlah neuron/unit tersembunyi pada tiap layer RNN
    - num_layers    : jumlah layer Simple RNN yang ditumpuk (stacked)
    - nonlinearity  : fungsi aktivasi internal RNN ('tanh' atau 'relu')
    - bidirectional : membaca sekuens dua arah (atas->bawah & bawah->atas)
    - dropout       : regularisasi dropout antar-layer dan sebelum classifier
    - use_layernorm : stabilisasi distribusi aktivasi sebelum fully connected layer
    - fc_hidden     : ukuran hidden layer opsional pada classifier head (0 = langsung Linear)
    """

    def __init__(
        self,
        input_size: int = 28,
        hidden_size: int = 64,
        num_layers: int = 1,
        num_classes: int = 10,
        nonlinearity: str = "tanh",
        dropout: float = 0.0,
        bidirectional: bool = False,
        use_layernorm: bool = False,
        fc_hidden: int = 0,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.nonlinearity = nonlinearity
        self.dropout_rate = dropout
        self.bidirectional = bidirectional
        self.use_layernorm = use_layernorm
        self.fc_hidden = fc_hidden

        rnn_dropout = dropout if num_layers > 1 else 0.0
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity=nonlinearity,
            batch_first=True,
            dropout=rnn_dropout,
            bidirectional=bidirectional,
        )

        rnn_out_dim = hidden_size * (2 if bidirectional else 1)
        self.norm = nn.LayerNorm(rnn_out_dim) if use_layernorm else nn.Identity()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if fc_hidden > 0:
            self.classifier = nn.Sequential(
                nn.Linear(rnn_out_dim, fc_hidden),
                nn.ReLU(),
                nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
                nn.Linear(fc_hidden, num_classes),
            )
        else:
            self.classifier = nn.Linear(rnn_out_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, 28, 28) -> (batch, 28, 28)
        if x.dim() == 4:
            x = x.squeeze(1)

        out, h_n = self.rnn(x)
        # Ambil representasi fitur dari hidden state terakhir layer teratas
        if self.bidirectional:
            # h_n[-2] = arah maju (forward), h_n[-1] = arah mundur (backward)
            feat = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            feat = h_n[-1]

        feat = self.norm(feat)
        feat = self.dropout(feat)
        logits = self.classifier(feat)
        return logits


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Menghitung jumlah total dan trainable parameter pada model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}
