"""
LSTM rainfall-runoff model.

Architecture (Kratzert et al., 2018, HESS 22, 6005-6022, single-basin setup):
    2 stacked LSTM layers, 20 hidden units each, dropout 0.1,
    phir ek Linear layer jo aakhri time step ke hidden state se flow nikalti hai.
"""

import torch
from torch import nn


class LSTMRunoff(nn.Module):
    def __init__(self, n_inputs: int = 2, hidden: int = 20, layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)              # (batch, seq_len, hidden)
        last = self.dropout(out[:, -1, :])  # sirf aakhri din (din t) ka hidden state
        return self.head(last).squeeze(-1)  # (batch,)
