"""
Data helpers: normalization aur LSTM ke liye sequence samples.

Har sample:
    input  x = din (t - seq_len + 1) se din t tak ka [prcp_mm, t2m_c]   shape (seq_len, 2)
    target y = din t ka q_m3s
Matlab model din t ka flow, din t tak ki baarish aur temperature dekh kar batata hai.
Pichhla observed flow input mein NAHI hai.

Normalization sirf "train" split ke mean/std se hota hai, taaki validation/test
ki koi jaankari model mein na jaaye.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

FEATURES = ["prcp_mm", "t2m_c"]
TARGET = "q_m3s"


def compute_stats(df: pd.DataFrame) -> dict:
    train = df[df["split"] == "train"]
    stats = {}
    for col in FEATURES + [TARGET]:
        s = train[col].dropna()
        stats[col] = {"mean": float(s.mean()), "std": float(s.std())}
    return stats


def normalize(values: np.ndarray, stat: dict) -> np.ndarray:
    return (values - stat["mean"]) / stat["std"]


def denormalize(values: np.ndarray, stat: dict) -> np.ndarray:
    return values * stat["std"] + stat["mean"]


def eval_mask(df: pd.DataFrame) -> pd.Series:
    """Woh din jahan Q(t) aur Q(t-1) dono observed hain (persistence ke saath fair comparison)."""
    return df[TARGET].notna() & df[TARGET].shift(1).notna()


class SequenceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, split: str, seq_len: int, stats: dict,
                 require_target: bool = True):
        if df[FEATURES].isna().any().any():
            raise ValueError("Forcing (inputs) mein NaN hai")
        x = np.stack([normalize(df[c].to_numpy(float), stats[c]) for c in FEATURES], axis=1)
        y = normalize(df[TARGET].to_numpy(float), stats[TARGET])
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.seq_len = seq_len

        in_split = (df["split"] == split).to_numpy().copy()
        if require_target:
            in_split = in_split & df[TARGET].notna().to_numpy()
        idx = np.where(in_split)[0]
        self.idx = idx[idx >= seq_len - 1]  # poori history available honi chahiye
        self.dates = df.index[self.idx]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        t = self.idx[i]
        return self.x[t - self.seq_len + 1: t + 1], self.y[t]
