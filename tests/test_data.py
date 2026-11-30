"""
Data pipeline ke tests. Sabse zaroori: input window ka aakhri din = target ka din,
aur normalization sirf train data se.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rrlstm.data import SequenceDataset, compute_stats, eval_mask  # noqa: E402
from rrlstm.model import LSTMRunoff  # noqa: E402


@pytest.fixture
def df():
    dates = pd.date_range("2000-01-01", periods=40, freq="D")
    d = pd.DataFrame({
        "prcp_mm": np.arange(40, dtype=float),   # din ka number = rainfall, pehchanna aasaan
        "t2m_c": np.full(40, 25.0) + np.arange(40) * 0.1,
        "q_m3s": np.arange(40, dtype=float) * 10,
        "split": ["train"] * 20 + ["val"] * 10 + ["test"] * 10,
    }, index=dates)
    d.loc[d.index[25], "q_m3s"] = np.nan  # ek missing target
    return d


def test_window_ends_on_target_day(df):
    stats = compute_stats(df)
    ds = SequenceDataset(df, "val", seq_len=5, stats=stats)
    x, y = ds[0]
    t = ds.idx[0]
    # input ka aakhri din (normalized prcp) = din t ka prcp
    expected_last = (df["prcp_mm"].iloc[t] - stats["prcp_mm"]["mean"]) / stats["prcp_mm"]["std"]
    assert x.shape == (5, 2)
    assert x[-1, 0].item() == pytest.approx(expected_last, rel=1e-5)
    expected_y = (df["q_m3s"].iloc[t] - stats["q_m3s"]["mean"]) / stats["q_m3s"]["std"]
    assert y.item() == pytest.approx(expected_y, rel=1e-5)


def test_missing_target_skipped(df):
    ds = SequenceDataset(df, "val", seq_len=5, stats=compute_stats(df))
    assert df.index[25] not in ds.dates
    assert len(ds) == 9


def test_stats_use_train_only(df):
    stats = compute_stats(df)
    assert stats["prcp_mm"]["mean"] == pytest.approx(np.arange(20).mean())


def test_first_samples_need_full_history(df):
    ds = SequenceDataset(df, "train", seq_len=5, stats=compute_stats(df))
    assert ds.idx.min() == 4  # din 0-3 ke paas 5 din ki history nahi


def test_eval_mask_needs_previous_day(df):
    m = eval_mask(df)
    assert not m.iloc[0]          # pehle din ka "kal" nahi
    assert not m.iloc[25] and not m.iloc[26]  # missing din aur uske agle din


def test_model_output_shape():
    model = LSTMRunoff()
    assert model(torch.zeros(8, 365, 2)).shape == (8,)
