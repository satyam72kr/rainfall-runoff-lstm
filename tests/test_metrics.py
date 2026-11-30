"""
Metrics ke tests. Chalane ke liye (repo root se):  python -m pytest tests/ -v

Har test ek aisa case hai jiska jawab hum haath se jaante hain.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rrlstm.metrics import all_metrics, kge, kge_components, nse, rmse  # noqa: E402

OBS = np.array([1.0, 2.0, 3.0, 4.0, 5.0])


def test_perfect_prediction():
    assert nse(OBS, OBS) == pytest.approx(1.0)
    assert kge(OBS, OBS) == pytest.approx(1.0)
    assert rmse(OBS, OBS) == pytest.approx(0.0)


def test_mean_prediction_gives_nse_zero():
    # Har din observed mean bolna -> NSE exactly 0 (definition se)
    assert nse(OBS, np.full_like(OBS, OBS.mean())) == pytest.approx(0.0)


def test_rmse_known_value():
    # Har din 2 ka error -> RMSE = 2
    assert rmse(OBS, OBS + 2) == pytest.approx(2.0)


def test_kge_bias_only():
    # sim = 2 x obs: r = 1, alpha = 2, beta = 2 -> KGE = 1 - sqrt(0 + 1 + 1)
    r, alpha, beta = kge_components(OBS, 2 * OBS)
    assert (r, alpha, beta) == pytest.approx((1.0, 2.0, 2.0))
    assert kge(OBS, 2 * OBS) == pytest.approx(1 - np.sqrt(2))


def test_nan_days_are_ignored():
    obs = np.array([1.0, np.nan, 3.0, 4.0, 5.0])
    sim = np.array([1.0, 99.0, 3.0, np.nan, 5.0])
    m = all_metrics(obs, sim)
    assert m["n_days"] == 3
    assert m["NSE"] == pytest.approx(1.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        nse(OBS, OBS[:3])
