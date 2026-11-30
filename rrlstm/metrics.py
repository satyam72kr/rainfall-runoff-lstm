"""
Evaluation metrics for streamflow simulation.

Sab functions sirf un dinon par chalte hain jahan observed aur simulated dono
available hain (NaN wale din apne aap hat jaate hain).

References:
    NSE: Nash, J. E. and Sutcliffe, J. V. (1970). River flow forecasting through
         conceptual models part I. Journal of Hydrology, 10(3), 282-290.
    KGE: Gupta, H. V., Kling, H., Yilmaz, K. K. and Martinez, G. F. (2009).
         Decomposition of the mean squared error and NSE performance criteria.
         Journal of Hydrology, 377, 80-91.
"""

import numpy as np


def _clean(obs, sim):
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    if obs.shape != sim.shape:
        raise ValueError(f"Shape mismatch: obs {obs.shape}, sim {sim.shape}")
    mask = np.isfinite(obs) & np.isfinite(sim)
    if mask.sum() < 2:
        raise ValueError("Kam se kam 2 valid din chahiye")
    return obs[mask], sim[mask]


def nse(obs, sim):
    """NSE = 1 - sum((obs - sim)^2) / sum((obs - mean(obs))^2)."""
    obs, sim = _clean(obs, sim)
    denom = np.sum((obs - obs.mean()) ** 2)
    if denom == 0:
        raise ValueError("Observed flow constant hai, NSE defined nahi")
    return float(1.0 - np.sum((obs - sim) ** 2) / denom)


def kge_components(obs, sim):
    """
    r     : Pearson correlation (timing)
    alpha : std(sim) / std(obs) (variability)
    beta  : mean(sim) / mean(obs) (bias / volume)
    """
    obs, sim = _clean(obs, sim)
    r = float(np.corrcoef(obs, sim)[0, 1])
    alpha = float(sim.std() / obs.std())
    beta = float(sim.mean() / obs.mean())
    return r, alpha, beta


def kge(obs, sim):
    """KGE = 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2), Gupta et al. (2009)."""
    r, alpha, beta = kge_components(obs, sim)
    return float(1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def rmse(obs, sim):
    obs, sim = _clean(obs, sim)
    return float(np.sqrt(np.mean((obs - sim) ** 2)))


def all_metrics(obs, sim):
    r, alpha, beta = kge_components(obs, sim)
    return {
        "NSE": nse(obs, sim),
        "KGE": kge(obs, sim),
        "KGE_r": r,
        "KGE_alpha": alpha,
        "KGE_beta": beta,
        "RMSE": rmse(obs, sim),
        "n_days": int(_clean(obs, sim)[0].size),
    }
