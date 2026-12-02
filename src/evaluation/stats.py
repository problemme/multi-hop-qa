"""Bootstrap confidence intervals, including paired differences between conditions."""
from __future__ import annotations

import numpy as np


def bootstrap_mean_ci(values, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 42) -> dict:
    x = np.asarray([v for v in values if v is not None], dtype=float)
    if x.size == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    idx = np.random.default_rng(seed).integers(0, x.size, size=(n_boot, x.size))
    lo, hi = np.quantile(x[idx].mean(axis=1), [alpha / 2, 1 - alpha / 2])
    return {"mean": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(x.size)}


def paired_bootstrap(base, new, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 42) -> dict:
    """Mean of (new - base) over the same questions, with a percentile CI and a two-sided p-value."""
    a, b = np.asarray(base, dtype=float), np.asarray(new, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired_bootstrap needs aligned arrays of equal length")
    if a.size == 0:
        return {"diff": None, "ci_low": None, "ci_high": None, "p_value": None, "n": 0}
    d = b - a
    idx = np.random.default_rng(seed).integers(0, d.size, size=(n_boot, d.size))
    boot = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_value": float(p), "n": int(d.size)}
