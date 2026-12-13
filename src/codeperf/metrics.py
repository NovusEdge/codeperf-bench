from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, roc_auc_score

_EPS = 1e-6


def accuracy(y, p) -> float:
    return float(np.mean((np.asarray(p) > 0.5) == np.asarray(y).astype(bool)))


def auroc(y, p) -> float:
    # sklearn 1.10 warns and returns nan on one class instead of raising; bootstrap_by_group
    # needs the ValueError to skip the replicate.
    if len(np.unique(y)) < 2:
        raise ValueError("auroc needs both classes")
    return float(roc_auc_score(y, p))


def brier(y, p) -> float:
    return float(brier_score_loss(y, p))


def ece(y, p, n_bins: int = 10) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    # p == 1.0 belongs in the last bin, hence the clip.
    idx = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            total += mask.sum() * abs(y[mask].mean() - p[mask].mean())
    return float(total / len(p))


def apply_temperature(p, T: float) -> np.ndarray:
    return expit(logit(np.clip(p, _EPS, 1 - _EPS)) / T)


def fit_temperature(y_dev, p_dev) -> float:
    y = np.asarray(y_dev, dtype=float)

    def nll(T: float) -> float:
        q = np.clip(apply_temperature(p_dev, T), _EPS, 1 - _EPS)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))

    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def swap_consistency(p_first_ab, p_first_ba) -> float:
    return float(np.mean((np.asarray(p_first_ab) > 0.5) == (np.asarray(p_first_ba) < 0.5)))


def coverage_curve(y, p, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)) -> pd.DataFrame:
    y, p = np.asarray(y), np.asarray(p)
    confidence = np.maximum(p, 1 - p)
    correct = (p > 0.5) == y.astype(bool)
    rows = []
    for t in thresholds:
        keep = confidence >= t
        rows.append({
            "threshold": t,
            "coverage": float(keep.mean()),
            "accuracy": float(correct[keep].mean()) if keep.any() else float("nan"),
        })
    return pd.DataFrame(rows)


def bootstrap_by_group(df: pd.DataFrame, stat: Callable[[pd.DataFrame], float],
                       group: str = "problem_id", n: int = 2000,
                       seed: int = 0) -> tuple[float, float, float, int]:
    rng = np.random.default_rng(seed)
    parts = {k: g for k, g in df.groupby(group)}
    keys = list(parts)
    values, skipped = [], 0
    for _ in range(n):
        picked = rng.choice(len(keys), size=len(keys), replace=True)
        try:
            values.append(stat(pd.concat([parts[keys[i]] for i in picked])))
        except ValueError:
            skipped += 1
    lo, hi = np.percentile(values, [2.5, 97.5]) if values else (float("nan"), float("nan"))
    return float(stat(df)), float(lo), float(hi), skipped


def paired_diff_by_group(df: pd.DataFrame, col_a: str, col_b: str, y: str = "y",
                         group: str = "problem_id", n: int = 2000,
                         seed: int = 0) -> tuple[float, float, float]:
    def diff(d: pd.DataFrame) -> float:
        return accuracy(d[y], d[col_a]) - accuracy(d[y], d[col_b])

    est, lo, hi, _ = bootstrap_by_group(df, diff, group=group, n=n, seed=seed)
    return est, lo, hi
