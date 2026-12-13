import numpy as np
import pandas as pd

from codeperf.metrics import (
    apply_temperature,
    auroc,
    bootstrap_by_group,
    coverage_curve,
    ece,
    fit_temperature,
    swap_consistency,
)

rng = np.random.default_rng(0)

def test_ece_zero_when_calibrated_and_high_when_overconfident():
    p = rng.uniform(0, 1, 20000); y = (rng.uniform(0, 1, 20000) < p).astype(int)
    assert ece(y, p) < 0.02
    assert ece(y, np.where(p > 0.5, 0.99, 0.01)) > 0.2

def test_temperature_cools_overconfident_scores():
    p = rng.uniform(0, 1, 5000); y = (rng.uniform(0, 1, 5000) < p).astype(int)
    hot = 1 / (1 + np.exp(-3 * np.log(p / (1 - p))))
    T = fit_temperature(y, hot)
    assert 2.5 < T < 3.5 and ece(y, apply_temperature(hot, T)) < ece(y, hot)

def test_swap_consistency():
    assert swap_consistency(np.array([0.9, 0.8]), np.array([0.1, 0.7])) == 0.5

def test_coverage_monotone():
    p = rng.uniform(0, 1, 1000); y = (p > 0.5).astype(int)
    c = coverage_curve(y, p)
    assert c.coverage.is_monotonic_decreasing and (c.accuracy == 1.0).all()

def test_bootstrap_skips_degenerate():
    df = pd.DataFrame({"problem_id": ["a", "a", "b", "b"], "y": [1, 1, 0, 0], "p": [0.9, 0.8, 0.2, 0.3]})
    est, lo, hi, skipped = bootstrap_by_group(df, lambda d: auroc(d.y, d.p), n=400)
    assert est == 1.0 and skipped > 0 and lo <= est <= hi
