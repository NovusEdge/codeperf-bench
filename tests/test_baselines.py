import numpy as np
import pandas as pd

from codeperf.baselines import (
    faster_is_longer_rate,
    fit_feature_gbt,
    label_balance,
    majority_p,
    metadata_lr,
    shorter_is_faster,
    spec_meta,
    swap_sides,
)

rng = np.random.default_rng(0)


def synth(n=600, signal=True):
    # b != a: a tie has no direction, and the antisymmetric model must answer 0.5 there.
    a = rng.integers(0, 4, n)
    b = (a + rng.integers(1, 4, n)) % 4
    X = pd.DataFrame({"a_max_loop_depth": a, "b_max_loop_depth": b, "d_max_loop_depth": a - b,
                      "a_n_tokens": rng.integers(50, 500, n), "b_n_tokens": rng.integers(50, 500, n)})
    X["d_n_tokens"] = X.a_n_tokens - X.b_n_tokens
    y = (a < b).astype(int) if signal else rng.integers(0, 2, n)
    return X, y


def test_gbt_finds_planted_feature_and_is_antisymmetric():
    X, y = synth()
    m = fit_feature_gbt(X[:400], y[:400])
    assert (m.predict_p(X[400:]).round() == y[400:]).mean() > 0.9
    sw = swap_sides(X[400:])
    assert np.allclose(m.predict_p(X[400:]) + m.predict_p(sw), 1.0, atol=1e-6)


def test_metadata_lr_at_chance_on_noise():
    rng = np.random.default_rng(1)
    meta = pd.DataFrame({"d_bytes": rng.normal(size=600), "d_lines": rng.normal(size=600)})
    r = metadata_lr(meta, rng.integers(0, 2, 600), np.repeat(np.arange(60), 10),
                    ["d_bytes", "d_lines"], n_boot=200)
    assert r["at_chance"]


def test_metadata_lr_detects_leak():
    d = rng.normal(size=600)
    meta = pd.DataFrame({"d_bytes": d, "d_lines": rng.normal(size=600)})
    r = metadata_lr(meta, (d > 0).astype(int), np.repeat(np.arange(60), 10),
                    ["d_bytes", "d_lines"], n_boot=200)
    assert not r["at_chance"] and r["accuracy_lo"] > 0.9


def test_shorter_and_balance():
    assert shorter_is_faster(np.array([10, 20, 5]), np.array([20, 10, 5])).tolist() == [1.0, 0.0, 0.5]
    share, lo, hi = label_balance(pd.Series(["A"] * 50 + ["B"] * 50))
    assert share == 0.5 and lo < 0.5 < hi
    assert majority_p([1, 1, 0, 1]) == 0.75


def test_faster_is_longer_rate_ignores_ties():
    df = pd.DataFrame({"a_n_tokens": [10, 20, 5], "b_n_tokens": [20, 10, 5],
                       "faster": ["A", "A", "A"]})
    assert faster_is_longer_rate(df) == 0.5


def test_spec_meta_columns_and_signs():
    programs = pd.DataFrame({
        "program_id": ["p1", "p2"], "n_bytes": [100, 40], "n_lines": [10, 4],
        "submitted_at": [5, 9], "user_hash": ["u1", "u1"]})
    pairs = pd.DataFrame({"pair_id": ["x"], "problem_id": ["P"], "a": ["p1"], "b": ["p2"]})
    m = spec_meta(pairs, programs).iloc[0]
    assert (m.d_bytes, m.d_lines, m.d_order, m.d_user) == (60, 6, -4, 0)
    assert 0 <= m.problem_code < 1
