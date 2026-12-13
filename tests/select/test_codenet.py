from pathlib import Path

import numpy as np

from codeperf.select.codenet import (
    candidate_pairs,
    eligible,
    load_metadata,
    stdlib_only,
)

FIX = Path(__file__).parents[1] / "fixtures/toy"


def toy_eligible():
    return eligible(load_metadata([FIX / "meta_p00001.csv"]), {"p00001"})


def test_eligible_filters_status_language_and_pie():
    df = toy_eligible()
    assert set(df.status) == {"Accepted"}
    assert not df.original_language.str.contains("PyPy|Python \\(2", regex=True).any()
    assert not df.original_language.str.contains("Clang").any()
    assert set(df.problem_id) == {"p00001"}
    assert df.groupby("lang").size().to_dict() == {"cpp": 5, "py": 6}


def test_pairs_respect_caps_and_kinds():
    c = candidate_pairs(toy_eligible(), "py", n=8, max_per_problem=4, rng=np.random.default_rng(0))
    assert 0 < len(c) <= 4 and set(c.kind) <= {"same_user", "diff_user"}
    assert (c.a != c.b).all()
    same = c[c.kind == "same_user"]
    assert (same.user_a == same.user_b).all()
    diff = c[c.kind == "diff_user"]
    assert (diff.user_a != diff.user_b).all()


def test_no_program_in_more_than_two_pairs():
    c = candidate_pairs(toy_eligible(), "py", n=30, max_per_problem=30, rng=np.random.default_rng(1))
    assert len(c) > 0
    assert (c.a.tolist() + c.b.tolist()).count(c.a.iloc[0]) <= 2
    counts = np.unique(c.a.tolist() + c.b.tolist(), return_counts=True)[1]
    assert counts.max() <= 2


def test_pairs_carry_judge_ratio_at_least_min():
    c = candidate_pairs(toy_eligible(), "cpp", n=10, max_per_problem=10, rng=np.random.default_rng(2))
    hi = c[["judge_ms_a", "judge_ms_b"]].max(axis=1)
    lo = c[["judge_ms_a", "judge_ms_b"]].min(axis=1).clip(lower=1)
    assert (hi / lo >= 1.2).all()


def test_stdlib_only():
    assert stdlib_only("import sys, heapq\nfrom bisect import bisect\n")
    assert not stdlib_only("import numpy as np\n")
    assert not stdlib_only("from scipy.sparse import csr_matrix\n")
    assert not stdlib_only("def broken(:\n")
