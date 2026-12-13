import pandas as pd
import pytest

from codeperf.schema import Pair, load_thresholds, read_table, write_table


def test_thresholds_carry_spec_values():
    t = load_thresholds()
    assert (
        t["min_ratio"] == 1.2
        and t["near_dup"] == 0.98
        and t["max_pairs_per_problem"] == 10
    )
    assert (
        t["gate1_agree"] == 0.95
        and t["replay_agree"] == 0.95
        and t["tag_agree"] == 0.85
    )
    assert t["buckets"] == [[1.2, 2], [2, 5], [5, None]]
    assert t["targets"] == {"acc_2x": 0.80, "ece": 0.10, "p95_ms": 100}


def test_pair_rejects_same_program():
    with pytest.raises(ValueError):
        Pair(
            pair_id="p",
            problem_id="x",
            lang="cpp",
            kind="diff_user",
            a="s1",
            b="s1",
            split=None,
        )


def test_table_roundtrip_is_atomic(tmp_path):
    write_table(pd.DataFrame({"a": [1]}), "t", tmp_path)
    assert not list(tmp_path.glob("*.tmp")) and read_table(
        "t", tmp_path
    ).a.tolist() == [1]
