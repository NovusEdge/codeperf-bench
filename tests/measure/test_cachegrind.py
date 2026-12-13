from pathlib import Path

from codeperf.measure.cachegrind import cachegrind_argv, parse_cachegrind

FIX = Path(__file__).parents[1] / "fixtures/toy"


def test_parse_summary_line():
    # Sample file hand-written in cachegrind's format: events header, then summary.
    r = parse_cachegrind(FIX / "cachegrind.out.sample")
    assert r == {"instr": 1000, "d1_miss": 30, "ll_miss": 7}


def test_argv_enables_cache_sim():
    a = cachegrind_argv(["./a.out"], "cg.out")
    assert (
        a[0] == "valgrind"
        and "--tool=cachegrind" in a
        and "--cache-sim=yes" in a
        and a[-1] == "./a.out"
    )


def test_env_prefix_wraps_valgrind():
    a = cachegrind_argv(["env", "PYTHONHASHSEED=0", "python3", "x.py"], "cg.out")
    assert a[:3] == ["env", "PYTHONHASHSEED=0", "valgrind"] and a[-2:] == ["python3", "x.py"]
