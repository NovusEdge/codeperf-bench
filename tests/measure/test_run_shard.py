import json
import logging
from pathlib import Path

import pandas as pd

from codeperf.measure.exec import ExecResult
from codeperf.measure.run import run_shard

SECRET_SRC = "print(sum(map(int, input().split())))  # UNIQUE_SOURCE_MARKER\n"


class FakeEx:
    """Echoes '3' for every run and fakes a cachegrind file; never runs real code."""

    def __init__(self, die_after=None):
        self.calls, self.die_after = 0, die_after

    def run(self, argv, workdir, stdin, limits, cpu=None):
        self.calls += 1
        if self.die_after and self.calls > self.die_after:
            raise KeyboardInterrupt
        if "valgrind" in argv and "--version" not in argv:
            out = next(
                a.split("=", 1)[1]
                for a in argv
                if a.startswith("--cachegrind-out-file=")
            )
            Path(workdir, out).write_text(
                "events: Ir I1mr ILmr Dr D1mr DLmr Dw D1mw DLmw\n"
                "summary: 777 0 0 0 0 0 0 0 0\n"
            )
        return ExecResult(0, b"3\n", "", False, 0.01)


def shard(tmp):
    (tmp / "f").mkdir()
    for p in ("s1", "s2"):
        (tmp / "f" / f"{p}.py").write_text(SECRET_SRC)
    for i in ("i0", "i1"):
        (tmp / "f" / f"{i}.in").write_text("1 2\n")
        (tmp / "f" / f"{i}.out").write_text("3\n")
    m = {
        "programs": [
            {"program_id": p, "lang": "py", "path": f"{p}.py", "problem_id": "x"}
            for p in ("s1", "s2")
        ],
        "inputs": [
            {
                "problem_id": "x",
                "input_id": i,
                "path": f"{i}.in",
                "expected_path": f"{i}.out",
                "n_bytes": 4,
            }
            for i in ("i0", "i1")
        ],
    }
    (tmp / "m.json").write_text(json.dumps(m))
    return tmp / "m.json", tmp / "f"


def test_run_shard_resumes(tmp_path):
    m, root = shard(tmp_path)
    out = tmp_path / "runs.parquet"
    try:
        run_shard(m, root, "cachegrind", FakeEx(die_after=12), out, workers=1)
    except KeyboardInterrupt:
        pass
    assert out.exists()
    run_shard(m, root, "cachegrind", FakeEx(), out, workers=1)
    df = pd.read_parquet(out)
    assert not df.duplicated(["program_id", "input_id", "method"]).any()
    assert set(df[df.method == "cachegrind"].instr.dropna()) == {777}
    real = df[~df.program_id.str.startswith("__baseline")]
    assert len(real[real.method == "cachegrind"]) == 4
    assert (real[real.method == "check"].status == "ok").all()
    assert set(df[df.program_id.str.startswith("__baseline")].program_id) == {
        "__baseline_cpp__",
        "__baseline_py__",
    }


def test_wrong_output_gets_no_cachegrind(tmp_path):
    m, root = shard(tmp_path)
    (root / "i0.out").write_text("4\n")
    out = tmp_path / "runs.parquet"
    run_shard(m, root, "cachegrind", FakeEx(), out, workers=1)
    df = pd.read_parquet(out)
    df = df[~df.program_id.str.startswith("__baseline")]
    assert (df[(df.input_id == "i0") & (df.method == "check")].status == "wrong").all()
    assert not ((df.input_id == "i0") & (df.method == "cachegrind")).any()


def test_logs_carry_ids_only(tmp_path, caplog):
    m, root = shard(tmp_path)
    with caplog.at_level(logging.DEBUG):
        run_shard(m, root, "cachegrind", FakeEx(), tmp_path / "r.parquet", workers=1)
    assert (
        "UNIQUE_SOURCE_MARKER" not in caplog.text
        and "777" not in caplog.text
        and "s1" in caplog.text
    )


def test_wall_mode_calls_measure_wall_pair_and_resumes(tmp_path, monkeypatch):
    import sys
    import types

    from codeperf.schema import Run

    calls = []

    def fake_measure(pair, programs, inputs, ex, cpu, rng, **kw):
        calls.append((pair.pair_id, cpu))
        return [
            Run(
                program_id=pid,
                input_id=i.input_id,
                method="wall",
                machine=kw["machine"],
                status="ok",
                instr=None,
                d1_miss=None,
                ll_miss=None,
                wall_s=[0.1],
                binary_sha256=None,
                toolchain="t",
            )
            for pid in (pair.a, pair.b)
            for i in inputs
        ]

    monkeypatch.setitem(
        sys.modules,
        "codeperf.measure.walltime",
        types.SimpleNamespace(measure_wall_pair=fake_measure),
    )
    m, root = shard(tmp_path)
    doc = json.loads(m.read_text())
    doc["pairs"] = [
        {
            "pair_id": f"p{n}",
            "problem_id": "x",
            "lang": "py",
            "kind": "same_user",
            "a": "s1",
            "b": "s2",
            "split": None,
        }
        for n in range(4)
    ]
    m.write_text(json.dumps(doc))
    out = tmp_path / "w.parquet"
    run_shard(m, root, "wall", FakeEx(), out, machine="gh-replay")
    df = pd.read_parquet(out)
    assert set(df.machine) == {"gh-replay"}
    assert [c for _, c in calls] == [
        1
    ]  # later pairs reuse the same programs and inputs: already done
    run_shard(m, root, "wall", FakeEx(), out, machine="gh-replay")
    assert len(calls) == 1


def test_wall_on_github_is_always_the_replay_machine():
    from codeperf.measure.run import resolve_machine

    assert resolve_machine("wall", "docker", "gh") == "gh-replay"
    assert resolve_machine("wall", "docker", None) == "gh-replay"
    assert resolve_machine("cachegrind", "docker", "gh") == "gh"
    assert resolve_machine("cachegrind", "docker", None) == "gh"
    assert resolve_machine("wall", "local", None) == "daytona"
    import pytest

    with pytest.raises(ValueError):
        resolve_machine("wall", "local", "gh")


def test_pairs_limit_measures_only_the_first_pairs(tmp_path, monkeypatch):
    import sys
    import types

    seen = []
    monkeypatch.setitem(
        sys.modules, "codeperf.measure.walltime",
        types.SimpleNamespace(measure_wall_pair=lambda pair, *a, **k: seen.append(pair.pair_id) or []),
    )
    m, root = shard(tmp_path)
    doc = json.loads(m.read_text())
    doc["pairs"] = [
        {"pair_id": f"p{n}", "problem_id": "x", "lang": "py", "kind": "same_user", "a": "s1", "b": "s2", "split": None}
        for n in range(4)
    ]
    m.write_text(json.dumps(doc))
    run_shard(m, root, "wall", FakeEx(), tmp_path / "w.parquet", pairs_limit=2)
    assert seen == ["p0", "p1"]
