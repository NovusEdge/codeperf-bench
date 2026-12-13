import json
import random
from pathlib import Path

from codeperf.measure.exec import ExecResult
from codeperf.measure.walltime import hyperfine_argv, measure_wall_pair, parse_hyperfine
from codeperf.schema import Pair, Program, TestInput

FIX = Path(__file__).parents[1] / "fixtures/toy"


def test_argv_pins_and_repeats():
    a = hyperfine_argv("./a", "./b", "in.txt", 3, "o.json")
    assert a[:3] == ["taskset", "-c", "3"] and "--warmup" in a and a[a.index("--runs") + 1] == "10"
    assert a[a.index("--input") + 1] == "in.txt" and a[a.index("--output") + 1] == "null"
    assert a[-2:] == ["./a", "./b"]


def test_parse_times():
    t = parse_hyperfine(FIX / "hyperfine.json")
    assert len(t) == 2 and len(t[0]) == 10


class FakeHyperfine:
    """Writes a hyperfine export where the first command is slower; records command order."""

    def __init__(self, rc=0):
        self.rc, self.seen = rc, []

    def run(self, argv, workdir, stdin, limits, cpu=None):
        if argv[0] == "taskset":
            self.seen.append(argv[-2:])
            out = workdir / argv[argv.index("--export-json") + 1]
            out.write_text(
                json.dumps({"results": [{"times": [0.02] * 10}, {"times": [0.01] * 10}]})
            )
        return ExecResult(self.rc, b"x", "", False, 0.0)


def _setup(tmp_path):
    for n in ("a", "b"):
        (tmp_path / f"{n}.py").write_text("pass\n")
    (tmp_path / "in.txt").write_text("1\n")
    progs = {
        n: Program(
            program_id=n, problem_id="p", lang="py", source="fresh", user_hash=None,
            submitted_at=None, judge_cpu_ms=None, path=f"{n}.py", n_bytes=5, n_lines=1,
        )
        for n in ("a", "b")
    }
    pair = Pair(pair_id="a-b", problem_id="p", lang="py", kind="fresh", a="a", b="b", split=None)
    inputs = [TestInput(problem_id="p", input_id="i0", path="in.txt", expected_path=None, n_bytes=2)]
    return pair, progs, inputs


def test_measure_pair_maps_times_back_whichever_runs_first(tmp_path):
    pair, progs, inputs = _setup(tmp_path)
    firsts = set()
    for seed in range(8):
        ex = FakeHyperfine()
        runs = measure_wall_pair(
            pair, progs, inputs, ex, 2, random.Random(seed), root=tmp_path, toolchain="tc"
        )
        by = {r.program_id: r for r in runs}
        first = "a" if "a.py" in ex.seen[0][0] else "b"
        firsts.add(first)
        assert by[first].wall_s == [0.02] * 10 and by[first].method == "wall"
        assert all(r.status == "ok" and r.toolchain == "tc" for r in runs)
    assert firsts == {"a", "b"}
    assert not list(tmp_path.glob(".hf-*"))


def test_hyperfine_failure_marks_both_programs(tmp_path):
    pair, progs, inputs = _setup(tmp_path)
    runs = measure_wall_pair(
        pair, progs, inputs, FakeHyperfine(rc=1), 2, random.Random(0), root=tmp_path,
        toolchain="tc",
    )
    assert {r.status for r in runs} == {"error"} and all(r.wall_s is None for r in runs)
