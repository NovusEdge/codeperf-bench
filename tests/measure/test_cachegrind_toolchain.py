import json
import os
import shlex
import shutil
from pathlib import Path

import pandas as pd
import pytest

from codeperf.measure.cachegrind import cachegrind_argv, parse_cachegrind
from codeperf.measure.exec import DockerExecutor, Limits, compile_cpp, program_argv
from codeperf.measure.run import run_shard

FIX = Path(__file__).parents[1] / "fixtures/toy"
pytestmark = pytest.mark.toolchain


@pytest.fixture
def ex():
    return DockerExecutor(os.environ.get("CODEPERF_IMAGE", ""))


def _cachegrind(ex, tmp_path, lang):
    # The parser was only ever tested on a hand-written file; this feeds it real valgrind output.
    stdin = tmp_path / "in.txt"
    stdin.write_text("200\n")
    if lang == "cpp":
        ok, _ = compile_cpp(FIX / "loops.cpp", tmp_path / "a.out", ex)
        assert ok
        argv = program_argv("cpp", Path("a.out"))
    else:
        shutil.copyfile(FIX / "loops.py", tmp_path / "loops.py")
        argv = program_argv("py", Path("loops.py"))
    r = ex.run(cachegrind_argv(argv, "cg.out"), tmp_path, stdin, Limits(timeout_s=120))
    assert r.returncode == 0, r.stderr_tail
    return parse_cachegrind(tmp_path / "cg.out")


@pytest.mark.parametrize("lang", ["cpp", "py"])
def test_real_cachegrind_output_parses(ex, tmp_path, lang):
    counts = _cachegrind(ex, tmp_path, lang)
    assert counts["instr"] > 1_000
    assert counts["d1_miss"] >= 0 and counts["ll_miss"] >= 0
    assert counts["ll_miss"] <= counts["d1_miss"] + counts["instr"]


def test_python_costs_more_instructions_than_cpp(ex, tmp_path):
    cpp, py = tmp_path / "cpp", tmp_path / "py"
    cpp.mkdir()
    py.mkdir()
    assert _cachegrind(ex, py, "py")["instr"] > _cachegrind(ex, cpp, "cpp")["instr"]


def test_shard_driver_in_image(ex, tmp_path):
    root = tmp_path / "f"
    root.mkdir()
    shutil.copyfile(FIX / "sum.py", root / "s1.py")
    shutil.copyfile(FIX / "hello.cpp", root / "c1.cpp")
    (root / "i0.in").write_text("1 2\n")
    (root / "i0.out").write_text("3\n")
    (root / "h.in").write_text("")
    (root / "h.out").write_text("hello\n")
    manifest = {
        "programs": [
            {"program_id": "s1", "lang": "py", "path": "s1.py", "problem_id": "x"},
            {"program_id": "c1", "lang": "cpp", "path": "c1.cpp", "problem_id": "y"},
        ],
        "inputs": [
            {
                "problem_id": "x",
                "input_id": "i0",
                "path": "i0.in",
                "expected_path": "i0.out",
                "n_bytes": 4,
            },
            {
                "problem_id": "y",
                "input_id": "h",
                "path": "h.in",
                "expected_path": "h.out",
                "n_bytes": 0,
            },
        ],
    }
    (tmp_path / "m.json").write_text(json.dumps(manifest))
    out = run_shard(
        tmp_path / "m.json", root, "cachegrind", ex, tmp_path / "r.parquet", workers=2
    )
    df = pd.read_parquet(out)
    cg = df[df.method == "cachegrind"]
    assert set(cg.program_id) == {"s1", "c1", "__baseline_cpp__", "__baseline_py__"}
    assert (cg.status == "ok").all() and (cg.instr > 0).all()
    base = cg[cg.program_id == "__baseline_py__"].instr.iloc[0]
    assert cg[cg.program_id == "s1"].instr.iloc[0] >= base


def test_python_hash_seed_is_fixed(ex, tmp_path):
    (tmp_path / "h.py").write_text("print(hash('a'), hash('b'))\n")
    outs = {
        ex.run(program_argv("py", Path("h.py")), tmp_path, None, Limits(timeout_s=20)).stdout
        for _ in range(3)
    }
    assert len(outs) == 1


def test_hyperfine_flags_work_in_image(ex, tmp_path):
    # Task 8's hyperfine_argv flags were written from memory; run them against the real binary.
    (tmp_path / "in.txt").write_text("1 2\n")
    shutil.copyfile(FIX / "sum.py", tmp_path / "a.py")
    shutil.copyfile(FIX / "sum.py", tmp_path / "b.py")
    argv = [
        "hyperfine", "-N", "--warmup", "1", "--runs", "3", "--input", "in.txt",
        "--export-json", "o.json", "--output", "null",
        shlex.join(program_argv("py", Path("a.py"))), shlex.join(program_argv("py", Path("b.py"))),
    ]  # fmt: skip
    r = ex.run(argv, tmp_path, None, Limits(timeout_s=60))
    assert r.returncode == 0, r.stderr_tail
    results = json.loads((tmp_path / "o.json").read_text())["results"]
    assert [len(x["times"]) for x in results] == [3, 3]
