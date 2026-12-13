import numpy as np
import pandas as pd

from codeperf.fresh.assemble import FreshProblem
from codeperf.fresh.inputs import fresh_pairs, make_inputs, novelty
from codeperf.measure.exec import Limits, LocalExecutor


def test_novelty_bounds():
    corpus = ["Given N integers, print their sum.", "Find the shortest path in a weighted graph."]
    assert novelty("Given N integers, print their sum.", corpus) > 0.99
    assert novelty("Count palindromic substrings after k rotations of a ring.", corpus) < 0.3


def test_fresh_pairs_capped_and_within_problem():
    progs = pd.DataFrame({"program_id": [f"v{i}" for i in range(12)], "problem_id": ["f1"] * 8 + ["f2"] * 4,
                          "lang": ["py"] * 12})
    p = fresh_pairs(progs, max_per_problem=10, rng=np.random.default_rng(0))
    assert (p.groupby("problem_id").size() <= 10).all() and set(p.kind) == {"fresh"}
    lookup = progs.set_index("program_id").problem_id
    assert (p.a.map(lookup) == p.b.map(lookup)).all()
    assert set(p.split) <= {"dev", "test"} and (p.a != p.b).all()


def test_fresh_pairs_never_cross_language():
    progs = pd.DataFrame({"program_id": ["a", "b", "c"], "problem_id": ["f1"] * 3, "lang": ["py", "py", "cpp"]})
    p = fresh_pairs(progs, rng=np.random.default_rng(0))
    assert len(p) == 1 and set(p.lang) == {"py"}


def _problem(gen: str, ref: str = "print(input())\n") -> FreshProblem:
    return FreshProblem(problem_id="f1", title="t", statement="s", input_format="f", constraints="c",
                        generator_py=gen, reference_py=ref)


def test_make_inputs_runs_generator_then_reference(tmp_path):
    ex = LocalExecutor(require_isolation=False)
    ins = make_inputs(_problem("def gen(size, seed):\n    return f'{size + seed}\\n'\n"), ex,
                      sizes=(10, 1000), seed=3, workdir=tmp_path)
    assert [t.input_id for t in ins] == ["s10", "s1000"]
    assert (tmp_path / ins[1].path).read_text() == "1003\n"
    assert (tmp_path / ins[1].expected_path).read_text() == "1003\n"


def test_failing_or_hanging_generator_drops_the_problem(tmp_path):
    ex = LocalExecutor(require_isolation=False)
    assert make_inputs(_problem("def gen(size, seed):\n    raise ValueError\n"), ex, sizes=(10,),
                       workdir=tmp_path) == []
    hang = _problem("def gen(size, seed):\n    while True:\n        pass\n")
    assert make_inputs(hang, ex, sizes=(10,), workdir=tmp_path, gen_limits=Limits(timeout_s=1)) == []


def test_failing_reference_drops_the_problem(tmp_path):
    bad_ref = _problem("def gen(size, seed):\n    return '1\\n'\n", ref="raise SystemExit(1)\n")
    assert make_inputs(bad_ref, LocalExecutor(require_isolation=False), sizes=(10,), workdir=tmp_path) == []


def test_prepare_reads_select_statements_and_writes_shared_layout(tmp_path):
    import json

    from codeperf import layout
    from codeperf.fresh.assemble import parse_problem, parse_variants
    from codeperf.fresh.inputs import main

    good = {"title": "t", "statement": "Rotate a ring of lanterns by k steps and report the order.",
            "input_format": "f", "constraints": "c",
            "generator_py": "def gen(size, seed):\n    return f'{size}\\n'\n", "reference_py": "print(input())\n"}
    variants = parse_variants({"variants": [
        {"lang": "py", "intended_edit": "naive", "source": "print(input())\n"},
        {"lang": "py", "intended_edit": "io_method", "source": "import sys\nprint(sys.stdin.read().strip())\n"},
    ]}, "w001")
    row = {"slot": 0, "writer": "w", "problem_id": "w001", "status": "ok", "reason": "",
           "problem": parse_problem(good).model_dump(), "programs": [p.model_dump() for p in variants]}
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw/w.jsonl").write_text(json.dumps(row) + "\n")
    # Task 9's statements table has `text` and `input_desc`, not `statement`.
    pd.DataFrame({"problem_id": ["p1"], "text": ["Add two integers."], "input_desc": ["x"]}).to_parquet(
        tmp_path / "statements.parquet")
    out = tmp_path / "prepared"
    main(["prepare", "--fresh", str(tmp_path / "raw"), "--statements", str(tmp_path / "statements.parquet"),
          "--out", str(out), "--local"])
    manifest = json.loads((out / "shards/000/manifest.json").read_text())
    assert len(manifest["programs"]) == 2 and len(manifest["inputs"]) == 4
    for f in layout.manifest_files("", manifest):
        assert (out / f).exists(), f
    assert all(p["path"].startswith("programs/") for p in manifest["programs"])


def test_shards_subcommand_rewrites_manifests_with_the_pairs(tmp_path):
    import json

    from codeperf.fresh.inputs import main
    from codeperf.schema import Pair, write_table

    tables = tmp_path / "tables"
    programs = pd.DataFrame([{"program_id": p, "problem_id": "w001", "lang": "py", "path": f"programs/{p}.py"}
                             for p in ("f1", "f2")])
    inputs = pd.DataFrame([{"problem_id": "w001", "input_id": "w001_0", "path": "inputs/w001/0.in",
                            "expected_path": None, "n_bytes": 3}])
    pair = Pair(pair_id="f1__f2", problem_id="w001", lang="py", kind="fresh", a="f1", b="f2", split="dev")
    write_table(programs, "fresh_programs", tables)
    write_table(inputs, "fresh_inputs", tables)
    write_table(pd.DataFrame([pair.model_dump()]), "fresh_pairs", tables)
    main(["shards", "--root", str(tmp_path)])
    rows = json.loads((tmp_path / "shards/000/manifest.json").read_text())["pairs"]
    assert Pair(**rows[0]) == pair


def test_split_rule_is_the_select_modules():
    from codeperf.fresh import inputs
    from codeperf.select import split

    assert inputs.assign_split is split.assign_split
