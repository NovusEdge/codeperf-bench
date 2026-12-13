import json
from pathlib import Path

import pandas as pd

from codeperf import layout
from codeperf.measure import run as measure_run


def _tables():
    programs = pd.DataFrame(
        {"program_id": ["a", "b"], "lang": ["py", "cpp"], "path": ["programs/a.py", "programs/b.cpp"],
         "problem_id": ["p1", "p1"]}
    )
    inputs = pd.DataFrame(
        {"problem_id": ["p1"], "input_id": ["p1_0"], "path": ["inputs/p1/p1_0.in"],
         "expected_path": ["inputs/p1/p1_0.out"], "n_bytes": [3]}
    )
    pairs = pd.DataFrame({"pair_id": ["a_b"], "problem_id": ["p1"], "a": ["a"], "b": ["b"]})
    return programs, inputs, pairs


def test_prefix_and_runs_paths():
    assert layout.shard_prefix("pilot/shards/003") == "pilot"
    assert layout.shard_prefix("fresh/prepared/shards/000") == "fresh/prepared"
    assert layout.shard_prefix("shards/000") == ""
    assert layout.shard_prefix("s0") == ""
    assert layout.runs_path("pilot", "wall", "daytona", "003") == "pilot/runs/wall/003.parquet"
    assert layout.runs_path("pilot", "wall", "gh-replay", "003") == "pilot/runs/wall-replay/003.parquet"
    assert layout.runs_path("", "cachegrind", "gh", "003") == "runs/cachegrind/003.parquet"


def test_manifest_files_and_pull_patterns_cover_what_the_driver_reads(tmp_path):
    programs, inputs, pairs = _tables()
    out = tmp_path / "pilot"
    assert layout.write_shards(out, programs, inputs, pairs) == 1
    manifest = json.loads((out / "shards/000/manifest.json").read_text())
    assert layout.manifest_files("pilot", manifest) == [
        "pilot/programs/a.py", "pilot/programs/b.cpp", "pilot/inputs/p1/p1_0.in", "pilot/inputs/p1/p1_0.out",
    ]
    patterns = layout.pull_patterns("pilot/shards/000")
    assert patterns == ["pilot/shards/000/**", "pilot/programs/**", "pilot/inputs/**"]
    for f in layout.manifest_files("pilot", manifest):
        assert any(f.startswith(p.removesuffix("**")) for p in patterns)


def test_shard_driver_resolves_manifest_paths_against_the_prefix_folder(tmp_path, monkeypatch):
    programs, inputs, pairs = _tables()
    layout.write_shards(tmp_path / "pilot", programs, inputs, pairs)
    seen = {}

    def fake_run_shard(manifest, files_root, mode, ex, out, workers=4, machine="gh"):
        seen.update(manifest=Path(manifest), root=Path(files_root), machine=machine)
        Path(out).write_text("x")

    monkeypatch.setattr(measure_run, "HOME", tmp_path)
    monkeypatch.setattr(measure_run, "run_shard", fake_run_shard)
    measure_run.main(["--shard", "pilot/shards/000", "--mode", "wall", "--executor", "local",
                      "--out", str(tmp_path / "o"), "--machine", "daytona"])
    assert seen["manifest"] == tmp_path / "pilot/shards/000/manifest.json" and seen["manifest"].exists()
    assert seen["root"] == tmp_path / "pilot" and seen["machine"] == "daytona"
    assert (tmp_path / "o/000.parquet").exists()
