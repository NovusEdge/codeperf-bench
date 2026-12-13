import json

import pandas as pd
import pytest

from codeperf.labels import (
    gap_bucket,
    input_weights,
    label_pair,
    main,
    pick_replay_pairs,
    wall_ratio_ci,
    write_wall_manifests,
)
from codeperf.schema import Pair, Run, load_thresholds, read_table

CFG = load_thresholds()
P = Pair(pair_id="p", problem_id="x", lang="cpp", kind="diff_user", a="A", b="B", split="test")

def runs(pid, instr, wall, status="ok"):
    out = []
    for i, (n, ws) in enumerate(zip(instr, wall)):
        out.append(Run(program_id=pid, input_id=f"i{i}", method="cachegrind", machine="gh", status=status,
                       instr=n, d1_miss=0, ll_miss=1, wall_s=None, binary_sha256="s", toolchain="t"))
        out.append(Run(program_id=pid, input_id=f"i{i}", method="wall", machine="dt", status=status,
                       instr=None, d1_miss=None, ll_miss=None, wall_s=ws, binary_sha256="s", toolchain="t"))
    return out

W = {"i0": 0.25, "i1": 0.25, "i2": 0.5}

def test_weights_give_largest_half():
    assert input_weights({"i0": 10, "i1": 20, "i2": 900}) == W
    assert input_weights({"i0": 5}) == {"i0": 1.0}

def test_kept_pair_b_faster():
    a = runs("A", [300, 300, 3000], [[0.30] * 10] * 3)
    b = runs("B", [100, 100, 1000], [[0.10] * 10] * 3)
    lab = label_pair(P, a, b, W, CFG)
    assert lab.status == "kept" and lab.faster == "B" and lab.gap_bucket == "2-5"

def test_direction_disagreement_is_noisy():
    a = runs("A", [300, 300, 3000], [[0.10] * 10] * 3)
    b = runs("B", [100, 100, 1000], [[0.30] * 10] * 3)
    assert label_pair(P, a, b, W, CFG).status == "noisy"

def test_wrong_output_drops_before_noise():
    a = runs("A", [300, 300, 3000], [[0.1] * 10] * 3, status="wrong")
    b = runs("B", [100, 100, 1000], [[0.3] * 10] * 3)
    lab = label_pair(P, a, b, W, CFG)
    assert lab.status == "dropped" and lab.reason == "incorrect"

def test_small_gap_dropped():
    a = runs("A", [110, 110, 1100], [[0.11] * 10] * 3)
    b = runs("B", [100, 100, 1000], [[0.10] * 10] * 3)
    lab = label_pair(P, a, b, W, CFG)
    assert lab.status == "dropped" and lab.reason == "small_gap"

def test_ci_contains_one_when_samples_overlap():
    _r, lo, hi = wall_ratio_ci({"i0": [1.0, 1.2, 0.8] * 4}, {"i0": [1.1, 0.9, 1.0] * 4}, {"i0": 1.0})
    assert lo < 1.0 < hi

def test_buckets():
    assert gap_bucket(1.5) == "1.2-2" and gap_bucket(1 / 3) == "2-5" and gap_bucket(9) == ">5" and gap_bucket(1.1) is None

def test_build_cli_on_toy_run_table(tmp_path):
    rows = runs("A", [300, 300, 3000], [[0.30] * 10] * 3) + runs("B", [100, 100, 1000], [[0.10] * 10] * 3)
    (tmp_path / "runs").mkdir()
    pd.DataFrame([r.model_dump() for r in rows]).to_parquet(tmp_path / "runs" / "shard0.parquet")
    inputs = pd.DataFrame([
        {"problem_id": "x", "input_id": f"i{i}", "path": "-", "expected_path": None, "n_bytes": n}
        for i, n in enumerate([10, 20, 900])
    ])
    inputs.to_parquet(tmp_path / "inputs.parquet")
    pd.DataFrame([P.model_dump()]).to_parquet(tmp_path / "pairs.parquet")
    main(["build", "--runs", str(tmp_path / "runs"), "--inputs", str(tmp_path / "inputs.parquet"),
          "--out", "labels", "--root", str(tmp_path)])
    out = read_table("labels", tmp_path)
    assert out.loc[0, "status"] == "kept" and out.loc[0, "gap_bucket"] == "2-5"


def test_weighting_is_per_input_ratios_not_raw_counts():
    # S10: the largest input has 1000x the instructions but half the weight. Ratios are 3 on the
    # small inputs and 1.5 on the large one; weighted raw counts would answer about 1.5.
    a = runs("A", [300, 300, 1500000], [[0.3] * 10] * 3)
    b = runs("B", [100, 100, 1000000], [[0.1] * 10] * 3)
    lab = label_pair(P, a, b, W, CFG)
    assert lab.instr_ratio == pytest.approx(3**0.5 * 1.5**0.5)


def test_wall_ci_uses_the_same_geometric_weighting():
    ratio, lo, hi = wall_ratio_ci(
        {"i0": [3.0] * 10, "i1": [1.5] * 10}, {"i0": [1.0] * 10, "i1": [1.0] * 10}, {"i0": 0.5, "i1": 0.5}
    )
    assert ratio == pytest.approx((3 * 1.5) ** 0.5) and lo == pytest.approx(ratio) == pytest.approx(hi)


def test_binary_mismatch_between_cachegrind_and_wall_drops_the_pair():
    a = runs("A", [300, 300, 3000], [[0.30] * 10] * 3)
    b = runs("B", [100, 100, 1000], [[0.10] * 10] * 3)
    for r in a:
        if r.method == "wall":
            r.binary_sha256 = "other"
    lab = label_pair(P, a, b, W, CFG)
    assert lab.status == "dropped" and lab.reason == "toolchain_mismatch"


def test_toolchain_mismatch_drops_the_pair():
    a = runs("A", [300, 300, 3000], [[0.30] * 10] * 3)
    b = runs("B", [100, 100, 1000], [[0.10] * 10] * 3)
    for r in b:
        if r.method == "wall":
            r.toolchain = "other"
    assert label_pair(P, a, b, W, CFG).reason == "toolchain_mismatch"


def test_small_gap_without_wall_runs_is_small_gap_not_missing():
    a = [r for r in runs("A", [105, 105, 1050], [[0.1] * 10] * 3) if r.method == "cachegrind"]
    b = [r for r in runs("B", [100, 100, 1000], [[0.1] * 10] * 3) if r.method == "cachegrind"]
    lab = label_pair(P, a, b, W, CFG)
    assert lab.status == "dropped" and lab.reason == "small_gap" and lab.wall_ratio is None
    big = [r for r in runs("A", [300, 300, 3000], [[0.1] * 10] * 3) if r.method == "cachegrind"]
    assert label_pair(P, big, b, W, CFG).reason == "missing_runs"
    assert label_pair(P, big, b, W, CFG, instr_only=True).status == "kept"


def _store(tmp_path, wrong=()):
    """Two problems; q1 has a wrong program. Runs in runs/cachegrind, as the layout puts them."""
    progs = [("A", "x"), ("B", "x"), ("C", "x"), ("D", "q"), ("E", "q")]
    cg = {"A": [300, 300, 3000], "B": [100, 100, 1000], "C": [105, 105, 1050], "D": [300, 300, 3000],
          "E": [100, 100, 1000]}
    rows = []
    for pid, _ in progs:
        for r in runs(pid, cg[pid], [[0.1] * 10] * 3, status="wrong" if pid in wrong else "ok"):
            if r.method == "cachegrind":
                rows.append(r.model_dump())
                rows.append({**r.model_dump(), "method": "check"})
    (tmp_path / "runs" / "cachegrind").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(tmp_path / "runs" / "cachegrind" / "000.parquet")
    programs = pd.DataFrame([{"program_id": p, "lang": "cpp", "path": f"programs/{p}.cpp", "problem_id": q}
                             for p, q in progs])
    inputs = pd.DataFrame([
        {"problem_id": q, "input_id": f"i{i}", "path": f"inputs/{q}/i{i}.in", "expected_path": None, "n_bytes": n}
        for q in ("x", "q") for i, n in enumerate([10, 20, 900])
    ])
    def pair(a, b, q):
        return {**P.model_dump(), "pair_id": f"{a}_{b}", "problem_id": q, "a": a, "b": b, "split": None}
    pairs = pd.DataFrame([pair("A", "B", "x"), pair("A", "C", "x"), pair("C", "B", "x"), pair("D", "E", "q")])
    return programs, inputs, pairs


def test_wall_manifests_skip_wrong_programs_and_small_gaps(tmp_path):
    programs, inputs, pairs = _store(tmp_path, wrong=("D",))
    runs_df = pd.read_parquet(tmp_path / "runs" / "cachegrind" / "000.parquet")
    n = write_wall_manifests(tmp_path / "out", runs_df, programs, inputs, pairs, min_ratio=1.1)
    assert n == 1
    manifest = json.loads((tmp_path / "out/shards/w000/manifest.json").read_text())
    # A_B (3x) and C_B (1.05x -> under 1.1 is out); A_C is 2.86x. D_E: D is wrong.
    assert sorted(p["pair_id"] for p in manifest["pairs"]) == ["A_B", "A_C"]
    assert {p["program_id"] for p in manifest["programs"]} == {"A", "B", "C"}


def test_labels_build_takes_several_run_dirs_and_rejects_replay_dir_without_flag(tmp_path):
    _programs, inputs, pairs = _store(tmp_path)
    inputs.to_parquet(tmp_path / "inputs.parquet")
    pairs.to_parquet(tmp_path / "pairs.parquet")
    cg_dir = tmp_path / "runs" / "cachegrind"
    main(["build", "--runs", str(cg_dir), "--inputs", str(tmp_path / "inputs.parquet"), "--root", str(tmp_path),
          "--instr-only"])
    lab = read_table("labels", tmp_path).set_index("pair_id")
    assert lab.loc["A_B", "status"] == "kept" and lab.loc["C_B", "reason"] == "small_gap"
    (tmp_path / "runs" / "wall-replay").mkdir()
    with pytest.raises(ValueError, match="--replay"):
        main(["build", "--runs", str(cg_dir), str(tmp_path / "runs" / "wall-replay"), "--inputs",
              str(tmp_path / "inputs.parquet"), "--root", str(tmp_path)])


def test_replay_table_and_replay_manifests(tmp_path):
    programs, inputs, pairs = _store(tmp_path)
    inputs.to_parquet(tmp_path / "inputs.parquet")
    pairs.to_parquet(tmp_path / "pairs.parquet")
    programs.to_parquet(tmp_path / "programs.parquet")
    rp = tmp_path / "runs" / "wall-replay"
    rp.mkdir()
    wall = [r.model_dump() for pid, ins in (("A", [300, 300, 3000]), ("B", [100, 100, 1000]))
            for r in runs(pid, ins, [[0.3 if pid == "A" else 0.1] * 10] * 3) if r.method == "wall"]
    pd.DataFrame(wall).to_parquet(rp / "r000.parquet")
    main(["build", "--runs", str(tmp_path / "runs" / "cachegrind"), str(rp), "--inputs",
          str(tmp_path / "inputs.parquet"), "--root", str(tmp_path), "--replay", "--out", "replay"])
    replay = read_table("replay", tmp_path)
    assert list(replay.pair_id) == ["A_B"] and replay.wall_ratio[0] == pytest.approx(3.0)
    labels = pd.DataFrame({"pair_id": [f"p{i}" for i in range(20)], "status": ["kept"] * 20})
    assert len(pick_replay_pairs(labels, 0.1)) == 2 and pick_replay_pairs(labels, 0.1) == pick_replay_pairs(labels, 0.1)
    pd.DataFrame({"pair_id": ["A_B", "A_C"], "status": ["kept", "noisy"]}).to_parquet(tmp_path / "labels.parquet")
    main(["replay-manifests", "--inputs", str(tmp_path / "inputs.parquet"), "--root", str(tmp_path),
          "--out-dir", str(tmp_path / "out"), "--fraction", "1"])
    manifest = json.loads((tmp_path / "out/shards/r000/manifest.json").read_text())
    assert [p["pair_id"] for p in manifest["pairs"]] == ["A_B"]
