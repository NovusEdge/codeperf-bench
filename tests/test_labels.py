import pandas as pd

from codeperf.labels import gap_bucket, input_weights, label_pair, main, wall_ratio_ci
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
