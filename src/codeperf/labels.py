import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import bootstrap

from codeperf.layout import write_shards
from codeperf.schema import (
    HOME,
    Pair,
    PairLabel,
    Run,
    load_thresholds,
    read_table,
    write_table,
)

_DROP_REASON = {"wrong": "incorrect", "timeout": "timeout", "error": "error", "compile_error": "error"}


def input_weights(input_bytes: dict[str, int], largest_share: float = 0.5) -> dict[str, float]:
    if len(input_bytes) == 1:
        return {next(iter(input_bytes)): 1.0}
    largest = max(input_bytes, key=lambda i: (input_bytes[i], i))
    rest_share = (1 - largest_share) / (len(input_bytes) - 1)
    return {i: largest_share if i == largest else rest_share for i in input_bytes}


def _weighted_ratio(a: dict[str, float], b: dict[str, float], w: dict[str, float], eps: float = 0.0) -> float:
    """Weighted geometric mean of the per-input ratios a/b.

    Decision 3 gives the largest input half of the label. Weighting raw counts would hand it
    nearly all of it, because counts grow with input size; per-input ratios are size-free.
    """
    return float(np.exp(sum(w[i] * np.log((a[i] + eps) / (b[i] + eps)) for i in w)))


def wall_ratio_ci(
    a: dict[str, list[float]],
    b: dict[str, list[float]],
    w: dict[str, float],
    n_resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    ids = list(w)
    ratio = _weighted_ratio({i: float(np.median(a[i])) for i in ids}, {i: float(np.median(b[i])) for i in ids}, w)

    def statistic(*samples):
        # scipy resamples along the last axis and passes one array per input; the leading
        # axes are bootstrap batches, so np.median(axis=-1) keeps them.
        n = len(ids)
        log_ratio = sum(
            w[i] * (np.log(np.median(samples[k], axis=-1)) - np.log(np.median(samples[n + k], axis=-1)))
            for k, i in enumerate(ids)
        )
        return np.exp(log_ratio)

    res = bootstrap(
        [np.asarray(a[i], dtype=float) for i in ids] + [np.asarray(b[i], dtype=float) for i in ids],
        statistic,
        n_resamples=n_resamples,
        paired=False,
        method="percentile",
        confidence_level=0.95,
        random_state=seed,
    )
    return ratio, float(res.confidence_interval.low), float(res.confidence_interval.high)


def gap_bucket(r: float) -> str | None:
    r = max(r, 1 / r)
    if r < load_thresholds()["min_ratio"]:
        return None
    for lo, hi in load_thresholds()["buckets"]:
        if r >= lo and (hi is None or r < hi):
            return f"{lo:g}-{hi:g}" if hi is not None else f">{lo:g}"
    return None


def _by_input(runs: list[Run], method: str) -> dict[str, Run]:
    return {r.input_id: r for r in runs if r.method == method}


def _dropped(pair: Pair, reason: str) -> PairLabel:
    return PairLabel(
        pair_id=pair.pair_id, status="dropped", reason=reason, instr_ratio=None, wall_ratio=None,
        wall_lo=None, wall_hi=None, faster=None, gap_bucket=None, ll_miss_ratio=None,
    )


def _same_build(runs_a: list[Run], runs_b: list[Run]) -> bool:
    """True when each program's cachegrind and wall runs used one binary, and one toolchain overall.

    The wall stage may build on another host (Daytona script path); a different compiler or
    binary would make the instruction count and the wall time describe different programs.
    """
    measured = [r for r in runs_a + runs_b if r.method in ("cachegrind", "wall")]
    if len({r.toolchain for r in measured}) > 1:
        return False
    for runs in (runs_a, runs_b):
        if len({r.binary_sha256 for r in runs if r.method in ("cachegrind", "wall") and r.binary_sha256}) > 1:
            return False
    return True


def label_pair(
    pair: Pair, runs_a: list[Run], runs_b: list[Run], w: dict[str, float], cfg: dict, instr_only: bool = False
) -> PairLabel:
    """Label one pair. A pair under min_ratio is `small_gap` whether or not it has wall runs, since
    the wall manifests leave those out. With instr_only the wall checks are skipped and a pair
    over min_ratio is kept on instruction counts alone (the Task 20 check)."""
    for r in runs_a + runs_b:
        if r.status != "ok":
            return _dropped(pair, _DROP_REASON[r.status])

    cg_a, cg_b = _by_input(runs_a, "cachegrind"), _by_input(runs_b, "cachegrind")
    wall_a, wall_b = _by_input(runs_a, "wall"), _by_input(runs_b, "wall")
    if any(i not in d for d in (cg_a, cg_b) for i in w):
        return _dropped(pair, "missing_runs")

    instr_ratio = _weighted_ratio({i: cg_a[i].instr for i in w}, {i: cg_b[i].instr for i in w}, w)
    ll_ratio = _weighted_ratio({i: cg_a[i].ll_miss for i in w}, {i: cg_b[i].ll_miss for i in w}, w, eps=1.0)
    faster = "B" if instr_ratio > 1 else "A"
    small_gap = max(instr_ratio, 1 / instr_ratio) < cfg["min_ratio"]
    has_wall = all(i in d for d in (wall_a, wall_b) for i in w)

    def label(status, reason, wall=(None, None, None)):
        return PairLabel(
            pair_id=pair.pair_id, status=status, reason=reason, instr_ratio=instr_ratio, wall_ratio=wall[0],
            wall_lo=wall[1], wall_hi=wall[2], faster=faster,
            gap_bucket=gap_bucket(instr_ratio) if status == "kept" else None, ll_miss_ratio=ll_ratio,
        )

    if instr_only or (small_gap and not has_wall):
        return label("dropped", "small_gap") if small_gap else label("kept", "")
    if not has_wall:
        return _dropped(pair, "missing_runs")
    if not _same_build(runs_a, runs_b):
        return _dropped(pair, "toolchain_mismatch")

    wall = wall_ratio_ci({i: wall_a[i].wall_s for i in w}, {i: wall_b[i].wall_s for i in w}, w)
    wall_ratio, lo, hi = wall
    if (instr_ratio > 1) != (wall_ratio > 1):
        return label("noisy", "direction_disagreement", wall)
    if lo <= 1.0 <= hi:
        return label("noisy", "wall_interval_contains_one", wall)
    if small_gap:
        return label("dropped", "small_gap", wall)
    return label("kept", "", wall)


def load_runs(dirs: list[Path], replay: bool = False) -> pd.DataFrame:
    """Concatenate the run files of each directory. The label step keys runs by (program, input,
    method), so primary wall runs and replay wall runs must never be loaded together."""
    for d in dirs:
        if d.name == "wall-replay" and not replay:
            raise ValueError(f"{d} holds replay runs; pass --replay to build the replay table")
        if d.name == "wall" and replay:
            raise ValueError(f"{d} holds primary wall runs; a replay table is built from wall-replay")
    files = [f for d in dirs for f in sorted(d.glob("*.parquet"))]
    if not files:
        raise FileNotFoundError(f"no run files in {[str(d) for d in dirs]}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def build(
    runs_dirs: list[Path],
    inputs_file: Path,
    pairs_name: str,
    out: str,
    root: Path,
    instr_only: bool = False,
    replay: bool = False,
) -> Path:
    """Label every pair in `pairs_name`. With replay, write only (pair_id, wall_ratio) for the
    pairs that have replay wall runs: the `replay` table gate 1 reads."""
    cfg = load_thresholds()
    runs = load_runs(runs_dirs, replay)
    inputs = pd.read_parquet(inputs_file)
    pairs = read_table(pairs_name, root)

    by_program: dict[str, list[Run]] = {}
    runs = runs.astype(object).where(runs.notna(), None)  # parquet nulls come back as NaN
    for rec in runs.to_dict("records"):
        rec["wall_s"] = None if rec["wall_s"] is None else list(rec["wall_s"])
        by_program.setdefault(rec["program_id"], []).append(Run(**rec))

    input_bytes = {p: dict(zip(g.input_id, g.n_bytes)) for p, g in inputs.groupby("problem_id")}
    labels = []
    for rec in pairs.to_dict("records"):
        pair = Pair(**rec)
        weights = input_weights(input_bytes[pair.problem_id])
        labels.append(
            label_pair(pair, by_program.get(pair.a, []), by_program.get(pair.b, []), weights, cfg, instr_only)
        )
    df = pd.DataFrame([lab.model_dump() for lab in labels], columns=list(PairLabel.model_fields))
    if replay:
        df = df[df.wall_ratio.notna()][["pair_id", "wall_ratio"]]
    return write_table(df, out, root)


def write_wall_manifests(
    out: Path,
    runs: pd.DataFrame,
    programs: pd.DataFrame,
    inputs: pd.DataFrame,
    pairs: pd.DataFrame,
    min_ratio: float = 1.1,
    name_prefix: str = "w",
) -> int:
    """Shard manifests for the wall stage: pairs whose programs are correct on every input and
    whose instruction ratio reaches min_ratio. Wrong, crashing and timing-out programs, and pairs
    below the gap, never cost sandbox time (the latter come out `small_gap` without wall runs).
    min_ratio sits under the label threshold so that a pair near it still gets wall time."""
    checked = runs[runs.method.isin(["check", "cachegrind"]) & ~runs.program_id.str.startswith("__")]
    all_ok = checked.groupby("program_id").status.agg(lambda s: bool((s == "ok").all()))
    input_bytes = {p: dict(zip(g.input_id, g.n_bytes)) for p, g in inputs.groupby("problem_id")}
    cg = runs[runs.method == "cachegrind"].set_index(["program_id", "input_id"]).instr
    keep = []
    for rec in pairs.to_dict("records"):
        if rec["problem_id"] not in input_bytes or not (all_ok.get(rec["a"], False) and all_ok.get(rec["b"], False)):
            continue
        weights = input_weights(input_bytes[rec["problem_id"]])
        if any((p, i) not in cg.index for p in (rec["a"], rec["b"]) for i in weights):
            continue
        ratio = _weighted_ratio({i: cg[rec["a"], i] for i in weights}, {i: cg[rec["b"], i] for i in weights}, weights)
        if max(ratio, 1 / ratio) >= min_ratio:
            keep.append(rec["pair_id"])
    kept = pairs[pairs.pair_id.isin(keep)]
    in_pairs = programs[programs.program_id.isin(set(kept.a) | set(kept.b))]
    return write_shards(out, in_pairs, inputs, kept, name_prefix) if len(kept) else 0


def pick_replay_pairs(labels: pd.DataFrame, fraction: float = 0.1, seed: int = 0) -> list[str]:
    """A seeded random fraction of the kept pairs, for the second-machine replay."""
    kept = sorted(labels[labels.status == "kept"].pair_id)
    n = max(1, round(len(kept) * fraction)) if kept else 0
    return sorted(np.random.default_rng(seed).choice(kept, size=n, replace=False)) if n else []


def _tables(args) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = args.root
    return read_table("programs", root), pd.read_parquet(args.inputs), read_table(args.pairs, root)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="codeperf.labels")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--runs", type=Path, nargs="+", required=True, help="run directories, e.g. runs/cachegrind runs/wall")
    b.add_argument("--inputs", type=Path, required=True, help="TestInput parquet file")
    b.add_argument("--pairs", default="pairs", help="pairs table name under --root")
    b.add_argument("--out", default="labels", help="output table name under --root")
    b.add_argument("--root", type=Path, default=HOME)
    b.add_argument("--instr-only", action="store_true", help="label from cachegrind alone, no wall runs needed")
    b.add_argument("--replay", action="store_true", help="wall ratios from runs/wall-replay; writes pair_id, wall_ratio")
    w = sub.add_parser("wall-manifests", help="manifests of the pairs worth timing, as shards w000...")
    w.add_argument("--runs", type=Path, nargs="+", required=True, help="cachegrind run directories")
    w.add_argument("--inputs", type=Path, required=True)
    w.add_argument("--pairs", default="pairs")
    w.add_argument("--root", type=Path, default=HOME, help="folder of the programs and pairs tables")
    w.add_argument("--out-dir", type=Path, required=True, help="prefix folder; shards land in <out-dir>/shards")
    w.add_argument("--min-ratio", type=float, default=1.1)
    r = sub.add_parser("replay-manifests", help="manifests of a seeded 10 percent of kept pairs, as shards r000...")
    r.add_argument("--labels", default="labels")
    r.add_argument("--inputs", type=Path, required=True)
    r.add_argument("--pairs", default="pairs")
    r.add_argument("--root", type=Path, default=HOME)
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--fraction", type=float, default=0.1)
    r.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.cmd == "build":
        path = build(args.runs, args.inputs, args.pairs, args.out, args.root, args.instr_only, args.replay)
        print(f"wrote {path.name}")
        return
    programs, inputs, pairs = _tables(args)
    if args.cmd == "wall-manifests":
        n = write_wall_manifests(args.out_dir, load_runs(args.runs), programs, inputs, pairs, args.min_ratio)
        print(f"wall shards: {n}")
        return
    chosen = pick_replay_pairs(read_table(args.labels, args.root), args.fraction, args.seed)
    kept = pairs[pairs.pair_id.isin(chosen)]
    n = 0
    if len(kept):
        n = write_shards(args.out_dir, programs[programs.program_id.isin(set(kept.a) | set(kept.b))], inputs, kept, "r")
    print(f"replay pairs: {len(kept)}, shards: {n}")


if __name__ == "__main__":
    main()
