import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import bootstrap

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


def _weighted_ratio(a: dict[str, float], b: dict[str, float], w: dict[str, float]) -> float:
    return sum(w[i] * a[i] for i in w) / sum(w[i] * b[i] for i in w)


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
        num = sum(w[i] * np.median(samples[k], axis=-1) for k, i in enumerate(ids))
        den = sum(w[i] * np.median(samples[n + k], axis=-1) for k, i in enumerate(ids))
        return num / den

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


def label_pair(pair: Pair, runs_a: list[Run], runs_b: list[Run], w: dict[str, float], cfg: dict) -> PairLabel:
    for r in runs_a + runs_b:
        if r.status != "ok":
            return _dropped(pair, _DROP_REASON[r.status])

    cg_a, cg_b = _by_input(runs_a, "cachegrind"), _by_input(runs_b, "cachegrind")
    wall_a, wall_b = _by_input(runs_a, "wall"), _by_input(runs_b, "wall")
    if any(i not in d for d in (cg_a, cg_b, wall_a, wall_b) for i in w):
        return _dropped(pair, "missing_runs")

    instr_ratio = _weighted_ratio({i: cg_a[i].instr for i in w}, {i: cg_b[i].instr for i in w}, w)
    ll_b = sum(w[i] * cg_b[i].ll_miss for i in w)
    ll_ratio = sum(w[i] * cg_a[i].ll_miss for i in w) / ll_b if ll_b else None
    wall_ratio, lo, hi = wall_ratio_ci({i: wall_a[i].wall_s for i in w}, {i: wall_b[i].wall_s for i in w}, w)

    def label(status: str, reason: str) -> PairLabel:
        return PairLabel(
            pair_id=pair.pair_id, status=status, reason=reason, instr_ratio=instr_ratio, wall_ratio=wall_ratio,
            wall_lo=lo, wall_hi=hi, faster="B" if instr_ratio > 1 else "A",
            gap_bucket=gap_bucket(instr_ratio) if status == "kept" else None, ll_miss_ratio=ll_ratio,
        )

    if (instr_ratio > 1) != (wall_ratio > 1):
        return label("noisy", "direction_disagreement")
    if lo <= 1.0 <= hi:
        return label("noisy", "wall_interval_contains_one")
    if max(instr_ratio, 1 / instr_ratio) < cfg["min_ratio"]:
        return label("dropped", "small_gap")
    return label("kept", "")


def build(runs_dir: Path, inputs_file: Path, pairs_name: str, out: str, root: Path) -> Path:
    cfg = load_thresholds()
    runs = pd.concat([pd.read_parquet(p) for p in sorted(runs_dir.glob("*.parquet"))], ignore_index=True)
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
        labels.append(label_pair(pair, by_program.get(pair.a, []), by_program.get(pair.b, []), weights, cfg))
    df = pd.DataFrame([lab.model_dump() for lab in labels], columns=list(PairLabel.model_fields))
    return write_table(df, out, root)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="codeperf.labels")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--runs", type=Path, required=True, help="directory of Run parquet files")
    b.add_argument("--inputs", type=Path, required=True, help="TestInput parquet file")
    b.add_argument("--pairs", default="pairs", help="pairs table name under --root")
    b.add_argument("--out", default="labels", help="output table name under --root")
    b.add_argument("--root", type=Path, default=HOME)
    args = parser.parse_args(argv)
    path = build(args.runs, args.inputs, args.pairs, args.out, args.root)
    print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
