import argparse
import json
import subprocess
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

from codeperf.baselines import (
    SPEC_COLS,
    VISIBLE_COLS,
    faster_is_longer_rate,
    fit_feature_gbt,
    label_balance,
    majority_p,
    metadata_lr,
    shorter_is_faster,
    spec_meta,
)
from codeperf.infer.run import combine_orders
from codeperf.metrics import (
    accuracy,
    apply_temperature,
    auroc,
    bootstrap_by_group,
    brier,
    coverage_curve,
    ece,
    fit_temperature,
    paired_diff_by_group,
)
from codeperf.schema import HOME, load_thresholds, read_table

BUCKETS = ["1.2-2", "2-5", ">5"]
BIG_GAP = ["2-5", ">5"]
FEATURE_PREFIXES = ("a_", "b_", "d_")


@dataclass
class GateResult:
    """passed is None when the pilot cannot decide the gate."""

    name: str
    passed: bool | None
    value: float
    lo: float | None
    hi: float | None
    note: str


def _wilson(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    return k / n, float(ci.low), float(ci.high)


def _direction_b_faster(ratio) -> np.ndarray:
    return np.asarray(ratio, dtype=float) > 1


def gate1(candidates: pd.DataFrame, replay: pd.DataFrame, cfg: dict) -> list[GateResult]:
    """Direction agreement of instruction count and wall time, then of the cross-machine replay.

    candidates: pair_id, status, instr_ratio, wall_ratio for every candidate that passed
    correctness. replay: pair_id, wall_ratio from the replay machine. Ratios are A over B.
    """
    c = candidates.dropna(subset=["instr_ratio", "wall_ratio"])
    big = np.maximum(c.instr_ratio, 1 / c.instr_ratio) >= cfg["min_ratio"]
    c = c[big]
    agree = _direction_b_faster(c.instr_ratio) == _direction_b_faster(c.wall_ratio)
    k, n = int(agree.sum()), len(c)
    share, lo, hi = _wilson(k, n)
    first = GateResult(
        "gate1_direction", bool(share >= cfg["gate1_agree"]) if n else None, share, lo, hi,
        f"{k}/{n} candidates at {cfg['min_ratio']}x or more; threshold {cfg['gate1_agree']}",
    )

    kept = candidates[candidates.status == "kept"].set_index("pair_id")
    r = replay[replay.pair_id.isin(kept.index)]
    kept_dir = _direction_b_faster(kept.loc[r.pair_id, "instr_ratio"])
    k, n = int((kept_dir == _direction_b_faster(r.wall_ratio)).sum()), len(r)
    share, lo, hi = _wilson(k, n)
    second = GateResult(
        "gate1_replay", bool(share >= cfg["replay_agree"]) if n else None, share, lo, hi,
        f"{k}/{n} replayed kept pairs; threshold {cfg['replay_agree']}",
    )
    return [first, second]


def gate2(meta_visible: dict, balance: tuple, meta_spec: dict | None = None) -> GateResult:
    """Chance test on the metadata the models can see, plus the label balance.

    meta_visible is `metadata_lr` on VISIBLE_COLS (the gate). meta_spec, the four-feature
    variant, goes into the note and is never gated.
    """
    share, lo, hi = balance
    balanced = bool(lo <= 0.5 <= hi)
    note = (
        f"visible metadata {meta_visible['cols']}: accuracy {meta_visible['accuracy']:.3f} "
        f"[{meta_visible['accuracy_lo']:.3f}, {meta_visible['accuracy_hi']:.3f}], "
        f"A share {share:.3f} [{lo:.3f}, {hi:.3f}]"
    )
    if meta_spec is not None:
        note += (
            f"; four spec features (not gated): accuracy {meta_spec['accuracy']:.3f} "
            f"[{meta_spec['accuracy_lo']:.3f}, {meta_spec['accuracy_hi']:.3f}]"
        )
    return GateResult("gate2_leak", bool(meta_visible["at_chance"] and balanced),
                      meta_visible["accuracy"], meta_visible["accuracy_lo"],
                      meta_visible["accuracy_hi"], note)


def gate3_deferred(n_fresh_kept: int) -> GateResult:
    return GateResult(
        "gate3_contamination", None, float("nan"), None, None,
        f"Not decidable in the pilot: fresh pairs are scored in the full run "
        f"({n_fresh_kept} fresh pairs kept so far).",
    )


def _y(labels: pd.DataFrame) -> np.ndarray:
    return (labels["faster"] == "A").astype(int).to_numpy()


def _p_unparsed_wrong(y, p) -> np.ndarray:
    """Replace NaN with the opposite of the truth, so an unparsed answer counts as wrong."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    return np.where(np.isnan(p), 1 - y, p)


def _wide_preds(preds: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    wide = preds.pivot_table(index="pair_id", columns="model", values="p_a", aggfunc="first",
                             dropna=False)
    d = lab.set_index("pair_id").join(wide, how="left")
    d["y"] = _y(d)
    for m in wide.columns:
        d[m] = _p_unparsed_wrong(d["y"], d[m])
    return d


def gate4_provisional(preds: pd.DataFrame, gbt_p: pd.Series, labels: pd.DataFrame,
                      cfg: dict, n_boot: int = 2000) -> GateResult:
    """Best model minus the feature GBT on test pairs with a gap of 2x or more.

    preds: pair_id, model, p_a for the frozen template only. labels: pair_id, problem_id,
    faster, gap_bucket, split. gbt_p: P(A faster) indexed by pair_id. The best model is chosen
    on this same subset, which favours it slightly; the pilot gate is provisional for that
    reason.
    """
    lab = labels[(labels.split == "test") & labels.gap_bucket.isin(BIG_GAP)
                 & (labels.status == "kept")]
    d = _wide_preds(preds, lab)
    models = [m for m in d.columns if m in set(preds.model)]
    if d.empty or not models:
        return GateResult("gate4_provisional", None, float("nan"), None, None, "no scored pairs")
    d["gbt"] = gbt_p.reindex(d.index).fillna(0.5).to_numpy()
    d = d.reset_index()
    accs = {m: accuracy(d.y, d[m]) for m in models}
    best = max(accs, key=accs.get)
    est, lo, hi = paired_diff_by_group(d, best, "gbt", n=n_boot)
    margin = cfg["gate4_margin_points"] / 100
    passed = True if lo >= margin else False if hi < margin else None
    note = (f"best model {best} accuracy {accs[best]:.3f} vs feature GBT "
            f"{accuracy(d.y, d.gbt):.3f} on {len(d)} test pairs at 2x or more; "
            f"margin {margin:.2f}")
    return GateResult("gate4_provisional", passed, est, lo, hi, note)


def projection(timings: dict, n_pairs: int = 3000, models: list[str] | None = None,
               n_reasoning_pairs: int = 500) -> dict:
    """Full-run GPU-hours and prompt tokens per model, from the timing job.

    timings[model] = {"timing": {"pairs", "seconds", "prompt_tokens"}, "load_seconds": s,
    optional "reasoning_timing": same shape}. The timed seconds and tokens already cover both
    orders of each pair, so they scale by pairs only.
    """
    out: dict[str, dict] = {}
    for m in models if models is not None else sorted(timings):
        t = timings[m]["timing"]
        per_pair_s = t["seconds"] / t["pairs"]
        per_pair_tok = t["prompt_tokens"] / t["pairs"]
        row = {
            "hours": (timings[m].get("load_seconds", 0.0) + per_pair_s * n_pairs) / 3600,
            "prompt_tokens": per_pair_tok * n_pairs,
            "seconds_per_pair": per_pair_s,
        }
        r = timings[m].get("reasoning_timing")
        if r:
            row["reasoning_hours"] = r["seconds"] / r["pairs"] * n_reasoning_pairs / 3600
        out[m] = row
    out["total"] = {
        "hours": sum(v["hours"] + v.get("reasoning_hours", 0.0) for v in out.values()),
        "prompt_tokens": sum(v["prompt_tokens"] for v in out.values()),
    }
    return out


def gh_runs_table(jobs: list[dict]) -> pd.DataFrame:
    """One row per finished job from `gh run view RUN --json jobs` entries (started/completed)."""
    rows = []
    for j in jobs:
        if not j.get("completedAt") or j["completedAt"].startswith("0001"):
            continue
        start, end = (pd.Timestamp(j[k]) for k in ("startedAt", "completedAt"))
        rows.append({"job": j["name"], "minutes": (end - start).total_seconds() / 60})
    return pd.DataFrame(rows, columns=["job", "minutes"])


def measurement_cost(gh_runs: pd.DataFrame, daytona_ledger: Path, n_kept: int) -> dict:
    """Runner and sandbox minutes per kept pair.

    gh_runs needs a `minutes` column, one row per job (see `gh_runs_table`). The Daytona ledger
    is the JSON lines `remote.daytona.run_wall_shards` appends, one per sandbox with `hours`.
    """
    if n_kept <= 0:
        raise ValueError("n_kept must be positive")
    runner = float(gh_runs["minutes"].sum())
    lines = Path(daytona_ledger).read_text().splitlines()
    sandbox = 60 * float(sum(json.loads(line)["hours"] for line in lines if line.strip()))
    return {
        "runner_minutes": runner, "sandbox_minutes": sandbox, "n_kept": n_kept,
        "runner_minutes_per_pair": runner / n_kept,
        "sandbox_minutes_per_pair": sandbox / n_kept,
    }


def exit_checklist(*, labels: pd.DataFrame, gates: list[GateResult], tag: dict | None,
                   timings: dict | None, proj: dict | None, cost: dict | None,
                   fresh_labels: pd.DataFrame | None, fresh_source: str | None,
                   gbt_fitted: bool, cfg: dict, models: list[str] | None = None,
                   n_pairs: int = 300, n_tag: int = 100, n_fresh: int = 50,
                   n_timed: int = 20) -> list[tuple[str, bool, str]]:
    by_name = {g.name: g for g in gates}
    measured = int(labels["instr_ratio"].notna().sum())
    g1 = by_name.get("gate1_direction")
    g1_checked = g1 is not None and g1.passed is not None
    cost_ok = cost is not None and cost.get("n_kept", 0) > 0
    first = (
        f"{n_pairs} pairs measured; gate 1 checked; cost per pair recorded",
        measured >= n_pairs and g1_checked and cost_ok,
        f"{measured} pairs measured; gate 1 {'checked' if g1_checked else 'not checked'}"
        + (f"; {cost['runner_minutes_per_pair']:.2f} runner and "
           f"{cost['sandbox_minutes_per_pair']:.2f} sandbox minutes per kept pair" if cost_ok
           else "; no cost ledger"),
    )

    if tag:
        second_ok = tag["n"] >= n_tag and tag["agreement"] >= cfg["tag_agree"]
        second_ev = f"{tag['n']} pairs, agreement {tag['agreement']:.2f}, kappa {tag['kappa']:.2f}"
    else:
        second_ok, second_ev = False, "no human check yet"
    second_name = f"Edit-type tags checked by a person on {n_tag} pairs (agreement at least {cfg['tag_agree']:.0%})"
    second = (second_name, second_ok, second_ev)

    g2 = by_name.get("gate2_leak")
    third_ev = (f"gate 2 {'passed' if g2 and g2.passed else 'not passed'}; "
                f"feature baseline {'fitted' if gbt_fitted else 'not fitted'}")
    third = ("Leak tests at chance; feature baseline fitted", bool(g2 and g2.passed) and gbt_fitted, third_ev)

    names = models if models is not None else sorted(timings or {})
    timed = [m for m in names if timings and m in timings
             and timings[m]["timing"]["pairs"] >= n_timed]
    fourth = (f"{n_timed} pairs timed per model; full run projected",
              bool(names) and len(timed) == len(names) and proj is not None,
              f"{len(timed)}/{len(names)} models timed"
              + (f"; projected {proj['total']['hours']:.1f} GPU-hours" if proj else "; no projection"))

    n_fresh_kept = 0 if fresh_labels is None else int((fresh_labels.status == "kept").sum())
    fifth = (f"Fresh-slice source chosen and {n_fresh} pairs measured",
             bool(fresh_source) and n_fresh_kept >= n_fresh,
             f"source: {fresh_source or 'not chosen'}; {n_fresh_kept} kept fresh pairs")
    return [first, second, third, fourth, fifth]


@dataclass
class PilotData:
    pairs: pd.DataFrame
    programs: pd.DataFrame
    labels: pd.DataFrame
    features: pd.DataFrame
    preds: pd.DataFrame
    replay: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["pair_id", "wall_ratio"]))
    raw: pd.DataFrame | None = None
    frozen: dict = field(default_factory=dict)
    timings: dict | None = None
    tag: dict | None = None
    tags: pd.DataFrame | None = None
    probe: pd.DataFrame | None = None
    gh_runs: pd.DataFrame | None = None
    daytona_ledger: Path | None = None
    fresh_labels: pd.DataFrame | None = None
    fresh_source: str | None = None


def _md(df: pd.DataFrame, digits: int = 3) -> str:
    if df.empty:
        return "(none)\n"
    cols = list(df.columns)
    rows = [[f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r]
            for r in df.itertuples(index=False)]
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def _ci(est, lo, hi) -> str:
    return f"{est:.3f} [{lo:.3f}, {hi:.3f}]"


def _with_ci(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Fold each `<col>_lo` and `<col>_hi` pair into its column as 'est [lo, hi]'."""
    out = df.copy()
    for c in cols:
        out[c] = [_ci(*r) for r in zip(df[c], df[f"{c}_lo"], df[f"{c}_hi"], strict=True)]
        out = out.drop(columns=[f"{c}_lo", f"{c}_hi"])
    return out


def _frozen_template(m: str, d: PilotData, lab: pd.DataFrame) -> tuple[str, dict[str, float]]:
    """Frozen template, plus dev AUROC per template (the spread shown in the report)."""
    p = d.preds[d.preds.model == m].merge(lab[["pair_id", "faster", "split"]], on="pair_id")
    dev = p[(p.split == "dev") & p.p_a.notna()]
    aurocs = {}
    for t, g in dev.groupby("template"):
        y = _y(g)
        if len(np.unique(y)) == 2:
            aurocs[t] = auroc(y, g.p_a)
    chosen = d.frozen.get(m) or (max(aurocs, key=aurocs.get) if aurocs else None)
    return chosen, aurocs


def _accuracy_ci(df: pd.DataFrame, n_boot: int) -> tuple[float, float, float]:
    """Accuracy with unparsed answers counted wrong, bootstrapped over problems (spec: CIs by problem)."""
    if df.empty:
        return float("nan"), float("nan"), float("nan")
    d = df.assign(p_wrong=_p_unparsed_wrong(df.y, df.p_a))
    est, lo, hi, _ = bootstrap_by_group(d, lambda g: accuracy(g.y, g.p_wrong), n=n_boot)
    return est, lo, hi


def _auroc_ci(df: pd.DataFrame, n_boot: int) -> tuple[float, float, float]:
    if len(np.unique(df.y)) < 2:
        return float("nan"), float("nan"), float("nan")
    est, lo, hi, _ = bootstrap_by_group(df, lambda g: auroc(g.y, g.p_a), n=n_boot)
    return est, lo, hi


def _model_report(m: str, d: PilotData, lab: pd.DataFrame,
                  n_boot: int = 2000) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    template, dev_aurocs = _frozen_template(m, d, lab)
    p = d.preds[(d.preds.model == m) & (d.preds.template == template)]
    scored = lab[lab.status == "kept"].merge(p[["pair_id", "p_a", "swap_ok"]], on="pair_id",
                                             how="left")
    scored["y"] = _y(scored)
    dev, test = scored[scored.split == "dev"], scored[scored.split == "test"]
    dev_ok, test_ok = dev[dev.p_a.notna()], test[test.p_a.notna()]
    has_two = len(np.unique(test_ok.y)) == 2 and len(test_ok) > 0
    temp = 1.0
    if len(np.unique(dev_ok.y)) == 2:
        temp = fit_temperature(dev_ok.y, dev_ok.p_a)
    p_cal = apply_temperature(test_ok.p_a, temp) if len(test_ok) else test_ok.p_a
    acc, acc_lo, acc_hi = _accuracy_ci(test, n_boot)
    auc, auc_lo, auc_hi = _auroc_ci(test_ok, n_boot) if has_two else (np.nan,) * 3
    summary = {
        "model": m, "template": template, "n_test": len(test),
        "accuracy": acc, "accuracy_lo": acc_lo, "accuracy_hi": acc_hi,
        "auroc": auc, "auroc_lo": auc_lo, "auroc_hi": auc_hi,
        "ece": ece(test_ok.y, test_ok.p_a) if len(test_ok) else np.nan,
        "ece_T": ece(test_ok.y, p_cal) if len(test_ok) else np.nan,
        "brier": brier(test_ok.y, test_ok.p_a) if len(test_ok) else np.nan,
        "brier_T": brier(test_ok.y, p_cal) if len(test_ok) else np.nan,
        "T": temp,
        "swap_consistency": float(test.swap_ok.fillna(False).astype(bool).mean()) if len(test) else np.nan,
        "parse_rate": float(test.p_a.notna().mean()) if len(test) else np.nan,
        "template_spread": (max(dev_aurocs.values()) - min(dev_aurocs.values())) if dev_aurocs else np.nan,
    }
    if d.raw is not None:
        r = d.raw[(d.raw.model == m) & (d.raw.template == template)]
        summary["parse_rate"] = float(r.parsed.astype(bool).mean()) if len(r) else np.nan
    rows = []
    for (bucket, lang), g in test.groupby(["gap_bucket", "lang"]):
        est, lo, hi = _accuracy_ci(g, n_boot)
        rows.append({"model": m, "bucket": bucket, "lang": lang, "n": len(g),
                     "accuracy": est, "accuracy_lo": lo, "accuracy_hi": hi})
    cov = coverage_curve(test_ok.y, test_ok.p_a) if len(test_ok) else pd.DataFrame()
    if len(cov):
        cov.insert(0, "model", m)
    return summary, pd.DataFrame(rows), cov


def analyse(d: PilotData, cfg: dict, n_boot: int = 2000) -> dict:
    lab = d.labels.merge(d.pairs[["pair_id", "problem_id", "lang", "kind", "split"]], on="pair_id")
    kept = lab[lab.status == "kept"]
    dev, test = kept[kept.split == "dev"], kept[kept.split == "test"]

    feat_cols = [c for c in d.features.columns if c.startswith(FEATURE_PREFIXES)]
    feats = d.features.set_index("pair_id")
    gbt = fit_feature_gbt(feats.loc[dev.pair_id, feat_cols], _y(dev))
    gbt_p = pd.Series(gbt.predict_p(feats.loc[test.pair_id, feat_cols]), index=test.pair_id.to_numpy())
    test_y = _y(test)
    baselines = {
        "majority": np.full(len(test), majority_p(_y(dev))),
        "shorter_is_faster": shorter_is_faster(
            feats.loc[test.pair_id, "a_n_tokens"], feats.loc[test.pair_id, "b_n_tokens"]),
        "feature_gbt": gbt_p.to_numpy(),
    }
    base_rows = []
    for name, p in baselines.items():
        row = {"baseline": name, "accuracy": accuracy(test_y, p)}
        for b in BUCKETS:
            sel = (test.gap_bucket == b).to_numpy()
            row[b] = accuracy(test_y[sel], p[sel]) if sel.any() else np.nan
        base_rows.append(row)

    meta = spec_meta(d.pairs[d.pairs.pair_id.isin(kept.pair_id)], d.programs)
    meta = meta.merge(kept[["pair_id", "faster"]], on="pair_id")
    meta_y = _y(meta)
    meta_visible = metadata_lr(meta, meta_y, meta.problem_id, VISIBLE_COLS, n_boot=n_boot)
    meta_spec = metadata_lr(meta, meta_y, meta.problem_id, SPEC_COLS, n_boot=n_boot)
    balance = label_balance(kept.faster)

    summaries, bucket_tables, coverage = [], [], []
    for m in sorted(d.preds.model.unique()):
        s, b, c = _model_report(m, d, lab, n_boot)
        summaries.append(s)
        bucket_tables.append(b)
        coverage.append(c)

    frozen_preds = d.preds.merge(
        pd.DataFrame({"model": [s["model"] for s in summaries],
                      "template": [s["template"] for s in summaries]}), on=["model", "template"])
    g4 = gate4_provisional(frozen_preds, gbt_p, lab, cfg, n_boot=n_boot)

    fresh_kept = 0 if d.fresh_labels is None else int((d.fresh_labels.status == "kept").sum())
    gates = gate1(lab, d.replay, cfg) + [gate2(meta_visible, balance, meta_spec),
                                         gate3_deferred(fresh_kept), g4]
    proj = cost = None
    if d.timings:
        proj = projection(d.timings, models=sorted(d.timings))
    if d.gh_runs is not None and d.daytona_ledger is not None and len(kept):
        cost = measurement_cost(d.gh_runs, d.daytona_ledger, len(kept))

    summary_df = pd.DataFrame(summaries)
    big = test[test.gap_bucket.isin(BIG_GAP)]
    stop_note = None
    if len(big) and len(summary_df):
        best = max(
            (accuracy(_y(big), _p_unparsed_wrong(
                _y(big), frozen_preds[frozen_preds.model == m].set_index("pair_id").p_a
                .reindex(big.pair_id).to_numpy()))
             for m in summary_df.model),
            default=float("nan"))
        gbt_big = accuracy(_y(big), gbt_p.reindex(big.pair_id).to_numpy())
        stop_note = {
            "best_model_acc_2x": best, "gbt_acc_2x": gbt_big,
            "within_stop_points": bool(best - gbt_big <= cfg["stop_points"] / 100),
            "below_stop_pct": bool(best < cfg["stop_pct"] / 100),
        }

    checklist = exit_checklist(
        labels=lab, gates=gates, tag=d.tag, timings=d.timings, proj=proj, cost=cost,
        fresh_labels=d.fresh_labels, fresh_source=d.fresh_source, gbt_fitted=True, cfg=cfg,
        models=sorted(d.timings) if d.timings else None)

    longer = d.features.merge(kept[["pair_id", "faster"]], on="pair_id")
    ll = kept.dropna(subset=["ll_miss_ratio", "instr_ratio"])
    mem_flip = ll[(ll.ll_miss_ratio > 1) != (ll.instr_ratio > 1)]
    return {
        "lab": lab, "kept": kept, "gates": gates, "checklist": checklist, "summary": summary_df,
        "buckets": pd.concat(bucket_tables, ignore_index=True),
        "coverage": pd.concat([c for c in coverage if len(c)], ignore_index=True)
        if any(len(c) for c in coverage) else pd.DataFrame(),
        "baselines": pd.DataFrame(base_rows), "meta_visible": meta_visible,
        "meta_spec": meta_spec, "balance": balance,
        "longer_rate": faster_is_longer_rate(longer) if len(longer) else float("nan"),
        "mem_flip": (len(mem_flip), len(ll)), "proj": proj, "cost": cost, "stop": stop_note,
    }


def render_report(d: PilotData, a: dict, cfg: dict) -> str:
    out = [f"# Codeperf stage 1 pilot report ({date.today().isoformat()})\n"]
    out.append("## Exit checklist\n")
    out += [f"- [{'x' if ok else ' '}] {name}: {ev}" for name, ok, ev in a["checklist"]]

    out.append("\n## Gates\n")
    for g in a["gates"]:
        verdict = {True: "PASS", False: "FAIL", None: "NOT DECIDED"}[g.passed]
        ci = "" if g.lo is None else f" [{g.lo:.3f}, {g.hi:.3f}]"
        out.append(f"- {g.name}: {verdict}, value {g.value:.3f}{ci}. {g.note}")
    out.append("\nGate 3 moves to the full run: the fresh pairs are measured here but scored there.")

    out.append("\n## Models (test split, kept pairs, frozen template)\n")
    out.append("Accuracy and AUROC carry 95% intervals from a bootstrap over problems.\n")
    out.append(_md(_with_ci(a["summary"], ["accuracy", "auroc"])))
    out.append("### Accuracy per gap bucket and language\n")
    out.append(_md(_with_ci(a["buckets"], ["accuracy"])))
    out.append("### Coverage\n")
    out.append(_md(a["coverage"]))

    out.append("## Baselines (test split, accuracy)\n")
    out.append(_md(a["baselines"]))
    mv, ms = a["meta_visible"], a["meta_spec"]
    out.append("### Metadata leak test\n")
    out.append(f"- Visible metadata {mv['cols']} (gated): accuracy "
               f"{_ci(mv['accuracy'], mv['accuracy_lo'], mv['accuracy_hi'])}, AUROC "
               f"{_ci(mv['auroc'], mv['auroc_lo'], mv['auroc_hi'])}, n {mv['n']}.")
    out.append(f"- Four spec features {ms['cols']} (reported, not gated): accuracy "
               f"{_ci(ms['accuracy'], ms['accuracy_lo'], ms['accuracy_hi'])}, AUROC "
               f"{_ci(ms['auroc'], ms['auroc_lo'], ms['auroc_hi'])}. User and problem ids enter as "
               f"hash codes, so this is a lower bound on what they could leak.")
    share, lo, hi = a["balance"]
    out.append(f"- Label balance: A faster in {_ci(share, lo, hi)} of kept pairs.")
    if a["stop"]:
        s = a["stop"]
        out.append(f"\nStop-rule inputs at 2x or more: best model {s['best_model_acc_2x']:.3f}, "
                   f"feature GBT {s['gbt_acc_2x']:.3f}; best within {cfg['stop_points']} points of "
                   f"the GBT: {s['within_stop_points']}; best under {cfg['stop_pct']}%: "
                   f"{s['below_stop_pct']}.")

    out.append("\n## Probe\n")
    out.append(_md(d.probe) if d.probe is not None else "No probe results yet.\n")

    out.append("## Edit types\n")
    if d.tags is not None:
        mix = d.tags.merge(d.pairs[["pair_id", "lang"]], on="pair_id")
        out.append(_md(pd.crosstab(mix.edit_type, mix.lang).reset_index()))
    else:
        out.append("No tags yet.\n")
    if d.tag:
        out.append(f"Human agreement: {d.tag['agreement']:.3f} (kappa {d.tag['kappa']:.3f}, "
                   f"n {d.tag['n']}).\n")

    out.append("## Natural rates\n")
    out.append(f"- Faster program is longer (in tokens, among pairs of unequal length): "
               f"{a['longer_rate']:.3f}")
    flips, n_ll = a["mem_flip"]
    out.append(f"- Memory-bound disagreements: {flips} of {n_ll} kept pairs have last-level "
               f"misses pointing the other way from instructions.")

    out.append("\n## Costs\n")
    out.append("\n".join(f"- {k}: {v:.3f}" if isinstance(v, float) else f"- {k}: {v}"
                          for k, v in a["cost"].items()) if a["cost"] else "No cost ledger yet.")

    out.append("\n## Projection (3000 pairs, both orders)\n")
    if a["proj"]:
        rows = [{"model": m, **v} for m, v in a["proj"].items()]
        out.append(_md(pd.DataFrame(rows)))
    else:
        out.append("No timings yet.\n")

    out.append("## Open questions the pilot answered\n")
    out.append(f"- Q2 (metadata leak): visible-metadata accuracy {mv['accuracy']:.3f}; "
               f"four-feature accuracy {ms['accuracy']:.3f}.")
    out.append(f"- Q5 (length quota): natural faster-is-longer rate {a['longer_rate']:.3f}.")
    gpt = a["summary"][a["summary"].model.str.contains("gpt-oss", case=False)] \
        if len(a["summary"]) else a["summary"]
    for r in gpt.itertuples():
        out.append(f"- Q6 (GPT-OSS answer prefix): {r.model} parse rate {r.parse_rate:.3f}.")
    return "\n".join(out) + "\n"


def toy_pilot(seed: int = 0) -> PilotData:
    """Synthetic tables with the real column layout, for tests and `--toy`."""
    rng = np.random.default_rng(seed)
    n_problems, per = 40, 4
    pairs, programs, labs, feats = [], [], [], []
    for p in range(n_problems):
        lang = "cpp" if p % 2 else "py"
        split = "dev" if p < 12 else "test"
        for k in range(per):
            pid = f"p{p}-{k}"
            a_loops, b_loops = rng.integers(1, 6, size=2)
            ratio = float(np.exp(rng.normal(0, 1.2)) * 1.0) * (1.3 ** (b_loops - a_loops) if a_loops != b_loops else 1)
            ratio = ratio if abs(np.log(ratio)) > np.log(1.25) else 1.5
            wall = ratio * (1.0 if rng.random() > 0.05 else 0.4)
            bucket = "1.2-2" if max(ratio, 1 / ratio) < 2 else "2-5" if max(ratio, 1 / ratio) < 5 else ">5"
            pairs.append({"pair_id": pid, "problem_id": f"prob{p}", "lang": lang,
                          "kind": "same_user" if k % 2 else "diff_user",
                          "a": f"{pid}-a", "b": f"{pid}-b", "split": split})
            for side, loops in (("a", a_loops), ("b", b_loops)):
                programs.append({"program_id": f"{pid}-{side}", "n_bytes": int(200 + 40 * loops + rng.integers(0, 80)),
                                 "n_lines": int(10 + 3 * loops), "submitted_at": int(rng.integers(1, 10**6)),
                                 "user_hash": f"u{rng.integers(0, 50)}"})
            labs.append({"pair_id": pid, "status": "kept", "reason": "", "instr_ratio": ratio,
                         "wall_ratio": wall, "wall_lo": wall * 0.9, "wall_hi": wall * 1.1,
                         "faster": "B" if ratio > 1 else "A", "gap_bucket": bucket,
                         "ll_miss_ratio": float(np.exp(rng.normal(0, 0.3)))})
            f = {"pair_id": pid}
            for side, loops in (("a", a_loops), ("b", b_loops)):
                f[f"{side}_n_loops"] = float(loops)
                f[f"{side}_n_tokens"] = float(80 + 20 * loops + rng.integers(0, 40))
            f["d_n_loops"] = f["a_n_loops"] - f["b_n_loops"]
            f["d_n_tokens"] = f["a_n_tokens"] - f["b_n_tokens"]
            feats.append(f)
    pairs_df, labels_df = pd.DataFrame(pairs), pd.DataFrame(labs)
    labels_df.loc[0, ["status", "reason"]] = ["noisy", "direction_disagreement"]
    labels_df.loc[0, "wall_ratio"] = 1 / labels_df.loc[0, "instr_ratio"]

    pred_rows, raw_rows = [], []
    y_b = (labels_df.faster == "B").to_numpy()
    for model, skill in (("toy-small", 0.8), ("toy-gpt-oss", 1.6)):
        for template in ("ab", "digit", "native"):
            for i, pid in enumerate(labels_df.pair_id):
                z = skill * (-1 if y_b[i] else 1) * rng.normal(0.5, 1)
                p = float(1 / (1 + np.exp(-z)))
                parsed = bool(rng.random() > 0.02)
                if pairs_df.loc[i, "split"] == "test" and template != "ab":
                    continue
                pred_rows.append({"pair_id": pid, "model": model, "template": template,
                                  "p_a": p if parsed else np.nan, "swap_ok": parsed and rng.random() > 0.1})
                raw_rows.append({"pair_id": pid, "model": model, "template": template, "parsed": parsed})
    timings = {m: {"timing": {"pairs": 20, "seconds": 12.0 * s, "prompt_tokens": 60000},
                   "load_seconds": 90.0, "reasoning_timing": {"pairs": 20, "seconds": 400.0 * s, "prompt_tokens": 60000}}
               for m, s in (("toy-small", 1), ("toy-gpt-oss", 3))}
    replay = labels_df[["pair_id", "wall_ratio"]].head(15).copy()
    return PilotData(
        pairs=pairs_df, programs=pd.DataFrame(programs), labels=labels_df,
        features=pd.DataFrame(feats), preds=pd.DataFrame(pred_rows), replay=replay,
        raw=pd.DataFrame(raw_rows), frozen={"toy-small": "ab", "toy-gpt-oss": "ab"},
        timings=timings, tag={"n": 100, "agreement": 0.88, "kappa": 0.8},
        tags=pd.DataFrame({"pair_id": labels_df.pair_id[:30], "edit_type": ["algorithmic", "io_method", "constant_factor"] * 10}),
        probe=pd.DataFrame({"model": ["toy-small"], "layer": ["layer_0"], "accuracy": [0.6],
                            "acc_lo": [0.5], "acc_hi": [0.7], "auroc": [0.62], "ece": [0.05]}),
        fresh_labels=pd.DataFrame({"pair_id": [f"f{i}" for i in range(50)], "status": ["kept"] * 50}),
        fresh_source="open-model-written problems and variants",
    )


def _gate_timings(raw: dict | None) -> dict | None:
    """gpu_session's timings.json as `projection` reads it: models without a timing job are
    dropped and the download wall time becomes `load_seconds`."""
    if raw is None:
        return None
    out = {}
    for model, jobs in raw.items():
        if "timing" not in jobs:
            continue
        out[model] = {"timing": jobs["timing"], "load_seconds": jobs.get("download", {}).get("wall_s", 0.0)}
        if "reasoning_timing" in jobs:
            out[model]["reasoning_timing"] = jobs["reasoning_timing"]
    return out or None


def _session_tags(s1: Path) -> pd.DataFrame | None:
    files = sorted((s1 / "tags").glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else None


def load_pilot(root: Path) -> PilotData:
    """Read the pilot inputs from CODEPERF_HOME. Missing optional inputs stay None."""
    s1 = root / "results" / "s1"

    def optional_table(name):
        return read_table(name, root) if (root / f"{name}.parquet").exists() else None

    # gpu_session writes raw per-order rows as scores/<model>__<template>__<dev|test>.parquet.
    score_files = sorted(p for split in ("dev", "test") for p in (s1 / "scores").glob(f"*__{split}.parquet"))
    raw = pd.concat([pd.read_parquet(p) for p in score_files], ignore_index=True)
    preds = combine_orders(raw)

    def read_json(path: Path):
        return json.loads(path.read_text()) if path.exists() else None

    ledger = root / "ledgers" / "daytona.jsonl"
    gh = root / "ledgers" / "gh_runs.parquet"
    frozen = s1 / "frozen.yaml"
    replay = optional_table("replay")
    return PilotData(
        pairs=read_table("pairs", root), programs=read_table("programs", root),
        labels=read_table("labels", root), features=read_table("features", root),
        preds=preds, raw=raw,
        **({} if replay is None else {"replay": replay}),
        frozen={m: v["template"] for m, v in yaml.safe_load(frozen.read_text()).items()} if frozen.exists() else {},
        timings=_gate_timings(read_json(s1 / "timings.json")), tag=read_json(root / "tagcheck" / "agreement.json"),
        tags=optional_table("tags") if (root / "tags.parquet").exists() else _session_tags(s1),
        probe=pd.read_parquet(s1 / "probe.parquet") if (s1 / "probe.parquet").exists() else None,
        gh_runs=pd.read_parquet(gh) if gh.exists() else None,
        daytona_ledger=ledger if ledger.exists() else None,
        fresh_labels=optional_table("labels_fresh"),
        fresh_source=(s1 / "fresh_source.txt").read_text().strip() if (s1 / "fresh_source.txt").exists() else None,
    )


def preflight(meta: pd.DataFrame, max_tokens: int = 12000) -> tuple[str, bool]:
    """Laptop check of `bundle_meta.parquet` (no sources) before the paid GPU session.

    Prints rows per split and language, the longest prompt and the number of prompts over the
    limit per model (infer.run skips those and counts them). Fails when a split or a language
    is empty in either split, because dev picks the template and test scores it.
    """
    lines = ["rows per split and language"]
    counts = meta.groupby(["split", "lang"]).size()
    missing = [(s, lang) for s in ("dev", "test") for lang in ("cpp", "py")
               if counts.get((s, lang), 0) == 0]
    for (split, lang), n in counts.items():
        lines.append(f"  {split} {lang}: {n}")
    for split, lang in missing:
        lines.append(f"  MISSING: no {lang} rows in {split}")
    tok_cols = sorted(c for c in meta.columns if c.startswith("tok_"))
    if not tok_cols:
        lines.append("  MISSING: no tok_<model> columns")
    lines.append(f"tokens per model (limit {max_tokens})")
    for c in tok_cols:
        over = int((meta[c] > max_tokens).sum())
        lines.append(f"  {c.removeprefix('tok_')}: max {int(meta[c].max())}, skipped {over}")
    return "\n".join(lines), not missing and bool(tok_cols)


def _write_gh_ledger(repo: str, workflows: list[str], root: Path) -> None:
    def gh(*args: str):
        out = subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout
        return json.loads(out)

    jobs = []
    for wf in workflows:
        for run in gh("run", "list", "-R", repo, "-w", wf, "-L", "500", "--json", "databaseId"):
            jobs += gh("run", "view", str(run["databaseId"]), "-R", repo, "--json", "jobs")["jobs"]
    out = root / "ledgers" / "gh_runs.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    gh_runs_table(jobs).to_parquet(out, index=False)
    print(f"wrote {out.name}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="codeperf.gates")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--out", type=Path, help="report path; default CODEPERF_HOME/reports/pilot-DATE.md")
    p.add_argument("--root", type=Path, default=HOME)
    p.add_argument("--toy", action="store_true", help="render from synthetic tables")
    p.add_argument("--n-boot", type=int, default=2000)
    g = sub.add_parser("gh-ledger", help="write ledgers/gh_runs.parquet from finished GitHub Actions runs")
    g.add_argument("--repo", required=True)
    g.add_argument("--workflow", action="append", help="default: measure.yml and fresh.yml")
    g.add_argument("--root", type=Path, default=HOME)
    f = sub.add_parser("preflight", help="check bundle_meta.parquet before the GPU session")
    f.add_argument("--bundle-meta", type=Path, default=HOME / "bundle_meta.parquet")
    f.add_argument("--max-tokens", type=int, default=12000)
    args = parser.parse_args(argv)
    if args.cmd == "preflight":
        text, ok = preflight(pd.read_parquet(args.bundle_meta), args.max_tokens)
        print(text)
        raise SystemExit(0 if ok else 1)
    if args.cmd == "gh-ledger":
        _write_gh_ledger(args.repo, args.workflow or ["measure.yml", "fresh.yml"], args.root)
        return

    cfg = load_thresholds()
    data = toy_pilot() if args.toy else load_pilot(args.root)
    report = render_report(data, analyse(data, cfg, n_boot=args.n_boot), cfg)
    out = args.out or args.root / "reports" / f"pilot-{date.today().isoformat()}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
