
import json

import pandas as pd
import pytest

from codeperf.gates import (
    GateResult,
    analyse,
    exit_checklist,
    gate1,
    gate2,
    gate3_deferred,
    gate4_provisional,
    gh_runs_table,
    main,
    measurement_cost,
    projection,
    render_report,
    toy_pilot,
)
from codeperf.schema import load_thresholds

CFG = load_thresholds()


def cands(n_agree, n_disagree):
    rows = [{"pair_id": f"a{i}", "status": "kept", "instr_ratio": 3.0, "wall_ratio": 2.5} for i in range(n_agree)]
    rows += [{"pair_id": f"d{i}", "status": "noisy", "instr_ratio": 3.0, "wall_ratio": 0.5} for i in range(n_disagree)]
    return pd.DataFrame(rows)


def test_gate1_thresholds():
    replay = pd.DataFrame({"pair_id": ["a0", "a1"], "wall_ratio": [2.0, 3.0]})
    ok = gate1(cands(96, 4), replay, CFG)
    bad = gate1(cands(90, 10), replay, CFG)
    assert ok[0].passed and not bad[0].passed and ok[1].passed


def test_gate1_replay_disagreement_and_small_gaps_ignored():
    c = pd.concat([cands(20, 0), pd.DataFrame([
        {"pair_id": "s", "status": "dropped", "instr_ratio": 1.05, "wall_ratio": 0.9}])])
    replay = pd.DataFrame({"pair_id": ["a0", "a1"], "wall_ratio": [0.5, 3.0]})
    first, second = gate1(c, replay, CFG)
    assert first.passed and first.value == 1.0
    assert second.passed is False and second.value == 0.5


def test_gate1_no_replay_is_undecided():
    _, second = gate1(cands(20, 0), pd.DataFrame({"pair_id": [], "wall_ratio": []}), CFG)
    assert second.passed is None


def meta(at_chance):
    return {"cols": ["d_bytes", "d_lines"], "accuracy": 0.5, "accuracy_lo": 0.45 if at_chance else 0.55,
            "accuracy_hi": 0.55 if at_chance else 0.65, "at_chance": at_chance}


def test_gate2_needs_chance_and_balance():
    assert gate2(meta(True), (0.5, 0.45, 0.55), meta(False)).passed
    assert not gate2(meta(False), (0.5, 0.45, 0.55)).passed
    assert not gate2(meta(True), (0.7, 0.62, 0.78)).passed
    assert "four spec features" in gate2(meta(True), (0.5, 0.45, 0.55), meta(False)).note


def test_gate3_is_deferred():
    assert gate3_deferred(50).passed is None


def test_gate4_margin_and_unparsed_counted_wrong():
    n = 120
    lab = pd.DataFrame({
        "pair_id": [f"p{i}" for i in range(n)], "problem_id": [f"q{i // 3}" for i in range(n)],
        "status": "kept", "split": "test", "gap_bucket": "2-5",
        "faster": ["A" if i % 2 else "B" for i in range(n)]})
    y = (lab.faster == "A").astype(float)
    preds = pd.DataFrame({"pair_id": lab.pair_id, "model": "m", "template": "ab", "p_a": y * 0.8 + 0.1})
    weak = pd.Series(0.5, index=lab.pair_id)
    res = gate4_provisional(preds, weak, lab, CFG, n_boot=200)
    assert res.passed is True and res.value > 0.4
    preds.loc[:, "p_a"] = float("nan")
    res = gate4_provisional(preds, weak, lab, CFG, n_boot=200)
    assert res.passed is False


def test_projection_scales_linearly():
    t = {"m": {"timing": {"pairs": 20, "seconds": 10.0, "prompt_tokens": 60000}, "load_seconds": 120}}
    p = projection(t, n_pairs=3000, models=["m"])
    # The timing job's seconds and tokens already cover both orders of each pair.
    assert abs(p["m"]["hours"] - (120 + 10.0 / 20 * 3000) / 3600) < 1e-9
    assert p["m"]["prompt_tokens"] == 60000 / 20 * 3000
    assert p["total"]["prompt_tokens"] == p["m"]["prompt_tokens"]


def test_measurement_cost_reads_what_the_daytona_launcher_writes(tmp_path):
    from codeperf.remote.daytona import _Budget

    ledger = tmp_path / "d.jsonl"
    budget = _Budget(ledger, cap_hours=10)
    for key in (0, 1):
        budget.start(key)
        budget._live[key] -= 3600 * (0.5 if key == 0 else 1.5)  # pretend the sandbox ran that long
        budget.finish(key, {"shard": f"s{key}", "toolchain_path": "script", "image": "img"})
    gh = gh_runs_table([
        {"name": "measure", "startedAt": "2026-12-13T10:00:00Z", "completedAt": "2026-12-13T10:10:00Z"},
        {"name": "measure", "startedAt": "2026-12-13T10:00:00Z", "completedAt": "2026-12-13T10:20:00Z"},
        {"name": "running", "startedAt": "2026-12-13T10:00:00Z", "completedAt": "0001-01-01T00:00:00Z"},
    ])
    c = measurement_cost(gh, ledger, 60)
    assert c["runner_minutes_per_pair"] == 0.5 and c["sandbox_minutes_per_pair"] == pytest.approx(2.0, abs=0.01)
    with pytest.raises(ValueError):
        measurement_cost(pd.DataFrame({"minutes": [1.0]}), ledger, 0)


def test_exit_checklist_reports_each_criterion():
    d = toy_pilot()
    lab = d.labels.assign(instr_ratio=d.labels.instr_ratio)
    gates = [GateResult("gate1_direction", True, 1.0, None, None, ""),
             GateResult("gate2_leak", True, 0.5, None, None, "")]
    cost = {"n_kept": 10, "runner_minutes_per_pair": 1.0, "sandbox_minutes_per_pair": 2.0}
    proj = projection(d.timings, models=sorted(d.timings))
    kw = {"labels": lab, "gates": gates, "tag": d.tag, "timings": d.timings, "proj": proj,
          "cost": cost, "fresh_labels": d.fresh_labels, "fresh_source": "x", "gbt_fitted": True,
          "cfg": CFG}
    rows = exit_checklist(**kw, n_pairs=100)
    assert len(rows) == 5 and [ok for _, ok, _ in rows] == [True] * 5
    assert not exit_checklist(**kw)[0][1]  # 160 toy pairs measured, 300 needed
    assert not exit_checklist(**{**kw, "tag": {"n": 100, "agreement": 0.8, "kappa": 0.7}})[1][1]
    assert not exit_checklist(**{**kw, "fresh_source": None})[4][1]


def test_analyse_runs_on_toy():
    d = toy_pilot()
    a = analyse(d, CFG, n_boot=100)
    assert set(a["summary"].model) == {"toy-small", "toy-gpt-oss"}
    assert {g.name for g in a["gates"]} >= {"gate1_direction", "gate3_contamination", "gate4_provisional"}
    assert a["summary"].parse_rate.between(0.8, 1).all()


def test_model_numbers_carry_bootstrap_intervals():
    d = toy_pilot()
    a = analyse(d, CFG, n_boot=100)
    s, b = a["summary"], a["buckets"]
    for col in ("accuracy", "auroc"):
        assert (s[f"{col}_lo"] <= s[col]).all() and (s[col] <= s[f"{col}_hi"]).all()
        assert (s[f"{col}_hi"] - s[f"{col}_lo"] > 0).all()
    assert ((b.accuracy_lo <= b.accuracy) & (b.accuracy <= b.accuracy_hi)).all()
    assert "[" in render_report(d, a, CFG).split("## Models")[1].split("### Accuracy per gap")[0]


def test_cli_toy_renders_report(tmp_path):
    out = tmp_path / "pilot.md"
    main(["pilot", "--toy", "--out", str(out), "--n-boot", "100"])
    text = out.read_text()
    for heading in ("Exit checklist", "Gates", "Baselines", "Probe", "Projection", "Open questions"):
        assert heading in text
    assert "NOT DECIDED" in text and "full run" in text


def test_load_pilot_reads_what_the_gpu_session_and_daytona_launcher_write(tmp_path):
    import yaml

    from codeperf.gates import load_pilot, render_report
    from codeperf.remote.daytona import _Budget
    from codeperf.schema import write_table

    toy = toy_pilot()
    for name in ("pairs", "programs", "labels", "features", "replay"):
        write_table(getattr(toy, name), name, tmp_path)
    s1 = tmp_path / "results" / "s1"
    (s1 / "scores").mkdir(parents=True)
    split_of = toy.pairs.set_index("pair_id").split
    for (model, template), g in toy.preds.groupby(["model", "template"]):
        for split in ("dev", "test"):
            part = g[g.pair_id.map(split_of) == split]
            rows = []
            for order, flip in (("ab", False), ("ba", True)):
                p_first = (1 - part.p_a if flip else part.p_a).where(part.p_a.notna())
                rows.append(pd.DataFrame({"pair_id": part.pair_id, "model": model, "template": template,
                                          "order": order, "p_first": p_first,
                                          "parsed": part.p_a.notna()}))
            if len(part):
                pd.concat(rows).to_parquet(s1 / "scores" / f"{model}__{template}__{split}.parquet")
    session_timing = {"wall_s": 30.0, "pairs": 20, "seconds": 12.0, "prompt_tokens": 60000,
                      "p50_ms": 5.0, "p95_ms": 9.0}
    timings = {m: {"download": {"wall_s": 90.0}, "score_dev": {"wall_s": 5.0}, "timing": session_timing,
                   "reasoning_timing": {**session_timing, "mean_tokens": 900.0}}
               for m in ("toy-small", "toy-gpt-oss")}
    timings["toy-untimed"] = {"download": {"wall_s": 1.0}}
    (s1 / "timings.json").write_text(json.dumps(timings))
    (s1 / "frozen.yaml").write_text(yaml.safe_dump(
        {m: {"template": "ab", "dev": {"ab": {"auroc": 0.7}}} for m in ("toy-small", "toy-gpt-oss")}))
    (s1 / "tags").mkdir()
    toy.tags.to_parquet(s1 / "tags" / "toy-small.parquet")
    budget = _Budget(tmp_path / "ledgers" / "daytona.jsonl", cap_hours=10)
    budget.start(0)
    budget.finish(0, {"shard": "s0"})
    (tmp_path / "ledgers").mkdir(exist_ok=True)
    gh_runs_table([{"name": "m", "startedAt": "2026-12-13T10:00:00Z", "completedAt": "2026-12-13T10:30:00Z"}]
                  ).to_parquet(tmp_path / "ledgers" / "gh_runs.parquet")

    data = load_pilot(tmp_path)
    assert data.frozen == {"toy-small": "ab", "toy-gpt-oss": "ab"}
    assert sorted(data.timings) == ["toy-gpt-oss", "toy-small"]
    assert data.timings["toy-small"]["load_seconds"] == 90.0
    assert len(data.tags) == len(toy.tags) and data.daytona_ledger is not None
    assert "Exit checklist" in render_report(data, analyse(data, CFG, n_boot=30), CFG)
