import json
from contextlib import contextmanager

import pandas as pd
import pytest
import yaml

from codeperf import gpu_session
from codeperf.gpu_session import (
    JOB_KINDS,
    dev_stats,
    freeze,
    infer_argv,
    job_key,
    load_models,
    main,
    project_hours,
    server_argv,
    validate,
)
from codeperf.schema import REPO

JOBS = REPO / "gpu/jobs_s1.yaml"


def test_dry_run_lists_jobs_in_order(capsys):
    main(JOBS, dry_run=True)
    out = capsys.readouterr().out
    assert out.index("smoke qwen4-35b-a3b") < out.index("score_test qwen3-0.6b") < out.index(
        "probe_extract"
    )
    assert "projected hours" in out


def test_projection_is_under_cap():
    cfg = yaml.safe_load(JOBS.read_text())
    assert project_hours(cfg, load_models()) < cfg["cap_hours"]


def test_jobs_file_is_valid_and_covers_every_model():
    cfg = yaml.safe_load(JOBS.read_text())
    models = load_models()
    validate(cfg, models)
    scored = {s["model"] for s in cfg["steps"] if "score_test" in s["jobs"]}
    assert scored == set(models)
    probed = {s["model"] for s in cfg["steps"] if s["jobs"] == ["probe_extract"]}
    assert probed == {n for n, m in models.items() if m["probe"]}
    kinds = {next(iter(j)) if isinstance(j, dict) else j for s in cfg["steps"] for j in s["jobs"]}
    assert kinds <= JOB_KINDS
    halves = [j["fresh_write"]["half"] for s in cfg["steps"] for j in s["jobs"]
              if isinstance(j, dict)]
    assert sorted(halves) == ["first", "second"]


def test_validate_rejects_native_with_answer_prefix():
    models = load_models()
    models["gpt-oss-20b"]["templates"] = ["ab", "native"]
    cfg = {"steps": [{"model": "gpt-oss-20b", "jobs": ["score_dev"]}]}
    with pytest.raises(ValueError, match="native"):
        validate(cfg, models)


def test_unknown_job_kind_rejected():
    cfg = {"steps": [{"model": "qwen3-4b", "jobs": ["score_everything"]}]}
    with pytest.raises(ValueError, match="unknown job kind"):
        validate(cfg, load_models())


def test_server_and_infer_argv():
    cfg = yaml.safe_load(JOBS.read_text())
    m = load_models()["gpt-oss-20b"]
    argv = server_argv(cfg, m)
    assert argv[:3] == ["docker", "run", "-d"] and "--gpus" in argv
    assert argv[argv.index("--model") + 1] == "/models/gpt-oss-20b"
    assert argv[argv.index("--served-model-name") + 1] == "gpt-oss-20b"
    assert argv[argv.index("--max-model-len") + 1] == "20480"
    a = infer_argv(cfg, m, "ab", "dev", REPO / "o.parquet", limit=5, workers=1)
    assert a[a.index("--answer-prefix") + 1] == "<|channel|>final<|message|>"
    assert a[a.index("--limit") + 1] == "5" and a[a.index("--workers") + 1] == "1"


def test_job_key_separates_fresh_halves():
    assert job_key("fresh_write", {"half": "first"}) != job_key("fresh_write", {"half": "second"})
    assert job_key("score_dev", {}) == "score_dev"


def _scores(template, pair_ps):
    rows = []
    for pid, (p_ab, p_ba) in pair_ps.items():
        for order, p in (("ab", p_ab), ("ba", p_ba)):
            rows.append({"pair_id": pid, "model": "m", "template": template, "order": order,
                         "p_first": p, "parsed": not pd.isna(p)})
    return pd.DataFrame(rows)


def test_dev_stats_counts_unparsed_as_wrong():
    y = pd.Series({"p0": 1, "p1": 0, "p2": 1, "p3": 0})
    good = {"p0": (0.9, 0.1), "p1": (0.1, 0.9), "p2": (0.8, 0.2), "p3": (0.2, 0.8)}
    assert dev_stats(_scores("ab", good), y)["accuracy"] == 1.0
    nan = float("nan")
    broken = good | {"p0": (nan, nan)}
    s = dev_stats(_scores("ab", broken), y)
    assert s["accuracy"] == 0.75 and s["parse_rate"] == 0.75


def test_freeze_picks_best_dev_auroc_and_appends(tmp_path):
    labels = pd.DataFrame({"pair_id": [f"p{i}" for i in range(6)], "status": "kept",
                           "faster": ["A", "B"] * 3})
    labels.to_parquet(tmp_path / "labels.parquet")
    cfg = {"results": str(tmp_path / "r"), "labels": str(tmp_path / "labels.parquet")}
    scores = tmp_path / "r" / "scores"
    scores.mkdir(parents=True)
    truth = {f"p{i}": i % 2 == 0 for i in range(6)}
    informative = {p: ((0.9, 0.1) if t else (0.1, 0.9)) for p, t in truth.items()}
    uninformative = {p: (0.5, 0.5) for p in truth}
    m = load_models()["gpt-oss-20b"]
    _scores("ab", uninformative).to_parquet(scores / "gpt-oss-20b__ab__dev.parquet")
    _scores("digit", informative).to_parquet(scores / "gpt-oss-20b__digit__dev.parquet")
    assert freeze(cfg, m) == {"template": "digit"}
    frozen = yaml.safe_load((tmp_path / "r" / "frozen.yaml").read_text())
    assert frozen["gpt-oss-20b"]["template"] == "digit"
    assert set(frozen["gpt-oss-20b"]["dev"]) == {"ab", "digit"}


def test_external_jobs_call_the_real_clis(tmp_path):
    from codeperf import probe, tag
    from codeperf.fresh import assemble
    from codeperf.gpu_session import external_argv

    cfg = yaml.safe_load(JOBS.read_text())
    models = load_models()
    parsers = {"tag": tag.build_parser(), "fresh_write": assemble.build_parser()}
    for step in cfg["steps"]:
        model = models[step["model"]]
        for job in step["jobs"]:
            kind, params = next(iter(job.items())) if isinstance(job, dict) else (job, {})
            if kind not in ("tag", "fresh_write", "probe_extract"):
                continue
            argv = external_argv(kind, cfg, model, params or {})
            assert argv[1] == "-m"
            args = argv[3:]
            if kind == "probe_extract":
                a = probe.build_parser().parse_args(args)
                assert a.cmd == "extract" and a.model.endswith(model["name"])
                assert a.answer_prefix == model["answer_prefix"]
            else:
                a = parsers[kind].parse_args(args)  # SystemExit on an unknown flag
                assert a.model == model["name"]
            assert argv[2] == {"tag": "codeperf.tag", "fresh_write": "codeperf.fresh.assemble",
                               "probe_extract": "codeperf.probe"}[kind]


def test_server_serves_processed_logprobs():
    cfg = yaml.safe_load(JOBS.read_text())
    for m in load_models().values():
        argv = server_argv(cfg, m)
        assert argv[argv.index("--logprobs-mode") + 1] == "processed_logprobs"


def _smoke_cfg(tmp_path, rows):
    out = tmp_path / "r" / "smoke" / "qwen3-0.6b.parquet"

    def fake_run(argv, check):
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"parsed": True, "p_first": rows}).to_parquet(out)

    return {"results": str(tmp_path / "r"), "views": "v", "models_dir": "/m"}, fake_run


def test_smoke_fails_when_probabilities_are_saturated(tmp_path, monkeypatch):
    model = load_models()["qwen3-0.6b"]
    cfg, fake_run = _smoke_cfg(tmp_path, [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.3, 0.8, 1.0, 0.0])
    monkeypatch.setattr(gpu_session.subprocess, "run", fake_run)
    with pytest.raises(SystemExit, match="exactly 0 or 1"):
        gpu_session.smoke(cfg, model)
    cfg, fake_run = _smoke_cfg(tmp_path, [0.2, 0.9, 0.7, 0.1, 0.35, 0.6, 0.3, 0.8, 0.95, 0.05])
    monkeypatch.setattr(gpu_session.subprocess, "run", fake_run)
    gpu_session.smoke(cfg, model)


def _session_jobs(tmp_path, steps, cap_hours, earlier_hours):
    res = tmp_path / "r"
    res.mkdir(exist_ok=True)
    (res / "timings.json").write_text(json.dumps({"_session": {"hours": earlier_hours}}))
    jobs = tmp_path / "jobs.yaml"
    jobs.write_text(yaml.safe_dump({
        "image": "img", "models_dir": "/m", "results": str(res), "views": "v", "labels": "l",
        "cap_hours": cap_hours, "smoke": "qwen3-0.6b", "steps": steps}))
    return jobs


@pytest.fixture
def fake_box(monkeypatch):
    ran, downloaded = [], []

    @contextmanager
    def server(cfg, model):
        yield

    monkeypatch.setattr(gpu_session, "download", lambda cfg, m: downloaded.append(m["name"]))
    monkeypatch.setattr(gpu_session, "vllm_server", server)
    monkeypatch.setattr(gpu_session, "smoke", lambda cfg, m: None)
    monkeypatch.setattr(gpu_session, "run_job", lambda cfg, m, k, p: ran.append((m["name"], k)) or {})
    return ran, downloaded


def test_cap_drops_probe_steps_first(tmp_path, fake_box):
    ran, downloaded = fake_box
    steps = [{"model": "qwen3-0.6b", "jobs": ["score_dev"]},
             {"model": "qwen3-4b", "jobs": ["probe_extract"]}]
    # 3.9 h used of 4.0: the score step (about 0.07 h) fits, the probe step (about 0.09 h) does not.
    main(_session_jobs(tmp_path, steps, 4.0, 3.92))
    assert ran == [("qwen3-0.6b", "score_dev")] and downloaded == ["qwen3-0.6b"]
    assert json.loads((tmp_path / "r" / "timings.json").read_text())["_session"]["hours"] >= 3.9


def test_cap_stops_before_a_scoring_step(tmp_path, fake_box):
    ran, downloaded = fake_box
    steps = [{"model": "qwen3-0.6b", "jobs": ["score_dev"]},
             {"model": "qwen3-4b", "jobs": ["score_dev"]}]
    main(_session_jobs(tmp_path, steps, 4.0, 3.99))
    assert ran == [] and downloaded == []


def test_session_hours_carry_across_reruns(tmp_path, fake_box):
    steps = [{"model": "qwen3-0.6b", "jobs": ["score_dev"]}]
    main(_session_jobs(tmp_path, steps, 4.0, 1.0))
    assert json.loads((tmp_path / "r" / "timings.json").read_text())["_session"]["hours"] >= 1.0
