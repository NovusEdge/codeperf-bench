"""Verda box orchestrator for session S1: download, serve, run each model's jobs, stop.

Runs on the box (`bash gpu/session.sh gpu/jobs_s1.yaml`). Every job writes a resumable output, so a
rerun after a spot reclaim repeats only the jobs missing from `results/s1/timings.json`.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import yaml

from codeperf.schema import REPO

SERVER_JOBS = {
    "tag", "fresh_write", "score_dev", "freeze", "score_test", "timing", "reasoning_timing",
}
JOB_KINDS = SERVER_JOBS | {"probe_extract"}
ROLE_ORDER = ("small", "mid", "large")
BASE_URL = "http://localhost:8000/v1"
CONTAINER = "codeperf-vllm"
TIMING_PAIRS = 20
FRESH_HALVES = ("first", "second")
FRESH_PROBLEMS_PER_WRITER = 60
# Top-level timings.json entry with the box hours used so far; gates._gate_timings ignores it
# because it holds no `timing` job.
SESSION_KEY = "_session"

# Hours per job by model role, used only for the dry-run projection (not measured; Task 23
# replaces them with the real numbers). Missing role means the job costs the same for every role.
JOB_HOURS = {
    "score_dev": {"small": 0.03, "mid": 0.05, "large": 0.10},
    "score_test": {"small": 0.02, "mid": 0.03, "large": 0.06},
    "timing": {"small": 0.01, "mid": 0.01, "large": 0.01},
    "reasoning_timing": {"large": 0.10},
    "tag": {"large": 0.15},
    "fresh_write": {"large": 0.25},
    "probe_extract": {"small": 0.06},
    "freeze": {},
}
SERVER_START_HOURS = {"small": 0.03, "mid": 0.08, "large": 0.15}
DOWNLOAD_HOURS_TOTAL, DOWNLOAD_GB_TOTAL = 0.7, 191.0


def load_models(path: Path = REPO / "config/models.yaml") -> dict[str, dict]:
    raw = yaml.safe_load(path.read_text())
    return {m["name"]: raw["defaults"] | m for m in raw["models"]}


def _step_jobs(step: dict) -> list[tuple[str, dict]]:
    """Job entries are `kind` or `{kind: {params}}`."""
    jobs = []
    for j in step["jobs"]:
        kind, params = next(iter(j.items())) if isinstance(j, dict) else (j, {})
        if kind not in JOB_KINDS:
            raise ValueError(f"unknown job kind {kind!r} for {step['model']}")
        jobs.append((kind, params or {}))
    return jobs


def _out(cfg: dict) -> Path:
    return Path(cfg["results"])


def server_argv(cfg: dict, model: dict) -> list[str]:
    return [
        "docker", "run", "-d", "--name", CONTAINER, "--gpus", "all", "--ipc=host",
        "-p", "8000:8000", "-v", f"{cfg['models_dir']}:{cfg['models_dir']}",
        cfg["image"], "--model", f"{cfg['models_dir']}/{model['name']}",
        "--served-model-name", model["name"], *model["vllm_args"],
        # vLLM V1 reports logprobs from before the allowed_token_ids mask by default, so the
        # top 20 would not contain the answer options. The container exits if v0.35.0 rejects
        # the flag, which vllm_server turns into a startup failure.
        "--logprobs-mode", "processed_logprobs",
    ]


def infer_argv(cfg: dict, model: dict, template: str, split: str, out: Path, **extra) -> list[str]:
    argv = [
        sys.executable, "-m", "codeperf.infer.run", "--views", cfg["views"],
        "--base-url", BASE_URL, "--model", model["name"],
        "--tokenizer", f"{cfg['models_dir']}/{model['name']}", "--template", template,
        "--answer-prefix", model["answer_prefix"], "--out", str(out), "--split", split,
    ]
    for flag, value in extra.items():
        argv += [f"--{flag.replace('_', '-')}", str(value)]
    return argv


def external_argv(kind: str, cfg: dict, model: dict, params: dict) -> list[str]:
    """Commands of Tasks 13 to 15. tests/test_gpu_session.py parses each with the CLI's own parser."""
    name, path = model["name"], f"{cfg['models_dir']}/{model['name']}"
    res = _out(cfg)
    py = [sys.executable, "-m"]
    if kind == "tag":
        return [*py, "codeperf.tag", "--views", cfg["views"], "--base-url", BASE_URL,
                "--model", name, "--tokenizer", path, "--answer-prefix", model["answer_prefix"],
                "--out", str(res / "tags" / f"{name}.parquet")]
    if kind == "fresh_write":
        half = params["half"]
        return [*py, "codeperf.fresh.assemble", "--base-url", BASE_URL, "--model", name,
                "--n-problems", str(params.get("n_problems", FRESH_PROBLEMS_PER_WRITER)),
                "--seed", str(FRESH_HALVES.index(half)),
                "--out", str(res / "fresh" / f"{name}_{half}.jsonl")]
    return [*py, "codeperf.probe", "extract", "--model", path, "--views", cfg["views"],
            "--answer-prefix", model["answer_prefix"], "--out", str(res / "probe" / f"{name}.npz")]


def project_hours(cfg: dict, models: dict[str, dict]) -> float:
    hours = DOWNLOAD_HOURS_TOTAL * sum(m["size_gb"] for m in models.values()) / DOWNLOAD_GB_TOTAL
    for step in cfg["steps"]:
        role = models[step["model"]]["role"]
        jobs = _step_jobs(step)
        if any(k in SERVER_JOBS for k, _ in jobs):
            hours += SERVER_START_HOURS[role]
        hours += sum(JOB_HOURS[k].get(role, 0.0) for k, _ in jobs)
    return hours


def step_hours(model: dict, todo: list[tuple[str, dict]], downloaded: bool) -> float:
    """Projected hours of the jobs still to run for one step, on the same estimates as project_hours."""
    role = model["role"]
    hours = 0.0 if downloaded else DOWNLOAD_HOURS_TOTAL * model["size_gb"] / DOWNLOAD_GB_TOTAL
    if any(k in SERVER_JOBS for k, _ in todo):
        hours += SERVER_START_HOURS[role]
    return hours + sum(JOB_HOURS[k].get(role, 0.0) for k, _ in todo)


def validate(cfg: dict, models: dict[str, dict]) -> None:
    for step in cfg["steps"]:
        m = models[step["model"]]
        _step_jobs(step)
        if "native" in m["templates"] and m["answer_prefix"]:
            raise ValueError(
                f"{m['name']}: native prefill would land before answer_prefix {m['answer_prefix']!r}"
            )


def print_plan(cfg: dict, models: dict[str, dict]) -> None:
    print(f"smoke {cfg['smoke']}")
    for step in cfg["steps"]:
        for kind, params in _step_jobs(step):
            extra = f" {params}" if params else ""
            print(f"{kind} {step['model']}{extra}")
    hours = project_hours(cfg, models)
    over = "" if hours <= cfg["cap_hours"] else "  OVER CAP"
    print(f"projected hours {hours:.2f} (cap {cfg['cap_hours']:.1f}){over}")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def download(cfg: dict, model: dict) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        model["repo"], local_dir=f"{cfg['models_dir']}/{model['name']}",
        ignore_patterns=model["ignore"] or None,
    )


@contextmanager
def vllm_server(cfg: dict, model: dict, wait_s: float = 1800):
    subprocess.run(["docker", "rm", "-f", CONTAINER], check=False, capture_output=True)
    subprocess.run(server_argv(cfg, model), check=True)
    try:
        deadline = time.monotonic() + wait_s
        while True:
            state = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER],
                check=False, capture_output=True, text=True,
            ).stdout.strip()
            if state != "true":
                raise RuntimeError(f"vLLM container for {model['name']} exited; see its log")
            try:
                if httpx.get("http://localhost:8000/health", timeout=5).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(f"vLLM for {model['name']} not healthy after {wait_s}s")
            time.sleep(10)
        yield
    finally:
        log = _out(cfg) / "logs" / f"{model['name']}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("wb") as f:
            subprocess.run(["docker", "logs", CONTAINER], check=False, stdout=f,
                           stderr=subprocess.STDOUT)
        subprocess.run(["docker", "rm", "-f", CONTAINER], check=False, capture_output=True)


def _dev_labels(cfg: dict) -> pd.Series:
    labels = pd.read_parquet(cfg["labels"])
    if "status" in labels:
        labels = labels[labels.status == "kept"]
    return labels.set_index("pair_id")["faster"].eq("A").astype(int)


def dev_stats(scores: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Unparsed rows count as wrong: accuracy treats them as misses, AUROC scores them 0.5."""
    from codeperf.infer.run import combine_orders
    from codeperf.metrics import auroc

    comb = combine_orders(scores)
    comb = comb[comb.pair_id.isin(y.index)]
    truth = y.loc[comb.pair_id].to_numpy()
    p = comb.p_a.to_numpy()
    parsed = ~np.isnan(p)
    hit = np.zeros(len(p), dtype=bool)
    hit[parsed] = (p[parsed] > 0.5) == truth[parsed].astype(bool)
    return {
        "auroc": auroc(truth, np.where(parsed, p, 0.5)),
        "accuracy": float(hit.mean()),
        "parse_rate": float(parsed.mean()),
    }


def freeze(cfg: dict, model: dict) -> dict:
    y = _dev_labels(cfg)
    per_template = {}
    for t in model["templates"]:
        path = _out(cfg) / "scores" / f"{model['name']}__{t}__dev.parquet"
        per_template[t] = dev_stats(pd.read_parquet(path), y)
    best = max(per_template, key=lambda t: (per_template[t]["auroc"], per_template[t]["accuracy"]))
    frozen_path = _out(cfg) / "frozen.yaml"
    frozen = yaml.safe_load(frozen_path.read_text()) if frozen_path.exists() else {}
    frozen[model["name"]] = {"template": best, "dev": per_template}
    frozen_path.write_text(yaml.safe_dump(frozen, sort_keys=True))
    return {"template": best}


def frozen_template(cfg: dict, model: dict) -> str:
    return yaml.safe_load((_out(cfg) / "frozen.yaml").read_text())[model["name"]]["template"]


class _ChatKwargs:
    """Tokenizer proxy: build_prompt forces thinking off, reasoning_timing needs it on."""

    def __init__(self, tok, kwargs: dict):
        self._tok, self._kwargs = tok, kwargs

    def apply_chat_template(self, msgs, **kw):
        return self._tok.apply_chat_template(msgs, **(kw | self._kwargs))


def reasoning_timing(cfg: dict, model: dict) -> dict:
    """Free-text generation with reasoning on, 20 test pairs, batch 1. Tokens and seconds only."""
    from transformers import AutoTokenizer

    from codeperf.infer.prompts import PairView, build_prompt

    tok = AutoTokenizer.from_pretrained(f"{cfg['models_dir']}/{model['name']}")
    df = pd.read_parquet(cfg["views"])
    df = df[df["split"] == "test"].head(TIMING_PAIRS)
    fields = PairView.__dataclass_fields__
    rows = []
    for r in df.to_dict("records"):
        view = PairView(**{k: r[k] for k in fields})
        prompt = build_prompt(view, "ab", "ab", _ChatKwargs(tok, model["chat_kwargs"]), "")
        t0 = time.perf_counter()
        resp = httpx.post(
            f"{BASE_URL}/completions", timeout=1800,
            json={"model": model["name"], "prompt": prompt, "max_tokens": 8192, "temperature": 0},
        ).json()
        rows.append({
            "pair_id": view.pair_id, "seconds": time.perf_counter() - t0,
            "completion_tokens": resp["usage"]["completion_tokens"],
            "prompt_tokens": resp["usage"]["prompt_tokens"],
        })
    out = _out(cfg) / "reasoning" / f"{model['name']}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    return {
        "pairs": len(rows), "seconds": sum(r["seconds"] for r in rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "mean_tokens": statistics.fmean(r["completion_tokens"] for r in rows),
    }


def _latency(path: Path) -> dict:
    rows = pd.read_parquet(path)
    ms = rows.latency_ms.dropna()
    # pairs, seconds and prompt_tokens are the shape gates.projection reads. At workers=1 the
    # summed request latency is the serial generation time; rows hold both orders of each pair.
    return {
        "pairs": int(rows.pair_id.nunique()), "seconds": float(ms.sum() / 1000),
        "prompt_tokens": int(rows.prompt_tokens.sum()),
        "p50_ms": float(ms.quantile(0.5)), "p95_ms": float(ms.quantile(0.95)),
    }


def run_job(cfg: dict, model: dict, kind: str, params: dict) -> dict:
    res, name = _out(cfg), model["name"]
    scores = res / "scores"
    scores.mkdir(parents=True, exist_ok=True)
    if kind == "score_dev":
        for t in model["templates"]:
            subprocess.run(infer_argv(cfg, model, t, "dev", scores / f"{name}__{t}__dev.parquet"),
                           check=True)
    elif kind == "freeze":
        return freeze(cfg, model)
    elif kind == "score_test":
        t = frozen_template(cfg, model)
        subprocess.run(infer_argv(cfg, model, t, "test", scores / f"{name}__{t}__test.parquet"),
                       check=True)
    elif kind == "timing":
        t = frozen_template(cfg, model)
        out = scores / f"{name}__{t}__timing.parquet"
        out.unlink(missing_ok=True)
        subprocess.run(infer_argv(cfg, model, t, "test", out, limit=TIMING_PAIRS, workers=1),
                       check=True)
        return _latency(out)
    elif kind == "reasoning_timing":
        return reasoning_timing(cfg, model)
    else:
        argv = external_argv(kind, cfg, model, params)
        Path(argv[argv.index("--out") + 1]).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(argv, check=True)
    return {}


def smoke(cfg: dict, model: dict) -> None:
    """Five dev pairs, both orders. Any unparsed row, or all-0.5 output, stops the session."""
    out = _out(cfg) / "smoke" / f"{model['name']}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    subprocess.run(infer_argv(cfg, model, model["templates"][0], "dev", out, limit=5), check=True)
    rows = pd.read_parquet(out)
    if not rows.parsed.all():
        raise SystemExit(f"smoke failed: {int((~rows.parsed).sum())} unparsed rows for {model['name']}")
    if np.allclose(rows.p_first, 0.5):
        raise SystemExit(f"smoke failed: every probability is 0.5 for {model['name']}")
    saturated = float(((rows.p_first == 0.0) | (rows.p_first == 1.0)).mean())
    if saturated > 0.5:
        raise SystemExit(
            f"smoke failed: {saturated:.0%} of probabilities are exactly 0 or 1 for {model['name']}; "
            "the logprobs probably come from before the allowed_token_ids mask"
        )


def job_key(kind: str, params: dict) -> str:
    return f"{kind}:{params['half']}" if "half" in params else kind


def main(jobs: Path, dry_run: bool = False, smoke_only: bool = False) -> None:
    cfg = yaml.safe_load(Path(jobs).read_text())
    models = load_models()
    validate(cfg, models)
    if dry_run:
        print_plan(cfg, models)
        return
    timings_path = _out(cfg) / "timings.json"
    timings = _read_json(timings_path)

    # Hours of earlier runs of this session; a rerun after a spot reclaim keeps counting against
    # the cap. The partial job that a reclaim interrupts is lost from the count.
    earlier_hours = timings.get(SESSION_KEY, {}).get("hours", 0.0)
    started = time.monotonic()

    def used_hours() -> float:
        return earlier_hours + (time.monotonic() - started) / 3600

    def record(model: str, key: str, entry: dict) -> None:
        timings.setdefault(model, {})[key] = entry
        timings[SESSION_KEY] = {"hours": used_hours()}
        _write_json(timings_path, timings)

    def timed_job(model: dict, kind: str, params: dict) -> None:
        t0 = time.monotonic()
        extra = run_job(cfg, model, kind, params)
        record(model["name"], job_key(kind, params), {"wall_s": time.monotonic() - t0, **extra})

    for step in cfg["steps"]:
        model = models[step["model"]]
        name = model["name"]
        todo = [(k, p) for k, p in _step_jobs(step) if job_key(k, p) not in timings.get(name, {})]
        need_smoke = name == cfg["smoke"] and "smoke" not in timings.get(name, {})
        if not todo and not need_smoke:
            continue
        projected = step_hours(model, todo, downloaded="download" in timings.get(name, {}))
        if used_hours() + projected > cfg["cap_hours"]:
            probe_only = bool(todo) and all(k == "probe_extract" for k, _ in todo)
            if probe_only:
                print(f"cap: skipping probe_extract for {name} ({used_hours():.2f} h used, "
                      f"{projected:.2f} h projected, cap {cfg['cap_hours']:.1f} h)")
                continue
            print(f"cap: stopping before {name} ({used_hours():.2f} h used, "
                  f"{projected:.2f} h projected, cap {cfg['cap_hours']:.1f} h)")
            break
        t0 = time.monotonic()
        download(cfg, model)
        record(name, "download", {"wall_s": time.monotonic() - t0})
        server_jobs = [(k, p) for k, p in todo if k in SERVER_JOBS]
        if server_jobs or need_smoke:
            with vllm_server(cfg, model):
                if need_smoke:
                    smoke(cfg, model)
                    record(name, "smoke", {"passed": True})
                if smoke_only:
                    return
                for kind, params in server_jobs:
                    timed_job(model, kind, params)
        # probe_extract loads the model in transformers, so the vLLM container is already stopped.
        for kind, params in todo:
            if kind == "probe_extract":
                timed_job(model, kind, params)
        if smoke_only:
            return
    print(f"wall hours this run {(time.monotonic() - started) / 3600:.2f}; session {used_hours():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="run only the smoke check, then stop")
    a = ap.parse_args()
    main(a.jobs, dry_run=a.dry_run, smoke_only=a.smoke)
