import argparse
import ast
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from pydantic import BaseModel

from codeperf.fresh.prompts import (
    EDIT_KINDS,
    INGREDIENTS,
    PROBLEM_SCHEMA,
    PROBLEM_SYSTEM,
    VARIANT_SCHEMA,
    VARIANT_SYSTEM,
    problem_prompt,
    variant_prompt,
)
from codeperf.schema import Program

PROBLEM_FIELDS = tuple(PROBLEM_SCHEMA["required"])
EXT = {"cpp": "cpp", "py": "py"}


class FreshProblem(BaseModel):
    problem_id: str = ""
    title: str
    statement: str
    input_format: str
    constraints: str
    generator_py: str
    reference_py: str


class FreshProgram(Program):
    text: str
    intended_edit: str


def _stdlib_python(src: str) -> ast.Module | None:
    """Parsed module, or None when the source does not parse or imports outside the stdlib."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            roots = [(node.module or "").split(".")[0]] if node.level == 0 else []
        else:
            continue
        if any(r not in sys.stdlib_module_names for r in roots):
            return None
    return tree


def parse_problem(obj: dict) -> FreshProblem | None:
    if not isinstance(obj, dict):
        return None
    if not all(isinstance(obj.get(k), str) and obj[k].strip() for k in PROBLEM_FIELDS):
        return None
    generator = _stdlib_python(obj["generator_py"])
    if generator is None or _stdlib_python(obj["reference_py"]) is None:
        return None
    has_gen = any(isinstance(n, ast.FunctionDef) and n.name == "gen" for n in generator.body)
    if not has_gen:
        return None
    return FreshProblem(**{k: obj[k] for k in PROBLEM_FIELDS})


def parse_variants(obj: dict, problem_id: str) -> list[FreshProgram]:
    variants = obj.get("variants") if isinstance(obj, dict) else None
    if not isinstance(variants, list):
        return []
    programs = []
    for i, v in enumerate(variants):
        if not isinstance(v, dict):
            continue
        lang, edit, text = v.get("lang"), v.get("intended_edit"), v.get("source")
        if lang not in EXT or edit not in EDIT_KINDS or not isinstance(text, str) or not text.strip():
            continue
        if lang == "py" and _stdlib_python(text) is None:
            continue
        program_id = f"{problem_id}-{lang}{i}"
        programs.append(
            FreshProgram(
                program_id=program_id,
                problem_id=problem_id,
                lang=lang,
                source="fresh",
                user_hash=None,
                submitted_at=None,
                judge_cpu_ms=None,
                path=f"programs/{problem_id}/{program_id}.{EXT[lang]}",
                n_bytes=len(text.encode()),
                n_lines=text.count("\n") + (not text.endswith("\n")),
                text=text,
                intended_edit=edit,
            )
        )
    return programs


def chat_json(client: httpx.Client, base_url: str, model: str, system: str, user: str,
              schema: dict, seed: int) -> dict | None:
    """One schema-constrained chat completion; None on any transport, HTTP or JSON failure."""
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 1.0,
        "max_tokens": 12000,
        "seed": seed,
        # Qwen templates think by default, which would burn the token budget before the JSON.
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}},
    }
    try:
        resp = client.post(f"{base_url.rstrip('/')}/chat/completions", json=body)
        if resp.status_code != 200:
            return None
        out = json.loads(resp.json()["choices"][0]["message"]["content"])
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
        return None
    return out if isinstance(out, dict) else None


def _write_atomic(rows: list[dict], out: Path) -> None:
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(tmp, out)


def _write_slot(client, base_url, model, slug, slot, seed, attempts) -> dict:
    problem_id = f"{slug}{slot:03d}"
    row = {"slot": slot, "writer": model, "problem_id": problem_id, "status": "rejected",
           "reason": "no_valid_problem", "problem": None, "programs": []}
    rng = np.random.default_rng([seed, slot])
    for attempt in range(attempts):
        picked = list(rng.choice(INGREDIENTS, size=3, replace=False))
        s = int(rng.integers(2**31))
        problem = parse_problem(
            chat_json(client, base_url, model, PROBLEM_SYSTEM, problem_prompt(picked),
                      PROBLEM_SCHEMA, s) or {}
        )
        if problem is None:
            continue
        problem = problem.model_copy(update={"problem_id": problem_id})
        raw = chat_json(client, base_url, model, VARIANT_SYSTEM,
                        variant_prompt(problem.title, problem.statement, problem.input_format,
                                       problem.constraints), VARIANT_SCHEMA, s)
        programs = parse_variants(raw or {}, problem_id)
        by_lang = {lang: sum(p.lang == lang for p in programs) for lang in EXT}
        if max(by_lang.values()) < 2:
            row["reason"] = "too_few_variants"
            continue
        return row | {"status": "ok", "reason": "", "problem": problem.model_dump(),
                      "programs": [p.model_dump() for p in programs]}
    return row


def fresh_write_job(base_url: str, model: str, n_problems: int, out: Path, seed: int,
                    workers: int = 8, attempts: int = 2, client: httpx.Client | None = None) -> Path:
    """Write n_problems slots to out as JSON lines. A slot that failed `attempts` times is stored
    as `rejected`, so a rerun resumes without retrying it."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    done = {r["slot"] for r in rows}
    todo = [i for i in range(n_problems) if i not in done]
    if not todo:
        return out
    client = client or httpx.Client(timeout=1800.0)
    slug = re.sub(r"[^a-z0-9]", "", model.lower())[:6]
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(_write_slot, client, base_url, model, slug, i, seed, attempts)
                   for i in todo]
        try:
            for fut in futures:
                rows.append(fut.result())
                _write_atomic(rows, out)
        finally:
            for fut in futures:
                fut.cancel()
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="codeperf.fresh.assemble", description="Write fresh-slice problems")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible URL including /v1")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--n-problems", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True, help="JSON-lines file; rerunning resumes")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    fresh_write_job(a.base_url, a.model, a.n_problems, a.out, a.seed, workers=a.workers)


if __name__ == "__main__":
    main()
