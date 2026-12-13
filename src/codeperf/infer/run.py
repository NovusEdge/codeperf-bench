import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from codeperf.infer.client import Scorer
from codeperf.infer.prompts import OPTIONS, PairView, build_prompt, p_first

ORDERS = ("ab", "ba")
KEY = ["pair_id", "order"]


def _write_atomic(df: pd.DataFrame, out: Path) -> None:
    tmp = out.with_name(out.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out)


def _row(v, scorer, template, order, **kw) -> dict:
    base = {"pair_id": v.pair_id, "model": scorer.model, "template": template, "order": order,
            "p_first": np.nan, "parsed": False, "latency_ms": np.nan, "prompt_tokens": 0,
            "skipped": ""}
    return base | kw


def _score_one(v, scorer, template, order, prompt) -> dict:
    r = scorer.score(prompt, OPTIONS[template])
    pf = p_first(template, r.probs) if r.parsed else np.nan
    return _row(v, scorer, template, order, p_first=pf, parsed=r.parsed,
                latency_ms=r.latency_ms, prompt_tokens=r.prompt_tokens)


def run_job(views: list[PairView], scorer, template: str, tok, answer_prefix: str, out: Path,
            workers: int = 32, flush_every: int = 50, max_prompt_tokens: int = 12000) -> Path:
    out = Path(out)
    prior = pd.read_parquet(out) if out.exists() else None
    done = set(zip(prior.pair_id, prior.order)) if prior is not None else set()
    rows: list[dict] = []

    def flush():
        if not rows:
            return
        parts = ([prior] if prior is not None else []) + [pd.DataFrame(saved + rows)]
        _write_atomic(pd.concat(parts, ignore_index=True), out)
        saved.extend(rows)
        rows.clear()

    saved: list[dict] = []
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = []
    collected = 0
    try:
        for v in views:
            for order in ORDERS:
                if (v.pair_id, order) in done:
                    continue
                prompt = build_prompt(v, template, order, tok, answer_prefix)
                n_tokens = len(tok.encode(prompt, add_special_tokens=False))
                if n_tokens > max_prompt_tokens:
                    rows.append(_row(v, scorer, template, order, prompt_tokens=n_tokens,
                                     skipped="too_long"))
                    continue
                pending.append(pool.submit(_score_one, v, scorer, template, order, prompt))
        # Collected in submission order, so a crash loses only results after the first failure.
        for fut in pending:
            rows.append(fut.result())
            collected += 1
            if len(rows) >= flush_every:
                flush()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        for fut in pending[collected:]:
            if not fut.cancelled() and fut.exception() is None:
                rows.append(fut.result())
        flush()
    return out


def combine_orders(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df.parsed.astype(bool)]
    wide = ok.pivot_table(index=["pair_id", "model", "template"], columns="order",
                          values="p_first", aggfunc="mean")
    wide = wide.reindex(columns=list(ORDERS))
    keys = df[["pair_id", "model", "template"]].drop_duplicates().set_index(
        ["pair_id", "model", "template"])
    wide = keys.join(wide).reset_index()
    p_ab, p_ba = wide["ab"], 1 - wide["ba"]
    wide["p_a"] = (p_ab + p_ba) / 2
    wide["swap_ok"] = ((p_ab - 0.5) * (p_ba - 0.5) > 0).fillna(False)
    return wide[["pair_id", "model", "template", "p_a", "swap_ok"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--views", type=Path, required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--template", required=True, choices=sorted(OPTIONS))
    ap.add_argument("--answer-prefix", default="")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split")
    a = ap.parse_args()

    from transformers import AutoTokenizer  # box only; not a laptop dependency

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    df = pd.read_parquet(a.views)
    if a.split:
        df = df[df["split"] == a.split]
    if a.limit:
        df = df.head(a.limit)
    fields = PairView.__dataclass_fields__
    views = [PairView(**{k: r[k] for k in fields}) for r in df.to_dict("records")]
    run_job(views, Scorer(a.base_url, a.model, tok), a.template, tok, a.answer_prefix, a.out,
            workers=a.workers)


if __name__ == "__main__":
    main()
