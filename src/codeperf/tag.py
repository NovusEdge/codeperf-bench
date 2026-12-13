import argparse
import hashlib
import html
import json
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from difflib import unified_diff
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from codeperf.code import strip_comments
from codeperf.infer.prompts import PairView
from codeperf.schema import Lang

EDIT_TYPES = [
    "algorithmic",
    "data_structure",
    "io_method",
    "constant_factor",
    "library_call",
    "language_feature",
]
LETTERS = "ABCDEF"

_DEFINITIONS = {
    "algorithmic": "the program computes the result with a different method or a different time complexity",
    "data_structure": "the program stores or looks up data in a different container or layout",
    "io_method": "the program reads input or writes output in a different way (buffering, bulk reads, one write)",
    "constant_factor": "the same method with less work per step (hoisted computation, fewer copies, tighter loops)",
    "library_call": "the program replaces hand-written code with a standard library function or a builtin, or the reverse",
    "language_feature": "the program uses a different language construct for the same work (comprehension, move, reference, inline, generator)",
}
_LANG_NAME = {"cpp": "C++", "py": "Python"}
_SYSTEM = (
    "You classify what kind of change turns one program into another. "
    "Answer with one letter from A to F."
)


def _diff(src_a: str, src_b: str) -> str:
    lines = unified_diff(src_a.splitlines(), src_b.splitlines(), "program_a", "program_b", lineterm="")
    return "\n".join(lines)


def build_tag_prompt(src_a: str, src_b: str, lang: Lang, tok, answer_prefix: str = "") -> str:
    a, b = strip_comments(src_a, lang), strip_comments(src_b, lang)
    defs = "\n".join(f"{L}. {t}: {_DEFINITIONS[t]}" for L, t in zip(LETTERS, EDIT_TYPES, strict=True))
    user = (
        f"Language: {_LANG_NAME[lang]}\n\n"
        f"Program A:\n{a}\n\n"
        f"Program B:\n{b}\n\n"
        f"Diff from A to B:\n{_diff(a, b)}\n\n"
        f"Which kind of change is the main difference between the two programs?\n{defs}\n\n"
        "Answer with one letter."
    )
    msgs = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return text + answer_prefix


def tag_job(views: Sequence[PairView], scorer, tok, out: Path, answer_prefix: str = "",
            workers: int = 32, flush_every: int = 50) -> Path:
    """Rows whose answer did not parse are not written, so a rerun retries them."""
    out = Path(out)
    prior = pd.read_parquet(out) if out.exists() else pd.DataFrame(
        {"pair_id": [], "edit_type": [], "p_max": []})
    done = set(prior.pair_id)
    todo = [v for v in views if v.pair_id not in done]
    rows: list[dict] = []

    def one(v: PairView):
        prompt = build_tag_prompt(v.src_a, v.src_b, v.lang, tok, answer_prefix)
        return v.pair_id, scorer.score(prompt, list(LETTERS))

    def flush():
        _write_atomic(pd.concat([prior, pd.DataFrame(rows)], ignore_index=True), out)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, (pair_id, r) in enumerate(pool.map(one, todo), 1):
            if r.parsed:
                best = max(r.probs, key=r.probs.get)
                rows.append({"pair_id": pair_id, "edit_type": EDIT_TYPES[LETTERS.index(best)],
                             "p_max": r.probs[best]})
            if n % flush_every == 0:
                flush()
    flush()
    return out


def _write_atomic(df: pd.DataFrame, out: Path) -> None:
    tmp = out.with_name(out.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out)


def stratified_sample(tags: pd.DataFrame, labels: pd.DataFrame, n: int = 100, seed: int = 0) -> pd.DataFrame:
    """Round-robin over language x edit-type strata, so each stratum gets an equal share until it runs out."""
    df = tags.merge(labels[["pair_id", "lang"]], on="pair_id")
    rng = np.random.default_rng(seed)
    queues = [
        list(g.iloc[rng.permutation(len(g))].index)
        for _, g in sorted(df.groupby(["lang", "edit_type"]), key=lambda kv: kv[0])
    ]
    picked: list[int] = []
    while len(picked) < n and any(queues):
        for q in queues:
            if q and len(picked) < n:
                picked.append(q.pop())
    out = df.loc[picked]
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


_PAGE = Template("""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Edit type check</title>
<style>
:root { --ink:#1d1b16; --muted:#6a655a; --paper:#f6f3ea; --card:#fffdf7; --line:#d9d3c3; --accent:#8a3b12; }
* { box-sizing:border-box; }
body { margin:0; background:var(--paper); color:var(--ink); font:16px/1.5 ui-sans-serif, system-ui, "Segoe UI", sans-serif; }
header { position:sticky; top:0; z-index:2; background:var(--paper); border-bottom:1px solid var(--line); padding:.6rem 1.2rem; display:flex; gap:1rem; align-items:center; }
header h1 { font-size:1rem; margin:0; flex:1; }
button { font:inherit; padding:.35rem .8rem; border:1px solid var(--ink); background:var(--card); color:var(--ink); border-radius:3px; cursor:pointer; }
button:hover { background:var(--ink); color:var(--card); }
main { max-width:1200px; margin:0 auto; padding:1rem 1.2rem 6rem; }
.pair { background:var(--card); border:1px solid var(--line); border-radius:4px; padding:1rem; margin:0 0 1.2rem; }
.pair.done { border-left:4px solid var(--accent); }
.pair h2 { font-size:.9rem; margin:0 0 .6rem; color:var(--muted); font-weight:600; }
.cols { display:grid; grid-template-columns:1fr 1fr; gap:.8rem; }
pre { margin:0; padding:.6rem; background:#f0ecde; border:1px solid var(--line); overflow:auto; max-height:26rem; font:13px/1.4 ui-monospace, "DejaVu Sans Mono", Menlo, monospace; }
.lbl { font-size:.8rem; color:var(--muted); margin:.6rem 0 .2rem; text-transform:uppercase; letter-spacing:.04em; }
.add { color:#1d6b2f; } .del { color:#9b1c1c; }
.choices { display:flex; flex-wrap:wrap; gap:.4rem 1.2rem; margin-top:.8rem; }
.choices label { cursor:pointer; }
.defs { color:var(--muted); font-size:.85rem; }
@media (max-width:800px) { .cols { grid-template-columns:1fr; } }
</style></head>
<body>
<header><h1>Edit type check: <span id="count">0</span> / $total labelled</h1>
<button id="export">Export JSON</button></header>
<main>
<p class="defs">$defs</p>
$pairs
</main>
<script>
const KEY = "edit-type-check:$total:$fingerprint";
const types = $types;
const saved = JSON.parse(localStorage.getItem(KEY) || "{}");
const cards = [...document.querySelectorAll(".pair")];
function refresh() {
  document.getElementById("count").textContent = Object.keys(saved).length;
  cards.forEach(c => c.classList.toggle("done", c.dataset.pair in saved));
}
cards.forEach(c => {
  const id = c.dataset.pair;
  c.querySelectorAll("input[type=radio]").forEach(r => {
    r.checked = saved[id] === r.value;
    r.addEventListener("change", () => { saved[id] = r.value; localStorage.setItem(KEY, JSON.stringify(saved)); refresh(); });
  });
});
document.addEventListener("keydown", e => {
  const i = "abcdef".indexOf(e.key.toLowerCase());
  if (i < 0 || e.ctrlKey || e.metaKey || e.altKey) return;
  const c = cards.find(c => { const r = c.getBoundingClientRect(); return r.bottom > 80 && r.top < innerHeight / 2 + 80; });
  if (c) c.querySelector('input[value="' + types[i] + '"]').click();
});
document.getElementById("export").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(saved, null, 1)], {type: "application/json"}));
  a.download = "edit-type-labels.json";
  a.click();
});
refresh();
</script></body></html>
""")


def _diff_html(diff: str) -> str:
    out = []
    for line in diff.splitlines():
        cls = "add" if line.startswith("+") and not line.startswith("+++") else (
            "del" if line.startswith("-") and not line.startswith("---") else "")
        out.append(f'<span class="{cls}">{html.escape(line)}</span>' if cls else html.escape(line))
    return "\n".join(out)


def _pair_html(n: int, pair_id: str, lang: str, source: "str | tuple[str, str]") -> str:
    pid = html.escape(pair_id, quote=True)
    if isinstance(source, str):
        body = f'<div class="lbl">Program</div><pre>{html.escape(source)}</pre>'
    else:
        a, b = source
        body = (
            f'<div class="lbl">Diff from A to B</div><pre>{_diff_html(_diff(a, b))}</pre>'
            f'<div class="cols"><div><div class="lbl">Program A</div><pre>{html.escape(a)}</pre></div>'
            f'<div><div class="lbl">Program B</div><pre>{html.escape(b)}</pre></div></div>'
        )
    radios = "".join(
        f'<label><input type="radio" name="r-{pid}" value="{t}"> {L}. {t}</label>'
        for L, t in zip(LETTERS, EDIT_TYPES, strict=True)
    )
    return (f'<section class="pair" data-pair="{pid}"><h2>Pair {n} ({html.escape(lang)})</h2>'
            f'{body}<div class="choices">{radios}</div></section>')


def render_check_page(sample: pd.DataFrame, sources: dict, out_html: Path) -> Path:
    """`sources[pair_id]` is (src_a, src_b), shown as diff plus both programs; a plain string is shown as one block.

    Only pair_id and lang are read from `sample`, so the model's tag cannot leak into the page.
    """
    pairs = []
    for n, row in enumerate(sample.itertuples(), 1):
        lang = getattr(row, "lang", "")
        pairs.append(_pair_html(n, row.pair_id, lang, sources[row.pair_id]))
    ids = "\n".join(sample.pair_id)
    fingerprint = hashlib.sha256(ids.encode()).hexdigest()[:10]
    defs = " ".join(f"{L} = {t}: {_DEFINITIONS[t]}." for L, t in zip(LETTERS, EDIT_TYPES, strict=True))
    page = _PAGE.substitute(
        total=len(pairs), pairs="\n".join(pairs), types=json.dumps(EDIT_TYPES),
        fingerprint=fingerprint, defs=html.escape(defs),
    )
    out_html = Path(out_html)
    out_html.write_text(page)
    return out_html


def agreement(model: dict, human: dict) -> dict:
    keys = sorted(set(model) & set(human))
    if not keys:
        return {"n": 0, "agreement": float("nan"), "kappa": float("nan")}
    m, h = [model[k] for k in keys], [human[k] for k in keys]
    return {
        "n": len(keys),
        "agreement": sum(x == y for x, y in zip(m, h, strict=True)) / len(keys),
        "kappa": float(cohen_kappa_score(m, h)),
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="codeperf.tag", description="Edit-type tags for every pair in a views file")
    ap.add_argument("--views", type=Path, required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--tokenizer", required=True, help="tokenizer directory")
    ap.add_argument("--answer-prefix", default="")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    from transformers import AutoTokenizer  # box only; not a laptop dependency

    from codeperf.infer.client import Scorer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    df = pd.read_parquet(a.views)
    fields = PairView.__dataclass_fields__
    views = [PairView(**{k: r[k] for k in fields}) for r in df.to_dict("records")]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tag_job(views, Scorer(a.base_url, a.model, tok), tok, a.out, a.answer_prefix, workers=a.workers)


if __name__ == "__main__":
    main()


__all__ = ["EDIT_TYPES", "agreement", "build_tag_prompt", "render_check_page", "stratified_sample", "tag_job"]
