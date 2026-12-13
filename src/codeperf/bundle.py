"""Session bundle for the GPU box: the PairView rows and labels `gpu/jobs_s1.yaml` reads.

`build` runs in the dispatch-only bundle workflow, because the rows hold stripped sources, which
must never reach the laptop. It reads the select tables, the stripped programs and the kept
labels from the private store and writes `<prefix>/bundle/` there:

    views.parquet        PairView fields plus `split`, one row per kept pair
    labels.parquet       the kept rows of the labels table
    bundle_meta.parquet  pair_id, lang, split and `tok_<model>`: the longest prompt, in that
                         model's tokens, over the model's templates (no sources, laptop-safe)

The laptop pushes `tables/labels.parquet` first (`push-labels`), then fetches only the meta file
(`pull --meta-only`) for `gates preflight`. The box pulls the whole bundle with a read-only token.
"""

import argparse
import logging
import shutil
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import yaml

from codeperf.infer.client import option_spellings
from codeperf.infer.prompts import OPTIONS, PairView, build_prompt
from codeperf.schema import HOME, REPO, read_table
from codeperf.store import Store

log = logging.getLogger(__name__)

BUNDLE_FILES = ("views.parquet", "labels.parquet", "bundle_meta.parquet")
LOGGED_FRAMES = 3
FRAME_CHARS = 40


def toolchain_label(lang: str, cfg: dict) -> str:
    """The toolchain string shown in the prompt, from config/toolchain.yaml."""
    versions = cfg["versions"]
    if lang == "cpp":
        return f"g++ {versions['gcc'].split()[0]} {cfg['cxxflags']}"
    return f"Python {versions['python']}"


def build_views(prefix_dir: Path, labels: pd.DataFrame, toolchain_cfg: dict) -> pd.DataFrame:
    """One row per kept pair. `prefix_dir` holds `tables/` and `stripped/` as select writes them."""
    tables = prefix_dir / "tables"
    kept = labels[labels.status == "kept"]
    pairs = read_table("pairs", tables).merge(kept[["pair_id"]], on="pair_id")
    programs = read_table("programs", tables).set_index("program_id")
    statements = read_table("statements", tables).set_index("problem_id")

    def stripped(program_id: str) -> str:
        path = prefix_dir / "stripped" / Path(programs.path[program_id]).name
        return path.read_text()

    missing = sorted(set(pairs.problem_id) - set(statements.index))
    if missing:
        raise ValueError(f"{len(missing)} problems of kept pairs have no statement")
    rows = [
        {
            "pair_id": p.pair_id, "problem_id": p.problem_id, "lang": p.lang,
            "statement": statements.text[p.problem_id],
            "input_desc": statements.input_desc[p.problem_id],
            "toolchain": toolchain_label(p.lang, toolchain_cfg),
            "src_a": stripped(p.a), "src_b": stripped(p.b), "split": p.split,
        }
        for p in pairs.itertuples()
    ]
    return pd.DataFrame(rows)


def token_meta(views: pd.DataFrame, models: dict[str, dict], load_tokenizer: Callable) -> pd.DataFrame:
    """Prompt tokens per model, and a check that every answer option can be scored.

    Raises when a template has an option with no single-token spelling, so the dev sweep cannot
    crash on the box. Logs token counts and the last characters of the template frame only.
    """
    fields = PairView.__dataclass_fields__
    pair_views = [PairView(**{k: r[k] for k in fields}) for r in views.to_dict("records")]
    meta = views[["pair_id", "lang", "split"]].copy()
    for name, model in models.items():
        tok = load_tokenizer(model["repo"])
        longest = [0] * len(pair_views)
        for template in model["templates"]:
            option_spellings(tok, OPTIONS[template])
            for i, view in enumerate(pair_views):
                prompt = build_prompt(view, template, "ab", tok, model["answer_prefix"])
                n = len(tok.encode(prompt, add_special_tokens=False))
                longest[i] = max(longest[i], n)
                if i < LOGGED_FRAMES:
                    log.info("%s %s view %d: %d tokens, frame ends %r", name, template, i, n,
                             prompt[-FRAME_CHARS:])
        meta[f"tok_{name}"] = longest
    return meta


def build(prefix_dir: Path, models: dict[str, dict], load_tokenizer: Callable) -> dict[str, int]:
    labels = read_table("labels", prefix_dir / "tables")
    toolchain_cfg = yaml.safe_load((REPO / "config/toolchain.yaml").read_text())
    views = build_views(prefix_dir, labels, toolchain_cfg)
    meta = token_meta(views, models, load_tokenizer)
    out = prefix_dir / "bundle"
    out.mkdir(exist_ok=True)
    views.to_parquet(out / "views.parquet", index=False)
    labels[labels.pair_id.isin(views.pair_id)].to_parquet(out / "labels.parquet", index=False)
    meta.to_parquet(out / "bundle_meta.parquet", index=False)
    return {"pairs": len(views), "models": len(models)}


def _load_models() -> dict[str, dict]:
    from codeperf.gpu_session import load_models

    return load_models()


def _hf_tokenizer(repo: str):
    from transformers import AutoTokenizer  # CI and box only; not a laptop dependency

    return AutoTokenizer.from_pretrained(repo)


def cmd_build(args) -> None:
    store = Store(args.store)
    work = args.work
    store.pull([f"{args.prefix}/tables/**", f"{args.prefix}/stripped/**"], work)
    prefix_dir = work / args.prefix
    counts = build(prefix_dir, _load_models(), _hf_tokenizer)
    store.push(prefix_dir / "bundle", f"{args.prefix}/bundle", "Session bundle")
    log.info("bundle built: %s", counts)


def cmd_pull(args) -> None:
    files = ("bundle_meta.parquet",) if args.meta_only else BUNDLE_FILES
    cache = args.out / ".bundle-pull"
    Store(args.store).pull([f"{args.prefix}/bundle/{f}" for f in files], cache)
    args.out.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(cache / args.prefix / "bundle" / f, args.out / f)
    shutil.rmtree(cache)
    log.info("pulled %s", ", ".join(files))


def cmd_push_labels(args) -> None:
    Store(args.store).push(args.labels, f"{args.prefix}/tables/labels.parquet", "Labels table")
    log.info("pushed labels table")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="codeperf.bundle", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("build", cmd_build), ("pull", cmd_pull), ("push-labels", cmd_push_labels)):
        p = sub.add_parser(name)
        p.add_argument("--store", required=True, help="private HF dataset repo id")
        p.add_argument("--prefix", default="pilot")
        p.set_defaults(fn=fn)
        if name == "build":
            p.add_argument("--work", type=Path, required=True, help="local folder for the pulled store")
        if name == "pull":
            p.add_argument("--out", type=Path, required=True, help="folder that receives the bundle files")
            p.add_argument("--meta-only", action="store_true", help="fetch bundle_meta.parquet only")
        if name == "push-labels":
            p.add_argument("--labels", type=Path, default=HOME / "labels.parquet")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
