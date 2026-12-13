import argparse
import hashlib
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from codeperf.code import similarity, strip_comments
from codeperf.features import pair_features
from codeperf.fetch import fetch_pie, stream_extract
from codeperf.schema import HOME, REPO, Pair, Program, load_thresholds, write_table
from codeperf.select.codenet import (
    archive_keep,
    candidate_pairs,
    eligible,
    load_metadata,
    split_extracted,
    stdlib_only,
    stream_metadata,
    wanted_member_names,
)
from codeperf.select.pie import PieTests, choose_inputs, extract_inputs, input_desc
from codeperf.select.split import assign_split
from codeperf.select.statements import has_english_section, statement_text
from codeperf.store import Store

log = logging.getLogger(__name__)

MIN_INPUTS = 3
PROGRAMS_PER_SHARD = 40
LANGS = ("cpp", "py")


def _read(path: Path) -> str:
    return path.read_bytes().decode(errors="replace")


def _user_hash(user_id: str) -> str:
    return hashlib.sha256(user_id.encode()).hexdigest()[:16]


def _drop_unusable(cands: pd.DataFrame, sources: dict[str, str], statements: dict[str, str]) -> pd.DataFrame:
    thr = load_thresholds()
    keep = []
    for row in cands.itertuples():
        src_a, src_b = sources.get(row.a), sources.get(row.b)
        if not src_a or not src_b or row.problem_id not in statements:
            keep.append("missing")
        elif row.lang == "py" and not (stdlib_only(src_a) and stdlib_only(src_b)):
            keep.append("non_stdlib")
        elif similarity(strip_comments(src_a, row.lang), strip_comments(src_b, row.lang), row.lang) > thr["near_dup"]:
            keep.append("near_duplicate")
        else:
            keep.append("ok")
    cands = cands.assign(verdict=keep)
    for verdict, n in cands.verdict.value_counts().items():
        if verdict != "ok":
            log.info("dropped pairs %s: %d", verdict, n)
    return cands[cands.verdict == "ok"].drop(columns="verdict").reset_index(drop=True)


def _write_shards(out: Path, programs: pd.DataFrame, inputs: pd.DataFrame, pairs: pd.DataFrame) -> int:
    """Whole problems per shard, so the majority-output check never spans shards."""
    shards: list[list[str]] = [[]]
    count = 0
    for pid, group in programs.groupby("problem_id"):
        if count >= PROGRAMS_PER_SHARD:
            shards.append([])
            count = 0
        shards[-1].append(pid)
        count += len(group)
    for n, problem_ids in enumerate(shards):
        folder = out / "shards" / f"{n:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        in_shard = programs.problem_id.isin(problem_ids)
        manifest = {
            "programs": programs[in_shard][["program_id", "lang", "path", "problem_id"]].to_dict("records"),
            "inputs": inputs[inputs.problem_id.isin(problem_ids)][
                ["problem_id", "input_id", "path", "expected_path", "n_bytes"]
            ].to_dict("records"),
            "pairs": pairs[pairs.problem_id.isin(problem_ids)][["pair_id", "problem_id", "a", "b"]].to_dict("records"),
        }
        (folder / "manifest.json").write_text(json.dumps(manifest))
    return len(shards)


def run_select(
    archive: str,
    pie_path: Path,
    out: Path,
    lang_n: int,
    oversample: int,
    preflight_problems: int | None = None,
    seed: int = 0,
) -> dict[str, int]:
    thr = load_thresholds()
    rng = np.random.default_rng(seed)
    out = Path(out)
    raw = out.parent / f"{out.name}_raw"
    out.mkdir(parents=True, exist_ok=True)

    tests = PieTests(pie_path)
    sizes = tests.input_sizes()
    pie_problems = sorted(p for p, s in sizes.items() if len(s) >= MIN_INPUTS)
    if preflight_problems:
        pie_problems = sorted(rng.choice(pie_problems, preflight_problems, replace=False))
    log.info("problems with at least %d PIE inputs: %d", MIN_INPUTS, len(pie_problems))

    meta = stream_metadata(archive, set(pie_problems))
    cands = pd.concat(
        [candidate_pairs(meta, lang, lang_n * oversample, thr["max_pairs_per_problem"], rng) for lang in LANGS],
        ignore_index=True,
    )
    log.info("candidate pairs: %s", cands.groupby("lang").size().to_dict())
    if cands.empty:
        raise RuntimeError("no candidate pairs: check the PIE test layout and the metadata filter")

    program_keys, statement_ids = wanted_member_names(cands)
    names = stream_extract(
        archive, archive_keep(program_keys, statement_ids), raw,
        max_members=len(program_keys) + len(statement_ids),
    )
    program_files, statement_files = split_extracted(raw, names)
    sources = {sid: _read(p) for sid, p in program_files.items()}
    html = {pid: _read(p) for pid, p in statement_files.items()}
    log.info("statements with an English section: %d of %d", sum(map(has_english_section, html.values())), len(html))
    statements = {pid: statement_text(h) for pid, h in html.items()}

    cands = _drop_unusable(cands, sources, statements)
    if cands.empty:
        raise RuntimeError("every candidate pair was dropped")
    swap = rng.integers(0, 2, len(cands)).astype(bool)
    cands[["a", "b", "user_a", "user_b", "judge_ms_a", "judge_ms_b"]] = np.where(
        swap[:, None],
        cands[["b", "a", "user_b", "user_a", "judge_ms_b", "judge_ms_a"]].to_numpy(),
        cands[["a", "b", "user_a", "user_b", "judge_ms_a", "judge_ms_b"]].to_numpy(),
    )
    cands["pair_id"] = cands.a + "_" + cands.b
    cands["split"] = cands.problem_id.map(assign_split)

    meta_by_id = meta.set_index("submission_id")
    program_rows, features = [], []
    for sid in sorted(set(cands.a) | set(cands.b)):
        row = meta_by_id.loc[sid]
        ext = row.lang
        rel = f"programs/{sid}.{ext}"
        src = sources[sid]
        for folder, text in (("programs", src), ("stripped", strip_comments(src, row.lang))):
            (out / folder).mkdir(exist_ok=True)
            (out / folder / f"{sid}.{ext}").write_text(text)
        program_rows.append(
            Program(
                program_id=sid, problem_id=row.problem_id, lang=row.lang, source="codenet",
                user_hash=_user_hash(row.user_id), submitted_at=int(row.date), judge_cpu_ms=int(row.cpu_time),
                path=rel, n_bytes=len(src.encode()), n_lines=len(src.splitlines()),
            ).model_dump()
        )
    stripped = {r["program_id"]: (out / "stripped" / Path(r["path"]).name).read_text() for r in program_rows}
    for row in cands.itertuples():
        features.append({"pair_id": row.pair_id, **pair_features(stripped[row.a], stripped[row.b], row.lang)})

    chosen = {p: choose_inputs(sizes[p]) for p in sorted(set(cands.problem_id))}
    inputs = pd.DataFrame([t.model_dump() for t in extract_inputs(tests, chosen, out)])
    largest = inputs.loc[inputs.groupby("problem_id").n_bytes.idxmax()].set_index("problem_id")
    statements_table = pd.DataFrame(
        [
            {"problem_id": pid, "text": statements[pid], "input_desc": input_desc(out / largest.path[pid])}
            for pid in chosen
        ]
    )
    pairs = pd.DataFrame(
        [
            Pair(pair_id=r.pair_id, problem_id=r.problem_id, lang=r.lang, kind=r.kind, a=r.a, b=r.b, split=r.split)
            .model_dump()
            for r in cands.itertuples()
        ]
    )
    programs = pd.DataFrame(program_rows)
    for name, table in (
        ("programs", programs), ("inputs", inputs), ("pairs", pairs),
        ("features", pd.DataFrame(features)), ("statements", statements_table),
    ):
        write_table(table, name, out / "tables")
    n_shards = _write_shards(out, programs, inputs, pairs)
    shutil.rmtree(raw, ignore_errors=True)
    counts = {
        "problems": len(chosen), "programs": len(programs), "pairs": len(pairs),
        "inputs": len(inputs), "shards": n_shards,
    }
    log.info("selected: %s", counts)
    return counts


def dry_run(meta_paths: list[Path], lang_n: int, oversample: int, seed: int = 0) -> dict:
    """Plan counts from local metadata CSVs; every problem counts as having PIE tests."""
    thr = load_thresholds()
    meta = load_metadata(meta_paths)
    df = eligible(meta, set(meta.problem_id))
    rng = np.random.default_rng(seed)
    report = {"eligible_rows": df.groupby("lang").size().to_dict(), "pairs": {}}
    for lang in LANGS:
        c = candidate_pairs(df, lang, lang_n * oversample, thr["max_pairs_per_problem"], rng)
        report["pairs"][lang] = {
            "total": len(c), "by_kind": c.kind.value_counts().to_dict(), "by_band": c.band.value_counts().to_dict()
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang-n", type=int, default=300)
    ap.add_argument("--oversample", type=int, default=2)
    ap.add_argument("--out-prefix", default="pilot")
    ap.add_argument("--preflight-problems", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--store", help="HF dataset repo id; omit to keep results local")
    ap.add_argument("--out", type=Path, help="local output folder (default CODEPERF_HOME/select/PREFIX)")
    ap.add_argument("--archive", help="override the CodeNet archive URL or path")
    ap.add_argument("--pie-dir", type=Path, help="folder with a public_test_cases file already downloaded")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--meta", type=Path, nargs="*", default=[])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.dry_run:
        print(json.dumps(dry_run(args.meta, args.lang_n, args.oversample, args.seed), indent=2))
        return

    archive = args.archive or yaml.safe_load((REPO / "config/sources.yaml").read_text())["codenet"]["full_archive"]
    out = args.out or HOME / "select" / args.out_prefix
    pie_dir = fetch_pie(args.pie_dir or out.parent / f"{out.name}_pie", keys=["public_test_cases"])
    run_select(archive, pie_dir / "public_test_cases", out, args.lang_n, args.oversample,
               args.preflight_problems, args.seed)
    if args.store:
        Store(args.store).push(out, args.out_prefix, f"Select {args.out_prefix} pairs")
        log.info("pushed to store prefix %s", args.out_prefix)


if __name__ == "__main__":
    main()
