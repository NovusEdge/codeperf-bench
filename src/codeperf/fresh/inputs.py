import argparse
import json
import logging
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from codeperf.fresh.assemble import FreshProblem, parse_problem
from codeperf.layout import PAIR_COLUMNS, write_shards
from codeperf.measure.exec import (
    DockerExecutor,
    Executor,
    Limits,
    LocalExecutor,
    load_toolchain,
    program_argv,
)
from codeperf.schema import (
    HOME,
    Pair,
    TestInput,
    load_thresholds,
    read_table,
    write_table,
)
from codeperf.select.split import assign_split

log = logging.getLogger("codeperf.fresh")

MAX_INPUT_BYTES = 64 * 1024 * 1024
DEFAULT_LIMITS = Limits(timeout_s=120, mem_mb=2048, max_stdout_bytes=MAX_INPUT_BYTES)
GENERATOR_MAIN = (
    "\n\nif __name__ == '__main__':\n"
    "    import sys\n"
    "    sys.stdout.write(gen(int(sys.argv[1]), int(sys.argv[2])))\n"
)


def novelty(statement: str, corpus: list[str]) -> float:
    """Highest TF-IDF cosine between statement and any corpus text; 0 for an empty corpus."""
    if not corpus:
        return 0.0
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    m = vec.fit_transform([*corpus, statement])
    return float(cosine_similarity(m[-1], m[:-1]).max())


def make_inputs(
    problem: FreshProblem,
    ex: Executor,
    sizes: tuple[int, ...] = (10, 1000, 100000, 1000000),
    seed: int = 0,
    *,
    workdir: Path,
    gen_limits: Limits = DEFAULT_LIMITS,
    ref_limits: Limits = DEFAULT_LIMITS,
) -> list[TestInput]:
    """Run the model-written generator, then the reference, both under ex. Paths in the result
    are relative to workdir. Any failure, timeout or empty output drops the whole problem ([])."""
    root = Path(workdir)
    pdir = root / "inputs" / problem.problem_id
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "gen.py").write_text(problem.generator_py + GENERATOR_MAIN)
    (pdir / "ref.py").write_text(problem.reference_py)
    gen_argv = program_argv("py", Path("gen.py"))
    ref_argv = program_argv("py", Path("ref.py"))
    inputs = []
    for size in sizes:
        g = ex.run([*gen_argv, str(size), str(seed)], pdir, None, gen_limits)
        if g.returncode != 0 or g.timed_out or not g.stdout or len(g.stdout) > MAX_INPUT_BYTES:
            log.info("%s dropped: generator failed at size %d", problem.problem_id, size)
            return []
        in_path = pdir / f"in_{size}.txt"
        in_path.write_bytes(g.stdout)
        r = ex.run(ref_argv, pdir, in_path, ref_limits)
        if r.returncode != 0 or r.timed_out or not r.stdout:
            log.info("%s dropped: reference failed at size %d", problem.problem_id, size)
            return []
        out_path = pdir / f"out_{size}.txt"
        out_path.write_bytes(r.stdout)
        inputs.append(
            TestInput(
                problem_id=problem.problem_id,
                input_id=f"s{size}",
                path=str(in_path.relative_to(root)),
                expected_path=str(out_path.relative_to(root)),
                n_bytes=len(g.stdout),
            )
        )
    return inputs


def fresh_pairs(programs_ok: pd.DataFrame, max_per_problem: int = 10,
                rng: np.random.Generator | None = None) -> pd.DataFrame:
    """All pairs within (problem, lang), sampled down to max_per_problem per problem."""
    rng = rng or np.random.default_rng(0)
    rows = []
    for problem_id, group in programs_ok.groupby("problem_id", sort=True):
        combos = [
            (a, b)
            for _, g in group.groupby("lang", sort=True)
            for a, b in combinations(sorted(g.program_id), 2)
        ]
        lang_of = group.set_index("program_id").lang
        keep = rng.permutation(len(combos))[:max_per_problem]
        for i in sorted(keep):
            a, b = combos[i]
            if rng.random() < 0.5:
                a, b = b, a
            rows.append(
                Pair(pair_id=f"{a}__{b}", problem_id=problem_id, lang=lang_of[a], kind="fresh",
                     a=a, b=b, split=assign_split(problem_id)).model_dump()
            )
    return pd.DataFrame(rows, columns=list(Pair.model_fields))


def _prepare(args) -> None:
    cfg = load_thresholds()
    corpus = pd.read_parquet(args.statements)["text"].tolist()
    rows = [json.loads(line) for f in sorted(Path(args.fresh).glob("*.jsonl"))
            for line in f.read_text().splitlines()]
    tc = load_toolchain()
    if args.local:
        ex: Executor = LocalExecutor(require_isolation=False)
    else:
        ex = DockerExecutor(args.image or f"{tc['image']}@{tc['digest']}")
    root = Path(args.out)
    programs, inputs, counts = [], [], {"rows": len(rows), "not_ok": 0, "bad_problem": 0,
                                        "not_novel": 0, "no_inputs": 0, "accepted": 0}
    for row in rows:
        pid = row["problem_id"]
        problem = parse_problem(row["problem"] or {})
        if row["status"] != "ok":
            counts["not_ok"] += 1
        elif problem is None:
            counts["bad_problem"] += 1
        elif novelty(problem.statement, corpus) >= cfg["novelty_max"]:
            counts["not_novel"] += 1
        else:
            problem = problem.model_copy(update={"problem_id": pid})
            made = make_inputs(problem, ex, workdir=root)
            if not made:
                counts["no_inputs"] += 1
                continue
            counts["accepted"] += 1
            inputs += [t.model_dump() for t in made]
            for p in row["programs"]:
                path = root / p["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(p.pop("text"))
                p.pop("intended_edit", None)
                programs.append(p)
    write_table(pd.DataFrame(programs), "fresh_programs", root / "tables")
    write_table(pd.DataFrame(inputs), "fresh_inputs", root / "tables")
    if programs:
        no_pairs = pd.DataFrame(columns=PAIR_COLUMNS)
        counts["shards"] = write_shards(root, pd.DataFrame(programs), pd.DataFrame(inputs), no_pairs)
    print(json.dumps(counts))


def _pairs(args) -> None:
    root = Path(args.root)
    programs = read_table("fresh_programs", root / "tables")
    runs = pd.concat(pd.read_parquet(f) for f in sorted(Path(args.runs).glob("*.parquet")))
    runs = runs[runs.method.isin(["check", "cachegrind"])]
    ok_ids = set(runs.groupby("program_id").status.agg(lambda s: (s == "ok").all()).loc[lambda s: s].index)
    ok = programs[programs.program_id.isin(ok_ids)]
    pairs = fresh_pairs(ok, rng=np.random.default_rng(args.seed))
    write_table(pairs, "fresh_pairs", root / "tables")
    print(json.dumps({"programs": len(programs), "programs_ok": len(ok), "pairs": len(pairs)}))


def _shards(args) -> None:
    """Rewrite the shard manifests with the pairs, which only exist after the cachegrind runs."""
    root = Path(args.root)
    pairs = read_table("fresh_pairs", root / "tables")
    programs = read_table("fresh_programs", root / "tables")
    inputs = read_table("fresh_inputs", root / "tables")
    n = write_shards(root, programs, inputs, pairs)
    print(json.dumps({"shards": n, "pairs": len(pairs)}))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="codeperf.fresh.inputs")
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("prepare", help="novelty filter, then generator and reference inputs")
    p.add_argument("--fresh", required=True, help="folder of fresh-slice JSON lines")
    p.add_argument("--statements", required=True, help="parquet with a `text` column")
    p.add_argument("--out", default=str(HOME / "fresh"))
    p.add_argument("--image", help="toolchain image; default is the pinned digest")
    p.add_argument("--local", action="store_true", help="LocalExecutor, for hosts already isolated")
    p.set_defaults(fn=_prepare)
    q = sub.add_parser("pairs", help="pairs from programs whose check and cachegrind runs are ok")
    q.add_argument("--root", default=str(HOME / "fresh"))
    q.add_argument("--runs", required=True, help="folder of Run parquet files")
    q.add_argument("--seed", type=int, default=0)
    q.set_defaults(fn=_pairs)
    r = sub.add_parser("shards", help="rewrite the shard manifests with fresh_pairs, before the wall run")
    r.add_argument("--root", default=str(HOME / "fresh"))
    r.set_defaults(fn=_shards)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
