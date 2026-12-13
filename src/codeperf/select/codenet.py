import ast
import logging
import re
import sys
import tarfile
from collections.abc import Iterable
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

from codeperf.fetch import open_stream
from codeperf.schema import Lang

log = logging.getLogger(__name__)

METADATA_COLUMNS = [
    "submission_id", "problem_id", "user_id", "date", "language", "original_language",
    "filename_ext", "status", "cpu_time", "memory", "code_size",
]
BANDS = (("1.2-2", 1.2, 2.0), ("2-5", 2.0, 5.0), (">5", 5.0, float("inf")))
BAND_NAMES = [b[0] for b in BANDS]
KINDS = ("same_user", "diff_user")
DRAWS_PER_PROBLEM = 40
MAX_PAIRS_PER_PROGRAM = 2
LANGUAGE_DIR = {"cpp": "C++", "py": "Python"}

_METADATA_MEMBER = re.compile(r"(?:^|/)metadata/(p\d+)\.csv$")
_DATA_MEMBER = re.compile(r"(?:^|/)data/(p\d+)/([^/]+)/(s\d+)\.\w+$")
_STATEMENT_MEMBER = re.compile(r"(?:^|/)problem_descriptions/(p\d+)\.html$")


def parse_metadata(source: str | Path | IO[bytes]) -> pd.DataFrame:
    df = pd.read_csv(source, dtype=str, keep_default_na=False)
    df = df[[c for c in METADATA_COLUMNS if c in df.columns]].copy()
    for col in ("date", "cpu_time"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_metadata(paths: list[Path]) -> pd.DataFrame:
    return pd.concat([parse_metadata(p) for p in paths], ignore_index=True)


def eligible(df: pd.DataFrame, pie_problems: set[str]) -> pd.DataFrame:
    """Accepted GCC-family C++ and CPython 3 submissions to problems that have PIE tests.

    Adds a `lang` column. Clang C++ is dropped because the measurement toolchain is GCC.
    PyPy and Python 2 are dropped by the original_language pattern.
    """
    original = df.original_language.fillna("")
    is_cpp = (df.language == "C++") & ~original.str.contains("Clang", case=False)
    is_py = (df.language == "Python") & original.str.match(r"Python(3| \(3)")
    keep = (df.status == "Accepted") & df.problem_id.isin(pie_problems) & df.cpu_time.notna()
    out = df[keep & (is_cpp | is_py)].copy()
    out["lang"] = np.where(is_cpp[out.index], "cpp", "py")
    return out.reset_index(drop=True)


def stream_metadata(url_or_path: str, pie_problems: set[str]) -> pd.DataFrame:
    """Reads metadata/pNNNNN.csv members out of the full archive stream and keeps only eligible rows.

    No separate metadata archive exists, so this is one sequential pass over the
    whole 7.8 GiB archive unless every wanted problem file turns up earlier.
    Nothing is written to disk.
    """
    frames, seen = [], 0
    with tarfile.open(fileobj=open_stream(url_or_path), mode="r|*") as tar:
        for member in tar:
            m = _METADATA_MEMBER.search(member.name)
            if not m or m[1] not in pie_problems:
                continue
            frames.append(eligible(parse_metadata(tar.extractfile(member)), pie_problems))
            seen += 1
            if seen == len(pie_problems):
                break
    log.info("metadata files read: %d of %d wanted problems", seen, len(pie_problems))
    if not frames:
        return pd.DataFrame(columns=[*METADATA_COLUMNS, "lang"])
    return pd.concat(frames, ignore_index=True)


def _band(ratio: float) -> str | None:
    return next((name for name, lo, hi in BANDS if lo <= ratio < hi), None)


def _draw_pairs(group: pd.DataFrame, kind: str, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Index pairs within one problem; same_user pairs share a user, diff_user pairs never do."""
    idx = group.index.to_numpy()
    if len(idx) < 2:
        return []
    if kind == "diff_user":
        i, j = rng.choice(idx, DRAWS_PER_PROBLEM), rng.choice(idx, DRAWS_PER_PROBLEM)
        users = group.user_id
        return [(a, b) for a, b in zip(i, j, strict=True) if users[a] != users[b]]
    by_user = [g.index.to_numpy() for _, g in group.groupby("user_id") if len(g) >= 2]
    if not by_user:
        return []
    picks = rng.integers(0, len(by_user), DRAWS_PER_PROBLEM)
    return [tuple(rng.choice(by_user[p], 2, replace=False)) for p in picks]


def candidate_pairs(
    df: pd.DataFrame, lang: Lang, n: int, max_per_problem: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Up to n pairs: half same_user, half diff_user, split evenly over the judge-time ratio bands.

    Judge time 0 counts as 1 ms. Judge times only steer which bucket a pair is aimed at; labels
    come from cachegrind. Quotas a bucket cannot fill are topped up from other bands of the same kind.
    """
    df = df[df.lang == lang].reset_index(drop=True)
    time_ms = df.cpu_time.clip(lower=1).to_numpy(dtype=float)
    pool = []
    for _, group in df.groupby("problem_id"):
        for kind in KINDS:
            for i, j in _draw_pairs(group, kind, rng):
                ratio = max(time_ms[i], time_ms[j]) / min(time_ms[i], time_ms[j])
                band = _band(ratio)
                if band and i != j:
                    pool.append((kind, band, i, j))
    order = rng.permutation(len(pool))
    pool = [pool[k] for k in order]

    quota = {(k, b): -(-n // (len(KINDS) * len(BANDS))) for k in KINDS for b in BAND_NAMES}
    kind_cap = {k: n // 2 + n % 2 * (k == "same_user") for k in KINDS}
    taken: list[tuple[str, str, int, int]] = []
    per_problem: dict[str, int] = {}
    uses: dict[str, int] = {}
    kind_count = dict.fromkeys(KINDS, 0)

    def try_take(entry, respect_quota: bool) -> None:
        kind, band, i, j = entry
        pid = df.problem_id[i]
        sa, sb = df.submission_id[i], df.submission_id[j]
        if kind_count[kind] >= kind_cap[kind] or per_problem.get(pid, 0) >= max_per_problem:
            return
        if respect_quota and quota[(kind, band)] <= 0:
            return
        if uses.get(sa, 0) >= MAX_PAIRS_PER_PROGRAM or uses.get(sb, 0) >= MAX_PAIRS_PER_PROGRAM:
            return
        if sa == sb or any({sa, sb} == {t[2], t[3]} for t in taken):
            return
        quota[(kind, band)] -= 1
        kind_count[kind] += 1
        per_problem[pid] = per_problem.get(pid, 0) + 1
        uses[sa] = uses.get(sa, 0) + 1
        uses[sb] = uses.get(sb, 0) + 1
        taken.append((kind, band, sa, sb))

    for respect_quota in (True, False):
        for entry in pool:
            try_take(entry, respect_quota)

    by_id = df.set_index("submission_id")
    rows = []
    for kind, band, sa, sb in taken[:n]:
        ra, rb = by_id.loc[sa], by_id.loc[sb]
        rows.append(
            {"problem_id": ra.problem_id, "lang": lang, "kind": kind, "band": band,
             "a": sa, "b": sb, "user_a": ra.user_id, "user_b": rb.user_id,
             "judge_ms_a": int(ra.cpu_time), "judge_ms_b": int(rb.cpu_time)}
        )
    return pd.DataFrame(
        rows,
        columns=["problem_id", "lang", "kind", "band", "a", "b",
                 "user_a", "user_b", "judge_ms_a", "judge_ms_b"],
    )


def stdlib_only(src: str) -> bool:
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            roots = [] if node.level else [(node.module or "").split(".")[0]]
        else:
            continue
        if any(r not in sys.stdlib_module_names for r in roots):
            return False
    return True


def wanted_member_names(candidates: pd.DataFrame) -> tuple[set[tuple[str, str, str]], set[str]]:
    """(problem, language dir, submission) keys and problem ids whose programs and statements to keep."""
    keys = set()
    for col in ("a", "b"):
        for pid, lang, sid in zip(candidates.problem_id, candidates.lang, candidates[col], strict=True):
            keys.add((pid, LANGUAGE_DIR[lang], sid))
    return keys, set(candidates.problem_id)


def archive_keep(program_keys: set[tuple[str, str, str]], statement_ids: set[str] | None = None):
    """statement_ids None keeps every problem statement: the novelty filter needs all of CodeNet's."""

    def keep(name: str) -> bool:
        m = _DATA_MEMBER.search(name)
        if m:
            return (m[1], m[2], m[3]) in program_keys
        s = _STATEMENT_MEMBER.search(name)
        return bool(s) and (statement_ids is None or s[1] in statement_ids)

    return keep


def split_extracted(root: Path, names: Iterable[str]) -> tuple[dict[str, Path], dict[str, Path]]:
    """(submission id -> program file, problem id -> statement file) for extracted member names."""
    programs, statements = {}, {}
    for name in names:
        if m := _DATA_MEMBER.search(name):
            programs[m[3]] = root / name
        elif m := _STATEMENT_MEMBER.search(name):
            statements[m[1]] = root / name
    return programs, statements
