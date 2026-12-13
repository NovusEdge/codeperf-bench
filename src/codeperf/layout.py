"""Store layout shared by selection (Task 9), the shard driver (Task 10) and the Daytona launcher (Task 8).

Every path below is relative to the store root (the HF dataset repo, or $CODEPERF_HOME locally):

    <PREFIX>/programs/<id>.<ext>, stripped/<id>.<ext>, inputs/<problem>/<input_id>.in|.out
    <PREFIX>/tables/*.parquet
    <PREFIX>/shards/<NNN>/manifest.json
    <PREFIX>/runs/<cachegrind|wall|wall-replay>/<NNN>.parquet

A shard is named by its repo-relative directory (`pilot/shards/003`). PREFIX is the folder two
levels above it and may be empty. Paths inside a manifest are relative to PREFIX, so a prefix
folder can be renamed or pushed under another name without rewriting manifests.
"""

import json
from pathlib import Path, PurePosixPath

import pandas as pd

REPLAY_MACHINE = "gh-replay"
PROGRAMS_PER_SHARD = 40


def shard_prefix(shard: str) -> str:
    """Prefix folder of a shard path; empty when the shard sits at the store root."""
    parent = PurePosixPath(shard).parent.parent
    return "" if str(parent) == "." else str(parent)


def shard_name(shard: str) -> str:
    return PurePosixPath(shard).name


def in_prefix(prefix: str, path: str) -> str:
    """A manifest path as a store-root path."""
    return f"{prefix}/{path}" if prefix else path


def runs_dir(prefix: str, mode: str, machine: str) -> str:
    """Directory of runs files. Replay wall runs get their own directory because the label step
    keeps the last run per (program, input, method), so a replay beside the primary would win."""
    subdir = "wall-replay" if machine == REPLAY_MACHINE else mode
    return in_prefix(prefix, f"runs/{subdir}")


def runs_path(prefix: str, mode: str, machine: str, name: str) -> str:
    return f"{runs_dir(prefix, mode, machine)}/{name}.parquet"


def manifest_files(prefix: str, manifest: dict) -> list[str]:
    """Store-root paths of every program and input file a manifest lists."""
    files = [p["path"] for p in manifest.get("programs", [])]
    for i in manifest.get("inputs", []):
        files += [i[k] for k in ("path", "expected_path") if i.get(k)]
    return [in_prefix(prefix, f) for f in files]


def pull_patterns(shard: str) -> list[str]:
    """Patterns that fetch a whole shard: its manifest plus the prefix's programs and inputs."""
    prefix = shard_prefix(shard)
    return [f"{shard}/**", in_prefix(prefix, "programs/**"), in_prefix(prefix, "inputs/**")]


PAIR_COLUMNS = ["pair_id", "problem_id", "lang", "kind", "a", "b", "split"]


def _records(df: pd.DataFrame) -> list[dict]:
    """Rows as dicts with NaN written as null, which is what `Pair(**row)` needs for split."""
    return json.loads(df.to_json(orient="records"))


def write_shards(
    out: Path,
    programs: pd.DataFrame,
    inputs: pd.DataFrame,
    pairs: pd.DataFrame,
    name_prefix: str = "",
) -> int:
    """Write `shards/<name_prefix>NNN/manifest.json` under the prefix folder `out`; returns the shard count.

    Whole problems go to one shard, so the majority-output check never spans shards. Manifest
    keys: `programs` (program_id, lang, path, problem_id), `inputs` (problem_id, input_id, path,
    expected_path, n_bytes), `pairs` (every `Pair` field: `measure.run` builds a `Pair` from each
    row); paths are relative to `out`. A name_prefix keeps wall and replay shards beside the
    select shards, whose runs files they must not overwrite ("w" gives `runs/wall/w000.parquet`).
    """
    shards: list[list[str]] = [[]]
    count = 0
    for pid, group in programs.groupby("problem_id"):
        if count >= PROGRAMS_PER_SHARD:
            shards.append([])
            count = 0
        shards[-1].append(pid)
        count += len(group)
    for n, problem_ids in enumerate(shards):
        folder = out / "shards" / f"{name_prefix}{n:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        in_shard = programs.problem_id.isin(problem_ids)
        manifest = {
            "programs": _records(programs[in_shard][["program_id", "lang", "path", "problem_id"]]),
            "inputs": _records(inputs[inputs.problem_id.isin(problem_ids)][
                ["problem_id", "input_id", "path", "expected_path", "n_bytes"]
            ]),
            "pairs": _records(pairs[pairs.problem_id.isin(problem_ids)][PAIR_COLUMNS]),
        }
        (folder / "manifest.json").write_text(json.dumps(manifest))
    return len(shards)
