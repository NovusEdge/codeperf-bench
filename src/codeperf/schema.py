import os
from pathlib import Path
from typing import Literal

import pandas as pd
import yaml
from pydantic import BaseModel, model_validator

REPO = Path(__file__).resolve().parents[2]
HOME = Path(
    os.environ.get(
        "CODEPERF_HOME",
        "/home/novusedge/research_notes/small-specialist-models/codeperf-data/",
    )
)

Lang = Literal["cpp", "py"]


def load_thresholds() -> dict:
    return yaml.safe_load((REPO / "config/thresholds.yaml").read_text())


class Program(BaseModel):
    program_id: str
    problem_id: str
    lang: Lang
    source: Literal["codenet", "pie", "fresh"]
    user_hash: str | None
    submitted_at: int | None
    judge_cpu_ms: int | None
    path: str
    # Counted on the comment-stripped source, which is what the models and the metadata gate see.
    n_bytes: int
    n_lines: int


class TestInput(BaseModel):
    __test__ = False  # pytest would otherwise try to collect this as a test class

    problem_id: str
    input_id: str
    path: str
    expected_path: str | None
    n_bytes: int


class Run(BaseModel):
    program_id: str
    input_id: str
    method: Literal["check", "cachegrind", "wall"]
    machine: str
    status: Literal["ok", "wrong", "timeout", "error", "compile_error"]
    instr: int | None
    d1_miss: int | None
    ll_miss: int | None
    wall_s: list[float] | None
    binary_sha256: str | None
    toolchain: str


class Pair(BaseModel):
    pair_id: str
    problem_id: str
    lang: Lang
    kind: Literal["same_user", "diff_user", "fresh"]
    a: str
    b: str
    split: Literal["dev", "test"] | None

    @model_validator(mode="after")
    def _distinct_programs(self):
        if self.a == self.b:
            raise ValueError("a pair needs two different programs")
        return self


class PairLabel(BaseModel):
    """Ratios are A over B, so a ratio above 1 means B is faster."""

    pair_id: str
    status: Literal["kept", "noisy", "dropped"]
    reason: str
    instr_ratio: float | None
    wall_ratio: float | None
    wall_lo: float | None
    wall_hi: float | None
    faster: Literal["A", "B"] | None
    gap_bucket: Literal["1.2-2", "2-5", ">5"] | None
    ll_miss_ratio: float | None


def _table_path(name: str, root: Path) -> Path:
    return root / f"{name}.parquet"


def read_table(name: str, root: Path = HOME) -> pd.DataFrame:
    return pd.read_parquet(_table_path(name, root))


def write_table(df: pd.DataFrame, name: str, root: Path = HOME) -> Path:
    path = _table_path(name, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp)
    tmp.replace(path)
    return path
