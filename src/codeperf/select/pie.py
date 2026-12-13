import re
import tarfile
import zipfile
from pathlib import Path

import numpy as np

from codeperf.schema import TestInput

# Layout from the PIE README (`data/codenet/public_test_cases/<problem>/input.N.txt`).
# Not checked against the real archive: the Drive file was never downloaded on the laptop.
_MEMBER = re.compile(r"(?:^|/)(p\d+)/(input|output)\.(\d+)\.txt$")
FIRST_LINE_CHARS = 200
OTHER_INPUTS = 3


class PieTests:
    """Random-access view of the PIE public test case archive (zip or tar), without unpacking it."""

    def __init__(self, path: Path):
        self._zip = zipfile.ZipFile(path) if zipfile.is_zipfile(path) else None
        # Held open for the object's life: members are read on demand after indexing.
        self._tar = None if self._zip else tarfile.open(path, "r:*")  # noqa: SIM115
        self._names: dict[tuple[str, str, str], str] = {}
        self._sizes: dict[tuple[str, str, str], int] = {}
        entries = (
            [(i.filename, i.file_size) for i in self._zip.infolist()]
            if self._zip
            else [(m.name, m.size) for m in self._tar if m.isfile()]
        )
        for name, size in entries:
            m = _MEMBER.search(name)
            if m:
                key = (m[1], m[2], m[3])
                self._names[key], self._sizes[key] = name, size

    def input_sizes(self) -> dict[str, dict[str, int]]:
        """problem_id -> {input_id: input bytes}; input_id is `<problem>_<N>`."""
        out: dict[str, dict[str, int]] = {}
        for (pid, kind, n), size in self._sizes.items():
            if kind == "input":
                out.setdefault(pid, {})[f"{pid}_{n}"] = size
        return out

    def read(self, input_id: str, kind: str) -> bytes | None:
        pid, n = input_id.rsplit("_", 1)
        name = self._names.get((pid, kind, n))
        if name is None:
            return None
        if self._zip:
            return self._zip.read(name)
        return self._tar.extractfile(name).read()


def choose_inputs(test_sizes: dict[str, int], k_max: int = 5) -> list[str]:
    """The largest input plus up to three others spread across the size order, smallest included."""
    ranked = sorted(test_sizes, key=lambda t: (test_sizes[t], t))
    largest, rest = ranked[-1], ranked[:-1]
    n_other = min(OTHER_INPUTS, k_max - 1, len(rest))
    if n_other == 0:
        return [largest]
    positions = np.unique(np.linspace(0, len(rest) - 1, n_other).round().astype(int))
    return [largest, *(rest[i] for i in positions)]


def input_desc(path: Path) -> str:
    data = Path(path).read_bytes()
    n_lines = data.count(b"\n") + (not data.endswith(b"\n") and bool(data))
    first = data.split(b"\n", 1)[0].decode(errors="replace").rstrip("\r")
    return f"{len(data)} bytes, {n_lines} lines, first line: {first[:FIRST_LINE_CHARS]}"


def extract_inputs(
    tests: PieTests, chosen: dict[str, list[str]], out_dir: Path
) -> list[TestInput]:
    """Writes inputs/<problem>/<id>.in (and .out when the archive has one); paths are relative to out_dir."""
    rows = []
    for pid, input_ids in chosen.items():
        folder = Path(out_dir) / "inputs" / pid
        folder.mkdir(parents=True, exist_ok=True)
        for input_id in input_ids:
            data = tests.read(input_id, "input")
            (folder / f"{input_id}.in").write_bytes(data)
            expected = tests.read(input_id, "output")
            expected_path = None
            if expected is not None:
                (folder / f"{input_id}.out").write_bytes(expected)
                expected_path = f"inputs/{pid}/{input_id}.out"
            rows.append(
                TestInput(
                    problem_id=pid,
                    input_id=input_id,
                    path=f"inputs/{pid}/{input_id}.in",
                    expected_path=expected_path,
                    n_bytes=len(data),
                )
            )
    return rows
