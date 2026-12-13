import json
import shlex
import shutil
import tempfile
from pathlib import Path

from codeperf.measure.exec import (
    Executor,
    Limits,
    compile_cpp,
    program_argv,
    toolchain_fingerprint,
)
from codeperf.schema import Pair, Program, Run, TestInput


def hyperfine_argv(
    cmd_first: str,
    cmd_second: str,
    input_path: str,
    cpu: int,
    json_out: str,
    warmup: int = 2,
    runs: int = 10,
) -> list[str]:
    # -N skips the intermediate shell, whose start-up would be timed with every run.
    return [
        "taskset",
        "-c",
        str(cpu),
        "hyperfine",
        "-N",
        "--warmup",
        str(warmup),
        "--runs",
        str(runs),
        "--input",
        input_path,
        "--output",
        "null",
        "--export-json",
        json_out,
        cmd_first,
        cmd_second,
    ]


def parse_hyperfine(path: Path) -> list[list[float]]:
    results = json.loads(Path(path).read_text())["results"]
    return [[float(t) for t in r["times"]] for r in results]


def _prepare(
    prog: Program, root: Path, ex: Executor
) -> tuple[str | None, str | None]:
    """Return (command string, binary sha256), or (None, None) when it does not build."""
    src = root / prog.path
    if prog.lang == "py":
        return shlex.join(program_argv("py", Path(prog.path))), None
    out = src.with_suffix(".bin")
    ok, sha = compile_cpp(src, out, ex)
    if not ok:
        return None, None
    return shlex.join(program_argv("cpp", out.relative_to(root))), sha


def _runs(prog_id, input_id, status, machine, toolchain, times=None, sha=None) -> Run:
    return Run(
        program_id=prog_id,
        input_id=input_id,
        method="wall",
        machine=machine,
        status=status,
        instr=None,
        d1_miss=None,
        ll_miss=None,
        wall_s=times,
        binary_sha256=sha,
        toolchain=toolchain,
    )


def measure_wall_pair(
    pair: Pair,
    programs: dict,
    inputs: list[TestInput],
    ex: Executor,
    cpu: int,
    rng,
    root: Path = Path("."),
    machine: str = "local",
    toolchain: str | None = None,
) -> list[Run]:
    """Time A and B back to back on each input, in a random order per pair.

    One hyperfine call per input times both programs, so both see the same machine state.
    A hyperfine failure on an input yields "error" runs for both programs, because a
    non-zero exit cannot be attributed to one of the two.
    """
    root = Path(root)
    toolchain = toolchain or toolchain_fingerprint(ex)
    first, second = (pair.a, pair.b) if rng.random() < 0.5 else (pair.b, pair.a)
    prepared = {pid: _prepare(programs[pid], root, ex) for pid in (first, second)}
    runs: list[Run] = []
    scratch = Path(tempfile.mkdtemp(dir=root, prefix=".hf-"))
    try:
        for inp in inputs:
            broken = [pid for pid in prepared if prepared[pid][0] is None]
            if broken:
                runs += [
                    _runs(
                        pid,
                        inp.input_id,
                        "compile_error" if pid in broken else "error",
                        machine,
                        toolchain,
                    )
                    for pid in prepared
                ]
                continue
            out = scratch / f"{inp.input_id}.json"
            argv = hyperfine_argv(
                prepared[first][0],
                prepared[second][0],
                inp.path,
                cpu,
                str(out.relative_to(root)),
            )
            r = ex.run(argv, root, None, Limits(timeout_s=900, capture_stdout=False))
            if r.returncode != 0 or r.timed_out or not out.exists():
                status = "timeout" if r.timed_out else "error"
                runs += [
                    _runs(pid, inp.input_id, status, machine, toolchain)
                    for pid in (first, second)
                ]
                continue
            times = parse_hyperfine(out)
            for pid, t in zip((first, second), times):
                runs.append(
                    _runs(
                        pid, inp.input_id, "ok", machine, toolchain, t, prepared[pid][1]
                    )
                )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return runs

