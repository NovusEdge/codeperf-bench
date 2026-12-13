import argparse
import json
import logging
import os
import random
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import pandas as pd

from codeperf import layout
from codeperf.measure.cachegrind import cachegrind_argv, parse_cachegrind
from codeperf.measure.check import expected_by_majority, outputs_match
from codeperf.measure.exec import (
    DockerExecutor,
    Limits,
    LocalExecutor,
    compile_cpp,
    load_toolchain,
    program_argv,
    toolchain_fingerprint,
)
from codeperf.schema import HOME, Pair, Program, Run, TestInput

log = logging.getLogger(__name__)

CHECK_LIMITS = Limits(timeout_s=10)
CACHEGRIND_LIMITS = Limits(timeout_s=600, capture_stdout=False)
FLUSH_EVERY = 20
WALL_CORES = (1, 2, 3)
BASELINES = {"cpp": "int main() {}\n", "py": ""}
KEY = ["program_id", "input_id", "method"]


class _Sink:
    """Collects runs and rewrites `out` atomically every FLUSH_EVERY new runs."""

    def __init__(self, out: Path):
        self.out = out
        self.rows: list[dict] = (
            pd.read_parquet(out).to_dict("records") if out.exists() else []
        )
        self.done = {(r["program_id"], r["input_id"], r["method"]) for r in self.rows}
        self._unflushed = 0

    def has(self, program_id: str, input_id: str, method: str) -> bool:
        return (program_id, input_id, method) in self.done

    def add(self, run: Run) -> None:
        key = (run.program_id, run.input_id, run.method)
        if key in self.done:
            return
        self.done.add(key)
        self.rows.append(run.model_dump())
        self._unflushed += 1
        if self._unflushed >= FLUSH_EVERY:
            self.flush()

    def flush(self) -> None:
        tmp = self.out.with_suffix(self.out.suffix + ".tmp")
        pd.DataFrame(self.rows).to_parquet(tmp, index=False)
        os.replace(tmp, self.out)
        self._unflushed = 0


def _prepare(
    prog: dict, files_root: Path, workdir: Path, ex
) -> tuple[bool, str | None, Path]:
    """Copy the source into workdir and compile it if needed. Returns (ok, sha, path_to_run)."""
    src = files_root / prog["path"]
    local = workdir / f"{prog['program_id']}{src.suffix}"
    shutil.copyfile(src, local)
    if prog["lang"] != "cpp":
        return True, None, Path(local.name)
    ok, sha = compile_cpp(local, workdir / "prog.out", ex)
    return ok, sha or None, Path("prog.out")


def _run_record(prog, inp_id, method, machine, status, toolchain, sha=None, **kw):
    return Run(
        program_id=prog,
        input_id=inp_id,
        method=method,
        machine=machine,
        status=status,
        instr=kw.get("instr"),
        d1_miss=kw.get("d1_miss"),
        ll_miss=kw.get("ll_miss"),
        wall_s=None,
        binary_sha256=sha,
        toolchain=toolchain,
    )


def _check_program(prog: dict, inputs: list[dict], files_root: Path, ex, workdir: Path):
    ok, sha, run_path = _prepare(prog, files_root, workdir, ex)
    outputs: dict[str, tuple[str, bytes]] = {}
    if ok:
        for inp in inputs:
            r = ex.run(
                program_argv(prog["lang"], run_path),
                workdir,
                files_root / inp["path"],
                CHECK_LIMITS,
            )
            status = (
                "timeout" if r.timed_out else "error" if r.returncode != 0 else "ok"
            )
            outputs[inp["input_id"]] = (status, r.stdout)
    return ok, sha, run_path, outputs


def _cachegrind_one(prog, inp, run_path, files_root, ex, workdir):
    out_name = f"cg-{inp['input_id']}.out"
    r = ex.run(
        cachegrind_argv(program_argv(prog["lang"], run_path), out_name),
        workdir,
        files_root / inp["path"],
        CACHEGRIND_LIMITS,
    )
    out_file = workdir / out_name
    if r.timed_out:
        return "timeout", {}
    if r.returncode != 0 or not out_file.exists():
        return "error", {}
    return "ok", parse_cachegrind(out_file)


def _baselines(ex, sink: _Sink, machine: str, toolchain: str) -> None:
    for lang, text in BASELINES.items():
        pid = f"__baseline_{lang}__"
        if sink.has(pid, "__empty__", "cachegrind"):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            suffix = ".cpp" if lang == "cpp" else ".py"
            src = workdir / f"base{suffix}"
            src.write_text(text)
            prog = {"program_id": pid, "lang": lang, "path": src.name}
            ok, sha, run_path = _prepare(prog, workdir, workdir, ex)
            status, counts = (
                _cachegrind_one(
                    prog,
                    {"input_id": "__empty__", "path": os.devnull},
                    run_path,
                    Path("/"),
                    ex,
                    workdir,
                )
                if ok
                else ("compile_error", {})
            )
        sink.add(
            _run_record(
                pid,
                "__empty__",
                "cachegrind",
                machine,
                status,
                toolchain,
                sha,
                **counts,
            )
        )
        log.info("%s %s", pid, status)


def _cachegrind_problem(
    problem_programs, inputs, files_root, ex, sink, workers, machine, toolchain
):
    """Check every program on every input, then cachegrind the correct ones."""
    by_input = {i["input_id"]: i for i in inputs}
    with tempfile.TemporaryDirectory() as tmp:
        workdirs = {}
        for p in problem_programs:
            workdirs[p["program_id"]] = Path(tmp) / p["program_id"]
            workdirs[p["program_id"]].mkdir()
        with ThreadPoolExecutor(workers) as pool:
            checks = list(
                pool.map(
                    lambda p: _check_program(
                        p, inputs, files_root, ex, workdirs[p["program_id"]]
                    ),
                    problem_programs,
                )
            )
        expected: dict[str, bytes | None] = {}
        for inp in inputs:
            if inp.get("expected_path"):
                expected[inp["input_id"]] = (
                    files_root / inp["expected_path"]
                ).read_bytes()
            else:
                got = {
                    p["program_id"]: c[3][inp["input_id"]][1]
                    for p, c in zip(problem_programs, checks)
                    if c[3].get(inp["input_id"], ("", b""))[0] == "ok"
                }
                expected[inp["input_id"]] = expected_by_majority(got)

        todo = []
        for p, (ok, sha, run_path, outputs) in zip(problem_programs, checks):
            pid = p["program_id"]
            if not ok:
                for inp in inputs:
                    sink.add(
                        _run_record(
                            pid,
                            inp["input_id"],
                            "check",
                            machine,
                            "compile_error",
                            toolchain,
                        )
                    )
                log.info("%s compile_error", pid)
                continue
            for inp in inputs:
                iid = inp["input_id"]
                status, stdout = outputs[iid]
                want = expected[iid]
                if status == "ok":
                    if want is None:
                        continue  # nothing to judge against; no row, the label step counts it as missing
                    status = "ok" if outputs_match(stdout, want) else "wrong"
                sink.add(
                    _run_record(pid, iid, "check", machine, status, toolchain, sha)
                )
                if status == "ok" and not sink.has(pid, iid, "cachegrind"):
                    todo.append((p, by_input[iid], run_path, sha))
            log.info("%s checked", pid)

        def cg(item):
            p, inp, run_path, sha = item
            status, counts = _cachegrind_one(
                p, inp, run_path, files_root, ex, workdirs[p["program_id"]]
            )
            return p["program_id"], inp["input_id"], sha, status, counts

        with ThreadPoolExecutor(workers) as pool:
            for pid, iid, sha, status, counts in pool.map(cg, todo):
                sink.add(
                    _run_record(
                        pid,
                        iid,
                        "cachegrind",
                        machine,
                        status,
                        toolchain,
                        sha,
                        **counts,
                    )
                )
                log.info("%s %s", pid, status)


def _wall(manifest, files_root, ex, sink, machine, toolchain, pairs_limit=None):
    from codeperf.measure.walltime import measure_wall_pair  # Task 8

    programs = {
        p["program_id"]: Program(
            program_id=p["program_id"],
            problem_id=p["problem_id"],
            lang=p["lang"],
            source=p.get("source", "codenet"),
            user_hash=None,
            submitted_at=None,
            judge_cpu_ms=None,
            path=p["path"],
            n_bytes=0,
            n_lines=0,
        )
        for p in manifest["programs"]
    }
    inputs_by_problem: dict[str, list[TestInput]] = {}
    for i in manifest["inputs"]:
        inputs_by_problem.setdefault(i["problem_id"], []).append(
            TestInput(
                problem_id=i["problem_id"],
                input_id=i["input_id"],
                path=i["path"],
                expected_path=None,
                n_bytes=i["n_bytes"],
            )
        )
    rng = random.Random(0)
    for n, raw in enumerate(manifest["pairs"][:pairs_limit]):
        pair = Pair(**raw)
        inputs = inputs_by_problem.get(pair.problem_id, [])
        if all(
            sink.has(pid, i.input_id, "wall")
            for pid in (pair.a, pair.b)
            for i in inputs
        ):
            continue
        cpu = WALL_CORES[n % len(WALL_CORES)]
        for run in measure_wall_pair(
            pair,
            programs,
            inputs,
            ex,
            cpu,
            rng,
            root=files_root,
            machine=machine,
            toolchain=toolchain,
        ):
            sink.add(run)
        log.info("%s measured", pair.pair_id)


def run_shard(
    manifest: Path,
    files_root: Path,
    mode: Literal["cachegrind", "wall"],
    ex,
    out: Path,
    workers: int = 4,
    machine: str = "gh",
    pairs_limit: int | None = None,
) -> Path:
    m = json.loads(Path(manifest).read_text())
    sink = _Sink(Path(out))
    toolchain = toolchain_fingerprint(ex)
    try:
        if mode == "wall":
            _wall(m, files_root, ex, sink, machine, toolchain, pairs_limit)
        else:
            _baselines(ex, sink, machine, toolchain)
            skip = set(m.get("multi_answer", []))
            problems: dict[str, list[dict]] = {}
            for p in m["programs"]:
                if p["problem_id"] not in skip:
                    problems.setdefault(p["problem_id"], []).append(p)
            for pid, progs in problems.items():
                inputs = [i for i in m["inputs"] if i["problem_id"] == pid]
                _cachegrind_problem(
                    progs, inputs, files_root, ex, sink, workers, machine, toolchain
                )
    finally:
        if sink.rows:
            sink.flush()
    log.info("shard done: %d runs", len(sink.rows))
    return Path(out)


def resolve_machine(mode: str, executor: str, machine: str | None) -> str:
    """Wall runs on GitHub (docker executor) are always the replay: `machine=gh` would write them
    to `runs/wall`, the Daytona directory, and resume from or mix with the primary timings."""
    if mode == "cachegrind":
        return machine or "gh"
    if executor == "docker":
        return layout.REPLAY_MACHINE
    if machine == "gh":
        raise ValueError("wall runs on a local executor are Daytona runs; machine=gh is for cachegrind")
    return machine or "daytona"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--shard",
        required=True,
        help="shard directory relative to the store root, e.g. pilot/shards/003; "
        "it holds manifest.json, whose paths are relative to the same root",
    )
    ap.add_argument("--mode", choices=["cachegrind", "wall"], required=True)
    ap.add_argument("--executor", choices=["docker", "local"], required=True)
    ap.add_argument("--image", help="image digest, sha256:...")
    ap.add_argument(
        "--store",
        help="HF dataset repo. Without it the shard is read from $CODEPERF_HOME "
        "and nothing is pulled or pushed (Daytona launcher)",
    )
    ap.add_argument("--prefix", help="where runs/ lives in the store; default: two levels above the shard")
    ap.add_argument("--machine")
    ap.add_argument(
        "--allow-network",
        action="store_true",
        help="local executor: run programs even when no network namespace is available",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pairs-limit", type=int, help="wall mode: only the first N pairs of the manifest")
    ap.add_argument("--out", type=Path, help="directory for the runs parquet")
    ap.add_argument(
        "--stage",
        choices=["all", "pull", "run", "push"],
        default="all",
        help="the workflow runs the stages as separate steps so HF_TOKEN reaches only pull and push",
    )
    ap.add_argument("--work", type=Path, help="directory shared by the stages")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    machine = resolve_machine(a.mode, a.executor, a.machine)
    name = layout.shard_name(a.shard)
    files_prefix = layout.shard_prefix(a.shard)
    runs_prefix = a.prefix.strip("./") if a.prefix is not None else files_prefix
    run_path = layout.runs_path(runs_prefix, a.mode, machine, name)

    with tempfile.TemporaryDirectory() as tmp:
        work = a.work or Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        pulled = work / "pull"
        root = pulled if a.store else HOME
        manifest = root / a.shard / "manifest.json"
        out_dir = a.out or work
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{name}.parquet"

        if a.store and a.stage in ("all", "pull"):
            from codeperf.store import Store

            store = Store(a.store)
            store.pull([f"{a.shard}/**"], pulled)
            files = layout.manifest_files(files_prefix, json.loads(manifest.read_text()))
            store.pull(files, pulled)
            if store.exists(run_path):  # a rerun resumes from the pushed file
                store.pull([run_path], work / "prev")
                shutil.copyfile(work / "prev" / run_path, out)
        if a.stage in ("all", "run"):
            if a.executor == "docker":
                image = load_toolchain()["image"]
                ex = DockerExecutor(f"{image}@{a.image}" if a.image else image)
            else:
                ex = LocalExecutor(require_isolation=not a.allow_network)
            limit = {"pairs_limit": a.pairs_limit} if a.pairs_limit else {}
            run_shard(
                manifest, root / files_prefix, a.mode, ex, out, workers=a.workers, machine=machine, **limit
            )
        if a.store and a.stage in ("all", "push"):
            if not out.exists():
                log.info("no runs file to push")
                return
            from codeperf.store import Store

            Store(a.store).push(out, run_path, f"runs {a.mode} {machine} {name}")


if __name__ == "__main__":
    main()
