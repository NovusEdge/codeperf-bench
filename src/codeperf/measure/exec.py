import hashlib
import os
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import yaml

from codeperf.schema import REPO, Lang


@dataclass(frozen=True)
class Limits:
    timeout_s: int = 600
    mem_mb: int = 2048
    pids: int = 64
    # A program that prints in a loop must not fill the runner's RAM: past the cap it is killed.
    max_stdout_bytes: int = 64 * 1024 * 1024
    # False sends stdout to /dev/null; cachegrind and hyperfine runs never read it.
    capture_stdout: bool = True


@dataclass
class ExecResult:
    returncode: int
    stdout: bytes
    stderr_tail: str
    timed_out: bool
    wall_s: float


class Executor(Protocol):
    def run(
        self,
        argv: list[str],
        workdir: Path,
        stdin: Path | None,
        limits: Limits,
        cpu: int | None = None,
    ) -> ExecResult: ...


def load_toolchain() -> dict:
    return yaml.safe_load((REPO / "config/toolchain.yaml").read_text())


def _tail(data: bytes, n: int = 2000) -> str:
    return data[-n:].decode(errors="replace")


def _killpg(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:  # exited between the poll and the kill
        pass


def _run_capped(
    cmd: list[str], stdin_path: Path | None, limits: Limits, kill, **popen_kw
) -> ExecResult:
    """Run cmd with stdout and stderr in temp files, kill it on timeout or when stdout passes the cap.

    kill(proc) must stop the whole program, not only the wrapper process. A program killed for
    output overflow gets a non-zero return code and timed_out False, so callers record it as an error."""
    start = time.perf_counter()
    deadline = start + limits.timeout_s
    timed_out = False
    with (
        open(stdin_path, "rb") if stdin_path else open(os.devnull, "rb") as fin,
        tempfile.TemporaryFile() as fout,
        tempfile.TemporaryFile() as ferr,
    ):
        sink = fout if limits.capture_stdout else subprocess.DEVNULL
        proc = subprocess.Popen(cmd, stdin=fin, stdout=sink, stderr=ferr, **popen_kw)
        while True:
            try:
                proc.wait(timeout=max(0.0, min(0.05, deadline - time.perf_counter())))
                break
            except subprocess.TimeoutExpired:
                pass
            if time.perf_counter() >= deadline:
                timed_out = True
                kill(proc)
                proc.wait()
                break
            if limits.capture_stdout and os.fstat(fout.fileno()).st_size > limits.max_stdout_bytes:
                kill(proc)
                proc.wait()
                break
        wall_s = time.perf_counter() - start
        out = b""
        if limits.capture_stdout:
            fout.seek(0)
            out = fout.read(limits.max_stdout_bytes)
        ferr.seek(max(0, os.fstat(ferr.fileno()).st_size - 2000))
        err = ferr.read()
    return ExecResult(proc.returncode, out, _tail(err), timed_out, wall_s)


class DockerExecutor:
    """Untrusted programs run here. No -e or --env-file is ever passed, so the host
    environment cannot reach the container; the program sees only the image's own env."""

    def __init__(self, image: str):
        self.image = image

    def docker_argv(
        self,
        argv: list[str],
        workdir: Path,
        limits: Limits,
        cpu: int | None,
        name: str,
        interactive: bool = False,
    ) -> list[str]:
        a = ["docker", "run", "--rm", "--name", name, "--network", "none"]
        a += ["--memory", f"{limits.mem_mb}m", "--memory-swap", f"{limits.mem_mb}m"]
        a += [
            "--pids-limit",
            str(limits.pids),
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
        ]
        # Non-root, so files the program writes into the mounted workdir stay deletable by the host user.
        a += ["--user", f"{os.getuid()}:{os.getgid()}"]
        if cpu is not None:
            a += ["--cpuset-cpus", str(cpu)]
        if interactive:
            a += ["-i"]
        a += ["-v", f"{workdir.resolve()}:/w", "-w", "/w", self.image, *argv]
        return a

    def run(
        self,
        argv: list[str],
        workdir: Path,
        stdin: Path | None,
        limits: Limits,
        cpu: int | None = None,
    ) -> ExecResult:
        name = f"cp-{uuid.uuid4().hex[:12]}"
        cmd = self.docker_argv(
            argv, workdir, limits, cpu, name, interactive=stdin is not None
        )

        # Killing the docker client alone would leave the container running.
        def kill(proc: subprocess.Popen) -> None:
            subprocess.run(["docker", "rm", "-f", name], check=False, capture_output=True)
            proc.kill()

        return _run_capped(cmd, stdin, limits, kill)


class LocalExecutor:
    """For tests and for hosts that are already isolated (a Daytona sandbox).

    Programs run as the user who owns the checkout, so without a network namespace a program
    could send out anything that user can read. With require_isolation (the default) `run`
    refuses when the namespace is unavailable; tests and `--allow-network` opt out.
    """

    def __init__(self, require_isolation: bool = True):
        self.require_isolation = require_isolation
        self.net_isolated = False
        self._netns = self._probe_netns()
        self.net_isolated = bool(self._netns)

    @staticmethod
    def _probe_netns() -> list[str]:
        # Plain `unshare -n` needs CAP_SYS_ADMIN; `-r` maps the caller to root inside a user namespace instead.
        if not shutil.which("unshare"):
            return []
        for flags in (["-n"], ["-rn"]):
            if (
                subprocess.run(
                    ["unshare", *flags, "true"], check=False, capture_output=True
                ).returncode
                == 0
            ):
                return ["unshare", *flags]
        return []

    def run(
        self,
        argv: list[str],
        workdir: Path,
        stdin: Path | None,
        limits: Limits,
        cpu: int | None = None,
    ) -> ExecResult:
        if self.require_isolation and not self.net_isolated:
            raise RuntimeError(
                "no network namespace (unshare -n / -rn failed) and --allow-network not given: "
                "refusing to run untrusted programs with network access"
            )
        cmd = [*self._netns]
        if cpu is not None:
            cmd += ["taskset", "-c", str(cpu)]
        cmd += [
            "prlimit",
            f"--as={limits.mem_mb * 1024 * 1024}",
            f"--nproc={limits.pids}",
        ]
        cmd += ["env", "-i", "PATH=/usr/bin:/bin", *argv]
        # Own session so a timeout kills the whole process group, not just the wrapper.
        return _run_capped(
            cmd,
            stdin,
            limits,
            _killpg,
            cwd=workdir,
            start_new_session=True,
        )


def compile_cpp(src: Path, out: Path, ex: Executor) -> tuple[bool, str]:
    """Compile src into out and return (ok, sha256 of the binary). Runs in out's directory."""
    workdir = out.parent
    local_src = workdir / src.name
    if local_src.resolve() != src.resolve():
        shutil.copyfile(src, local_src)
    flags = load_toolchain()["cxxflags"].split()
    r = ex.run(
        ["g++", *flags, src.name, "-o", out.name],
        workdir,
        None,
        Limits(timeout_s=120, mem_mb=4096),
    )
    if r.returncode != 0 or r.timed_out or not out.exists():
        return False, ""
    return True, hashlib.sha256(out.read_bytes()).hexdigest()


def program_argv(lang: Lang, path: Path) -> list[str]:
    if lang == "cpp":
        return [f"./{path}"]
    # Not -I: it implies -E, which ignores PYTHONHASHSEED, so hash order would differ per run.
    # -s -S: no user site and no site-packages. -P: the workdir is not put on sys.path, so a
    # program cannot import its neighbours (inputs, other programs), as under -I.
    return ["env", "PYTHONHASHSEED=0", "python3", "-P", "-s", "-S", str(path)]


def toolchain_fingerprint(ex: Executor) -> str:
    parts = []
    with tempfile.TemporaryDirectory() as tmp:
        for tool in ("g++", "python3", "valgrind", "hyperfine"):
            r = ex.run([tool, "--version"], Path(tmp), None, Limits(timeout_s=30))
            parts.append(r.stdout.decode(errors="replace").strip())
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:12]
