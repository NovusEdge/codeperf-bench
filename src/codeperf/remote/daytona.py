"""Wall-time shards on Daytona sandboxes.

Toolchain paths, recorded per shard in the ledger as `toolchain_path`:
- "registry": the sandbox boots from the pinned GHCR image. The package is private unless the
  owner makes it public, so a credential (GHCR_USER and GHCR_TOKEN, read-only packages scope)
  is registered with Daytona first.
- "script": no credential. The sandbox boots from the same pinned python base image as
  docker/Dockerfile and installs the other tools by script, then checks every version against
  config/toolchain.yaml and fails the shard on a mismatch (plan open question 8).

The SDK is used through `_Client`/`_Sandbox` only, so tests replace `_client()` and never import it.
"""

import json
import logging
import os
import shlex
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from codeperf.measure.exec import load_toolchain
from codeperf.schema import REPO

log = logging.getLogger(__name__)

SANDBOX_CPU_CORES = 2  # Daytona counts 1 core as 2 vCPUs, so this is the plan's 4 vCPU
SANDBOX_MEM_GIB = 8
SANDBOX_USER_DIR = "~/codeperf"
DATA_DIR = "~/codeperf-data"
PYTHON_BASE = "python:3.13.14-slim-trixie"


def toolchain_image() -> str:
    tc = load_toolchain()
    return f"{tc['image']}@{tc['digest']}"


def install_script(tc: dict | None = None) -> str:
    """Installs the toolchain on the pinned python base and fails unless versions match."""
    tc = tc or load_toolchain()
    v = tc["versions"]
    gcc_upstream, _, gcc_pkg = v["gcc"].partition(" ")
    checks = [
        ("g++ --version", gcc_upstream),
        ("g++ --version", gcc_pkg.strip("()")),
        ("python3 --version", f"Python {v['python']}"),
        ("valgrind --version", f"valgrind-{v['valgrind']}"),
        ("hyperfine --version", f"hyperfine {v['hyperfine']}"),
        ("uv --version", f"uv {v['uv']}"),
    ]
    lines = [
        "set -eu",
        'SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo',
        "$SUDO apt-get update -qq",
        "$SUDO apt-get install -y -qq --no-install-recommends g++ valgrind hyperfine util-linux",
        # The sandbox is throwaway; pip is the one installer the python base image has for uv.
        f"$SUDO python3 -m pip install -q uv=={v['uv']}",
    ]
    lines += [f"{c} | grep -qF {shlex.quote(want)}" for c, want in checks]
    return "\n".join(lines)


class _Sandbox:
    def __init__(self, raw, client):
        self._raw = raw
        self._client = client

    def exec(self, cmd: str, env: dict | None = None):
        r = self._raw.exec(cmd, env=env or None, timeout=3600)
        if r.exit_code not in (0, None):
            tail = (r.stderr or r.stdout or "")[-500:]
            raise RuntimeError(f"exit {r.exit_code}: {tail}")
        return r.stdout

    def upload(self, local: Path, remote: str) -> None:
        self._raw.fs.upload_file(str(local), remote)


class _Client:
    def __init__(self):
        from daytona import Daytona

        self._d = Daytona().v2  # DAYTONA_API_KEY from the environment

    def create(self, image: str, toolchain: str, registry_login: dict | None) -> _Sandbox:
        from daytona.v2 import ImageBuilder, Resources

        res = Resources(
            cpu=SANDBOX_CPU_CORES,
            cpu_max=SANDBOX_CPU_CORES,
            memory=SANDBOX_MEM_GIB,
            memory_max=SANDBOX_MEM_GIB,
        )
        if toolchain == "registry":
            if registry_login:
                self._d.registries.set(
                    image.split("/")[0], kind="ghcr", **registry_login
                )
            builder = ImageBuilder.from_registry(image)
        else:
            builder = ImageBuilder.from_registry(PYTHON_BASE)
        return _Sandbox(self._d.create_from_build(builder, resources=res), self)

    def delete(self, sb: _Sandbox) -> None:
        self._d.delete(sb._raw)


def _client() -> _Client:
    return _Client()


def _registry_login() -> dict | None:
    user, token = os.environ.get("GHCR_USER"), os.environ.get("GHCR_TOKEN")
    return {"username": user, "password": token} if user and token else None


def _ledger_hours(ledger: Path) -> float:
    if not ledger.exists():
        return 0.0
    return sum(
        json.loads(line).get("hours", 0.0)
        for line in ledger.read_text().splitlines()
        if line.strip()
    )


class _Budget:
    """Ledger total plus the elapsed time of sandboxes still running, under one lock."""

    def __init__(self, ledger: Path, cap_hours: float):
        self.ledger, self.cap_hours = ledger, cap_hours
        self._lock = threading.Lock()
        self._live: dict[int, float] = {}

    def start(self, key: int) -> None:
        with self._lock:
            now = time.monotonic()
            running = sum((now - t0) / 3600 for t0 in self._live.values())
            if _ledger_hours(self.ledger) + running >= self.cap_hours:
                raise SystemExit(
                    f"Daytona cap of {self.cap_hours} sandbox-hours reached; stop and ask"
                )
            self._live[key] = now

    def finish(self, key: int, record: dict) -> None:
        with self._lock:
            hours = (time.monotonic() - self._live.pop(key)) / 3600
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger.open("a") as f:
                f.write(json.dumps({**record, "hours": round(hours, 4)}) + "\n")


def _git_archive() -> Path:
    out = Path(tempfile.mkdtemp(prefix="cp-src-")) / "codeperf.tar"
    subprocess.run(
        ["git", "archive", "--format=tar", "HEAD", "-o", str(out)], cwd=REPO, check=True
    )
    return out


def _wait_done(sb, rc_file: str, log_file: str, timeout_h: float, poll_s: float) -> None:
    deadline = time.monotonic() + timeout_h * 3600
    while time.monotonic() < deadline:
        out = (sb.exec(f"cat {rc_file} 2>/dev/null || true") or "").strip()
        if out:
            if out != "0":
                tail = sb.exec(f"tail -n 20 {log_file}") or ""
                raise RuntimeError(f"measure.run exited {out}: {tail[-500:]}")
            return
        time.sleep(poll_s)
    raise TimeoutError(f"shard did not finish within {timeout_h} h")


def _run_one(
    sb,
    shard: str,
    repo: str,
    archive: Path,
    run_prefix: str,
    machine: str,
    pull_patterns: list[str],
    shard_timeout_h: float,
    poll_s: float,
    script_mode: bool,
) -> None:
    token = {"HF_TOKEN": os.environ["HF_TOKEN"]}
    sb.upload(archive, "/tmp/codeperf.tar")
    if script_mode:
        sb.exec(install_script())
    sb.exec(
        f"mkdir -p {SANDBOX_USER_DIR} {DATA_DIR} && tar -xf /tmp/codeperf.tar -C {SANDBOX_USER_DIR}"
        f" && cd {SANDBOX_USER_DIR} && uv sync --no-dev"
    )
    out = f"{DATA_DIR}/{run_prefix}/{shard}"
    pull = " ".join(f"--pattern {shlex.quote(p.format(shard=shard))}" for p in pull_patterns)
    sb.exec(
        f"cd {SANDBOX_USER_DIR} && uv run python -m codeperf.remote.shard_io pull"
        f" --repo {shlex.quote(repo)} --local {DATA_DIR} {pull}",
        env=token,
    )
    rc, log_file = "/tmp/measure.rc", "/tmp/measure.log"
    # Backgrounded and polled, so no single call outlives the SDK's request timeouts.
    sb.exec(
        f"cd {SANDBOX_USER_DIR} && export CODEPERF_HOME={DATA_DIR} && nohup sh -c "
        + shlex.quote(
            f"uv run python -m codeperf.measure.run --mode wall --executor local"
            f" --shard {shlex.quote(shard)} --out {out} --machine {machine};"
            f" echo $? > {rc}"
        )
        + f" > {log_file} 2>&1 &"
    )
    _wait_done(sb, rc, log_file, shard_timeout_h, poll_s)
    sb.exec(
        f"cd {SANDBOX_USER_DIR} && uv run python -m codeperf.remote.shard_io push"
        f" --repo {shlex.quote(repo)} --local {out} --remote {run_prefix}/{shard}",
        env=token,
    )


def run_wall_shards(
    shards: list[str],
    image: str,
    store_repo: str,
    max_parallel: int = 6,
    cap_hours: float = 40.0,
    ledger: Path = Path("daytona-ledger.jsonl"),
    toolchain: str = "auto",
    run_prefix: str = "runs/wall",
    machine: str = "daytona",
    pull_patterns: list[str] | None = None,
    shard_timeout_h: float = 4.0,
    poll_s: float = 30.0,
) -> None:
    """Measure each shard in its own sandbox; the sandbox is deleted whatever happens.

    toolchain: "registry" boots `image`; "script" installs by script; "auto" picks registry
    when GHCR_USER and GHCR_TOKEN are set, else script. Results go to `run_prefix/<shard>` in
    the store; use a different `run_prefix` and `machine` for replay runs so they never share
    a directory with primary runs (the label step lets the last run win).
    """
    if toolchain not in ("auto", "registry", "script"):
        raise ValueError(f"unknown toolchain mode {toolchain!r}")
    login = _registry_login()
    mode = toolchain if toolchain != "auto" else ("registry" if login else "script")
    patterns = pull_patterns or ["{shard}/*", "programs/**", "inputs/**"]
    budget = _Budget(Path(ledger), cap_hours)
    client = _client()
    archive = _git_archive()

    def one(i: int, shard: str) -> None:
        budget.start(i)
        sb = None
        try:
            sb = client.create(image=image, toolchain=mode, registry_login=login)
            _run_one(
                sb, shard, store_repo, archive, run_prefix, machine, patterns,
                shard_timeout_h, poll_s, mode == "script",
            )  # fmt: skip
        finally:
            try:
                if sb is not None:
                    client.delete(sb)
            finally:
                record = {"shard": shard, "toolchain_path": mode, "image": image}
                budget.finish(i, record)
                log.info("shard %s done via %s toolchain", shard, mode)

    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        futures = [pool.submit(one, i, s) for i, s in enumerate(shards)]
        errors = [f.exception() for f in futures]
    for e in errors:
        if e is not None:
            raise e

