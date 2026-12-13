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

import argparse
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

from codeperf import layout
from codeperf.measure.exec import load_toolchain
from codeperf.schema import HOME, REPO
from codeperf.store import Store

log = logging.getLogger(__name__)

SANDBOX_CPU_CORES = 2  # Daytona counts 1 core as 2 vCPUs, so this is the plan's 4 vCPU
SANDBOX_MEM_GIB = 8
SANDBOX_USER_DIR = "~/codeperf"
DATA_DIR = "~/codeperf-data"
SANDBOX_LABEL = {"codeperf": "wall"}
# A sandbox needs a network namespace for the untrusted programs; check before paying for the pull.
NETNS_CHECK = "unshare -n true || unshare -rn true"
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

    def download(self, remote: str, local: Path) -> None:
        self._raw.fs.download_file(remote, str(local))

    @property
    def id(self) -> str:
        return self._raw.id


class _Client:
    def __init__(self):
        from daytona import Daytona

        self._d = Daytona().v2  # DAYTONA_API_KEY from the environment

    def create(
        self, image: str, toolchain: str, registry_login: dict | None, ttl_s: int | None = None
    ) -> _Sandbox:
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
        # The server deletes the sandbox at ttl_s even if the launcher died, so a crash cannot leave
        # one billing; labels let `cleanup` find stragglers.
        policy = {"timeout_seconds": ttl_s, "on_timeout": "delete"} if ttl_s else None
        raw = self._d.create_from_build(
            builder, resources=res, labels=SANDBOX_LABEL, lifecycle_policy=policy
        )
        return _Sandbox(raw, self)

    def delete(self, sb: _Sandbox) -> None:
        self._d.delete(sb._raw)

    def delete_labelled(self) -> int:
        deleted, cursor = 0, None
        while True:
            page = self._d.list(cursor=cursor, limit=100)
            for raw in page.items:
                if (raw.labels or {}).get("codeperf") == SANDBOX_LABEL["codeperf"]:
                    self._d.delete(raw)
                    deleted += 1
            cursor = page.next_cursor
            if cursor is None:
                return deleted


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


class CapReached(RuntimeError):
    pass


class _Budget:
    """Ledger total plus the elapsed time of sandboxes still running, under one lock."""

    def __init__(self, ledger: Path, cap_hours: float):
        self.ledger, self.cap_hours = ledger, cap_hours
        self._lock = threading.Lock()
        self._live: dict[int, float] = {}

    def _spent(self) -> float:
        now = time.monotonic()
        return _ledger_hours(self.ledger) + sum((now - t0) / 3600 for t0 in self._live.values())

    def _append(self, record: dict) -> None:
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def start(self, key: int) -> None:
        with self._lock:
            if self._spent() >= self.cap_hours:
                raise SystemExit(
                    f"Daytona cap of {self.cap_hours} sandbox-hours reached; stop and ask"
                )
            self._live[key] = time.monotonic()

    def created(self, record: dict) -> None:
        """A zero-hour line written at create, so a sandbox orphaned by a crash is still on record."""
        with self._lock:
            self._append({**record, "event": "start"})

    def over_cap(self) -> bool:
        with self._lock:
            return self._spent() >= self.cap_hours

    def finish(self, key: int, record: dict) -> None:
        with self._lock:
            hours = (time.monotonic() - self._live.pop(key)) / 3600
            self._append({**record, "hours": round(hours, 4)})


def _git_archive() -> Path:
    out = Path(tempfile.mkdtemp(prefix="cp-src-")) / "codeperf.tar"
    subprocess.run(
        ["git", "archive", "--format=tar", "HEAD", "-o", str(out)], cwd=REPO, check=True
    )
    return out


def _wait_done(
    sb, rc_file: str, log_file: str, timeout_h: float, poll_s: float, budget: "_Budget | None" = None
) -> None:
    deadline = time.monotonic() + timeout_h * 3600
    while time.monotonic() < deadline:
        if budget is not None and budget.over_cap():
            raise CapReached(f"Daytona cap of {budget.cap_hours} sandbox-hours reached mid-shard")
        out = (sb.exec(f"cat {rc_file} 2>/dev/null || true") or "").strip()
        if out:
            if out != "0":
                tail = sb.exec(f"tail -n 20 {log_file}") or ""
                raise RuntimeError(f"measure.run exited {out}: {tail[-500:]}")
            return
        time.sleep(poll_s)
    raise TimeoutError(f"shard did not finish within {timeout_h} h")


def _push_runs(repo: str, local: Path, remote: str) -> None:
    Store(repo).push(local, remote, f"wall-time runs {remote}")


def _run_one(
    sb,
    shard: str,
    repo: str,
    archive: Path,
    machine: str,
    shard_timeout_h: float,
    poll_s: float,
    script_mode: bool,
    budget: "_Budget | None" = None,
    pairs_limit: int | None = None,
    allow_network: bool = False,
) -> None:
    """Pull with a read-only token, measure, then download the runs file; the laptop pushes it.

    The write token never enters the sandbox: programs run as the user who owns the checkout, so
    anything that runs after them with a token in its env could be made to send it out. The read
    token is on the pull step only, which finishes before any untrusted program starts.
    """
    pull_token = {"HF_TOKEN": os.environ["HF_READ_TOKEN"]}
    sb.upload(archive, "/tmp/codeperf.tar")
    if script_mode:
        sb.exec(install_script())
    sb.exec(
        f"mkdir -p {SANDBOX_USER_DIR} {DATA_DIR} && tar -xf /tmp/codeperf.tar -C {SANDBOX_USER_DIR}"
        f" && cd {SANDBOX_USER_DIR} && uv sync --no-dev --frozen"
    )
    if not allow_network:
        sb.exec(NETNS_CHECK)  # fails the shard before the pull when programs could not be isolated
    name = layout.shard_name(shard)
    out = f"{DATA_DIR}/out/{name}"
    prefix = layout.shard_prefix(shard)
    pull = " ".join(f"--pattern {shlex.quote(p)}" for p in layout.pull_patterns(shard))
    sb.exec(
        f"cd {SANDBOX_USER_DIR} && uv run python -m codeperf.remote.shard_io pull"
        f" --repo {shlex.quote(repo)} --local {DATA_DIR} {pull}",
        env=pull_token,
    )
    rc, log_file = "/tmp/measure.rc", "/tmp/measure.log"
    extra = (f" --pairs-limit {pairs_limit}" if pairs_limit else "") + (" --allow-network" if allow_network else "")
    # Backgrounded and polled, so no single call outlives the SDK's request timeouts.
    sb.exec(
        f"cd {SANDBOX_USER_DIR} && export CODEPERF_HOME={DATA_DIR} && nohup sh -c "
        + shlex.quote(
            f"uv run python -m codeperf.measure.run --mode wall --executor local"
            f" --shard {shlex.quote(shard)} --out {out} --machine {machine}{extra};"
            f" echo $? > {rc}"
        )
        + f" > {log_file} 2>&1 &"
    )
    _wait_done(sb, rc, log_file, shard_timeout_h, poll_s, budget)
    home = (sb.exec("echo $HOME") or "").strip()
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / f"{name}.parquet"
        sb.download(f"{out.replace('~', home, 1)}/{name}.parquet", local)
        _push_runs(repo, local, layout.runs_path(prefix, "wall", machine, name))


def run_wall_shards(
    shards: list[str],
    image: str,
    store_repo: str,
    max_parallel: int = 6,
    cap_hours: float = 40.0,
    ledger: Path = HOME / "ledgers" / "daytona.jsonl",
    toolchain: str = "auto",
    machine: str = "daytona",
    shard_timeout_h: float = 4.0,
    poll_s: float = 30.0,
    pairs_limit: int | None = None,
    allow_network: bool = False,
) -> None:
    """Measure each shard in its own sandbox; the sandbox is deleted whatever happens.

    toolchain: "registry" boots `image`; "script" installs by script; "auto" picks registry
    when GHCR_USER and GHCR_TOKEN are set, else script. Shards are repo-relative paths such as
    `pilot/shards/w003`; the layout is in `codeperf.layout`. Pass machine="gh-replay" for replay
    runs: they then go to `runs/wall-replay`, apart from the primary `runs/wall`.

    HF_READ_TOKEN (read-only) goes to the sandbox's pull step; HF_TOKEN stays on this machine and
    pushes the downloaded runs. The cap is checked at every poll, and every sandbox also carries
    a server-side delete timer, so a dead launcher cannot leave one running. pairs_limit runs
    only the first N pairs of each shard (the Task 21 smoke).
    """
    if toolchain not in ("auto", "registry", "script"):
        raise ValueError(f"unknown toolchain mode {toolchain!r}")
    login = _registry_login()
    mode = toolchain if toolchain != "auto" else ("registry" if login else "script")
    budget = _Budget(Path(ledger), cap_hours)
    client = _client()
    archive = _git_archive()
    ttl_s = int((shard_timeout_h + 1) * 3600)  # the hour covers sandbox build and toolchain install

    def one(i: int, shard: str) -> None:
        budget.start(i)
        sb = None
        try:
            sb = client.create(image=image, toolchain=mode, registry_login=login, ttl_s=ttl_s)
            budget.created({"shard": shard, "sandbox": getattr(sb, "id", None), "toolchain_path": mode})
            _run_one(
                sb, shard, store_repo, archive, machine,
                shard_timeout_h, poll_s, mode == "script", budget, pairs_limit, allow_network,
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="codeperf.remote.daytona")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="measure wall-time shards, one sandbox each")
    r.add_argument("--shards", nargs="+", required=True, help="repo-relative shard paths, e.g. pilot/shards/w000")
    r.add_argument("--repo", required=True, help="private HF dataset repo id")
    r.add_argument("--image", default=None, help="toolchain image; default is the pinned digest")
    r.add_argument("--pairs-limit", type=int, help="measure only the first N pairs of each shard")
    r.add_argument("--cap-hours", type=float, default=40.0)
    r.add_argument("--ledger", type=Path, default=HOME / "ledgers" / "daytona.jsonl")
    r.add_argument("--max-parallel", type=int, default=6)
    r.add_argument("--machine", default="daytona")
    r.add_argument("--toolchain", choices=["auto", "registry", "script"], default="auto")
    r.add_argument("--allow-network", action="store_true", help="run programs even without a network namespace")
    sub.add_parser("cleanup", help="delete every sandbox labelled codeperf=wall")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if a.cmd == "cleanup":
        print(f"deleted {_client().delete_labelled()} sandboxes")
        return
    run_wall_shards(
        a.shards, a.image or toolchain_image(), a.repo, max_parallel=a.max_parallel, cap_hours=a.cap_hours,
        ledger=a.ledger, toolchain=a.toolchain, machine=a.machine, pairs_limit=a.pairs_limit,
        allow_network=a.allow_network,
    )


if __name__ == "__main__":
    main()
