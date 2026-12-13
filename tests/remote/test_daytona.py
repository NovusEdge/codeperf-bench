import json
from types import SimpleNamespace

import pytest

from codeperf.remote import daytona


class FakeSandbox:
    def __init__(self, log, fail_run=True):
        self.log, self.fail_run = log, fail_run

    def upload(self, local, remote):
        self.log.append(("upload", remote))

    def exec(self, cmd, env=None):
        self.log.append(("exec", cmd, env))
        if "measure.run" in cmd and self.fail_run:
            raise RuntimeError("boom")
        if "/tmp/measure.rc" in cmd and "cat" in cmd:
            return "0\n"
        return ""


class FakeClient:
    fail_run = True

    def __init__(self):
        self.log = []

    def create(self, **kw):
        self.log.append(("create", kw))
        return FakeSandbox(self.log, self.fail_run)

    def delete(self, sb):
        self.log.append(("delete",))


@pytest.fixture
def fake(monkeypatch):
    c = FakeClient()
    monkeypatch.setattr(daytona, "_client", lambda: c)
    monkeypatch.setattr(daytona, "_git_archive", lambda: "archive.tar")
    monkeypatch.delenv("GHCR_USER", raising=False)
    monkeypatch.delenv("GHCR_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN", "tok")
    return c


def _run(tmp_path, **kw):
    daytona.run_wall_shards(
        ["s0"], "img", "o/r", max_parallel=1, ledger=tmp_path / "l.jsonl", poll_s=0, **kw
    )


def test_sandbox_deleted_on_failure_and_token_scoped(fake, tmp_path):
    with pytest.raises(RuntimeError):
        _run(tmp_path)
    assert fake.log[-1] == ("delete",)
    run_cmds = [e for e in fake.log if e[0] == "exec" and "measure.run" in e[1]]
    assert run_cmds and all("HF_TOKEN" not in (e[2] or {}) for e in run_cmds)


def test_token_only_on_pull_and_push(fake, tmp_path):
    fake.fail_run = False
    _run(tmp_path)
    with_token = [e[1] for e in fake.log if e[0] == "exec" and "HF_TOKEN" in (e[2] or {})]
    assert len(with_token) == 2
    assert "shard_io pull" in with_token[0] and "shard_io push" in with_token[1]
    assert any(e[0] == "exec" and "uv sync" in e[1] and not e[2] for e in fake.log)


def test_cap_refuses_new_sandbox(fake, tmp_path):
    led = tmp_path / "l.jsonl"
    led.write_text('{"hours": 40.0}\n')
    with pytest.raises(SystemExit):
        daytona.run_wall_shards(["s0"], "img", "o/r", cap_hours=40.0, ledger=led)
    assert not [e for e in fake.log if e[0] == "create"]


def test_ledger_records_script_path_without_credential(fake, tmp_path):
    with pytest.raises(RuntimeError):
        _run(tmp_path)
    rec = json.loads((tmp_path / "l.jsonl").read_text().splitlines()[0])
    assert rec["toolchain_path"] == "script" and rec["hours"] >= 0
    assert fake.log[0][1]["toolchain"] == "script" and fake.log[0][1]["registry_login"] is None
    assert any(e[0] == "exec" and "apt-get install" in e[1] for e in fake.log)


def test_credential_selects_registry_path(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("GHCR_USER", "u")
    monkeypatch.setenv("GHCR_TOKEN", "t")
    with pytest.raises(RuntimeError):
        _run(tmp_path)
    rec = json.loads((tmp_path / "l.jsonl").read_text().splitlines()[0])
    assert rec["toolchain_path"] == "registry"
    assert fake.log[0][1]["registry_login"] == {"username": "u", "password": "t"}
    assert not any("apt-get" in e[1] for e in fake.log if e[0] == "exec")


def test_install_script_checks_recorded_versions():
    s = daytona.install_script()
    for want in ("14.2.0", "Debian 14.2.0-19", "Python 3.13.14", "valgrind-3.24.0",
                 "hyperfine 1.19.0", "uv 0.13.15"):
        assert want in s
    assert s.startswith("set -eu")


def test_sandbox_wrapper_raises_on_nonzero_exit():
    raw = SimpleNamespace(
        exec=lambda cmd, env=None, timeout=None: SimpleNamespace(
            exit_code=2, stdout="", stderr="bad"
        )
    )
    with pytest.raises(RuntimeError, match="bad"):
        daytona._Sandbox(raw, None).exec("x")


def test_shard_path_drives_pull_patterns_and_runs_directory(fake, tmp_path):
    fake.fail_run = False
    daytona.run_wall_shards(
        ["pilot/shards/003"], "img", "o/r", max_parallel=1, ledger=tmp_path / "l.jsonl", poll_s=0,
        machine="gh-replay",
    )
    cmds = [e[1] for e in fake.log if e[0] == "exec"]
    pull = next(c for c in cmds if "shard_io pull" in c)
    for pattern in ("pilot/shards/003/**", "pilot/programs/**", "pilot/inputs/**"):
        assert f"--pattern '{pattern}'" in pull
    run = next(c for c in cmds if "measure.run" in c)
    assert "--shard pilot/shards/003" in run and "--machine gh-replay" in run
    push = next(c for c in cmds if "shard_io push" in c)
    assert "--remote pilot/runs/wall-replay" in push and "--local ~/codeperf-data/out/003" in push
    assert "--out ~/codeperf-data/out/003" in run
