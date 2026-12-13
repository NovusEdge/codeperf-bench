import json
from types import SimpleNamespace

import pytest

from codeperf.remote import daytona


class FakeSandbox:
    def __init__(self, log, fail_run=True):
        self.log, self.fail_run = log, fail_run

    def upload(self, local, remote):
        self.log.append(("upload", remote))

    id = "sb-1"

    def download(self, remote, local):
        self.log.append(("download", remote))
        local.write_text("x")

    def exec(self, cmd, env=None):
        self.log.append(("exec", cmd, env))
        if cmd == "echo $HOME":
            return "/home/daytona\n"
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
    monkeypatch.setenv("HF_TOKEN", "write-tok")
    monkeypatch.setenv("HF_READ_TOKEN", "read-tok")
    c.pushed = []
    monkeypatch.setattr(daytona, "_push_runs", lambda repo, local, remote: c.pushed.append((repo, remote)))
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


def test_write_token_never_enters_the_sandbox_and_the_laptop_pushes(fake, tmp_path):
    fake.fail_run = False
    daytona.run_wall_shards(["pilot/shards/w003"], "img", "o/r", max_parallel=1, ledger=tmp_path / "l.jsonl", poll_s=0)
    execs = [e for e in fake.log if e[0] == "exec"]
    with_env = [e for e in execs if e[2]]
    assert [e[2] for e in with_env] == [{"HF_TOKEN": "read-tok"}] and "shard_io pull" in with_env[0][1]
    assert not any("write-tok" in str(e) for e in fake.log) and not any("shard_io push" in e[1] for e in execs)
    assert ("download", "/home/daytona/codeperf-data/out/w003/w003.parquet") in fake.log
    assert fake.pushed == [("o/r", "pilot/runs/wall/w003.parquet")]
    assert any("uv sync --no-dev --frozen" in e[1] and not e[2] for e in execs)


def test_network_namespace_is_checked_before_the_pull_unless_allowed(fake, tmp_path):
    fake.fail_run = False
    _run(tmp_path)
    cmds = [e[1] for e in fake.log if e[0] == "exec"]
    assert cmds.index(daytona.NETNS_CHECK) < next(i for i, c in enumerate(cmds) if "shard_io pull" in c)
    assert not any("--allow-network" in c for c in cmds)
    fake.log.clear()
    _run(tmp_path, allow_network=True, pairs_limit=5)
    cmds = [e[1] for e in fake.log if e[0] == "exec"]
    assert daytona.NETNS_CHECK not in cmds
    assert any("--allow-network" in c and "--pairs-limit 5" in c for c in cmds)


def test_sandbox_gets_label_server_side_delete_timer_and_a_start_line(fake, tmp_path):
    fake.fail_run = False
    _run(tmp_path)
    assert fake.log[0][1]["ttl_s"] == 5 * 3600
    lines = [json.loads(x) for x in (tmp_path / "l.jsonl").read_text().splitlines()]
    assert lines[0]["event"] == "start" and lines[0]["sandbox"] == "sb-1" and "hours" not in lines[0]
    assert lines[1]["hours"] >= 0


def test_cap_reached_mid_shard_deletes_the_sandbox(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(daytona._Budget, "over_cap", lambda self: True)
    fake.fail_run = False

    class NeverDone(FakeSandbox):
        def exec(self, cmd, env=None):
            return "" if "/tmp/measure.rc" in cmd else super().exec(cmd, env)

    fake.create = lambda **kw: NeverDone(fake.log, False)
    with pytest.raises(daytona.CapReached):
        _run(tmp_path, shard_timeout_h=4.0)
    assert not fake.pushed and fake.log[-1] == ("delete",)


def test_cli_parses_shards_pairs_limit_cap_and_ledger(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(daytona, "run_wall_shards", lambda shards, image, repo, **kw: seen.update(shards=shards, repo=repo, **kw))
    daytona.main(["run", "--shards", "p/shards/w000", "p/shards/w001", "--repo", "o/r", "--image", "img",
                  "--pairs-limit", "5", "--cap-hours", "2", "--ledger", str(tmp_path / "l")])
    assert seen["shards"] == ["p/shards/w000", "p/shards/w001"] and seen["pairs_limit"] == 5
    assert seen["cap_hours"] == 2 and seen["ledger"] == tmp_path / "l" and seen["allow_network"] is False


def test_cleanup_deletes_labelled_sandboxes(monkeypatch):
    deleted = []
    ours = SimpleNamespace(labels={"codeperf": "wall"})
    other = SimpleNamespace(labels={"x": "y"})
    pages = iter([SimpleNamespace(items=(ours, other), next_cursor="c"), SimpleNamespace(items=(ours,), next_cursor=None)])
    client = daytona._Client.__new__(daytona._Client)
    client._d = SimpleNamespace(list=lambda cursor=None, limit=None: next(pages), delete=deleted.append)
    assert client.delete_labelled() == 2 and deleted == [ours, ours]


def test_cap_refuses_new_sandbox(fake, tmp_path):
    led = tmp_path / "l.jsonl"
    led.write_text('{"hours": 40.0}\n')
    with pytest.raises(SystemExit):
        daytona.run_wall_shards(["s0"], "img", "o/r", cap_hours=40.0, ledger=led)
    assert not [e for e in fake.log if e[0] == "create"]


def test_ledger_records_script_path_without_credential(fake, tmp_path):
    with pytest.raises(RuntimeError):
        _run(tmp_path)
    rec = json.loads((tmp_path / "l.jsonl").read_text().splitlines()[-1])
    assert rec["toolchain_path"] == "script" and rec["hours"] >= 0
    assert fake.log[0][1]["toolchain"] == "script" and fake.log[0][1]["registry_login"] is None
    assert any(e[0] == "exec" and "apt-get install" in e[1] for e in fake.log)


def test_credential_selects_registry_path(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("GHCR_USER", "u")
    monkeypatch.setenv("GHCR_TOKEN", "t")
    with pytest.raises(RuntimeError):
        _run(tmp_path)
    rec = json.loads((tmp_path / "l.jsonl").read_text().splitlines()[-1])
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
    assert fake.pushed == [("o/r", "pilot/runs/wall-replay/003.parquet")]
    assert "--out ~/codeperf-data/out/003" in run
