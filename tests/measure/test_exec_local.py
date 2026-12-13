import ast
from pathlib import Path

from codeperf.measure.exec import (
    DockerExecutor,
    Limits,
    LocalExecutor,
    program_argv,
    toolchain_fingerprint,
)


def test_docker_argv_has_no_env_and_no_network():
    a = DockerExecutor("img:1").docker_argv(
        ["./a.out"], Path("/work"), Limits(mem_mb=512, pids=8), cpu=2, name="n"
    )
    assert "--network" in a and a[a.index("--network") + 1] == "none"
    assert "-e" not in a and "--env-file" not in a and "--env" not in a
    assert (
        a[a.index("--memory") + 1] == "512m" and a[a.index("--pids-limit") + 1] == "8"
    )
    assert a[a.index("--cpuset-cpus") + 1] == "2" and a[-2:] == ["img:1", "./a.out"]


def test_program_argv_py_pins_hash_seed():
    assert program_argv("py", Path("x.py")) == [
        "env",
        "PYTHONHASHSEED=0",
        "python3",
        "-P",
        "-s",
        "-S",
        "x.py",
    ]


def test_local_executor_empty_env_and_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-value")
    ex = LocalExecutor(require_isolation=False)
    r = ex.run(["sh", "-c", "env"], tmp_path, None, Limits(timeout_s=5))
    assert b"secret-value" not in r.stdout and b"HF_TOKEN" not in r.stdout
    r = ex.run(["sh", "-c", "while :; do :; done"], tmp_path, None, Limits(timeout_s=1))
    assert r.timed_out


def test_stdout_flood_is_killed_at_the_cap(tmp_path):
    flood = ["sh", "-c", "while :; do echo xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx; done"]
    r = LocalExecutor(require_isolation=False).run(flood, tmp_path, None, Limits(timeout_s=30, max_stdout_bytes=100_000))
    assert not r.timed_out and r.returncode != 0
    assert 100_000 <= len(r.stdout) <= 100_000 and r.wall_s < 10


def test_capture_stdout_false_discards_output(tmp_path):
    r = LocalExecutor(require_isolation=False).run(["echo", "hi"], tmp_path, None, Limits(timeout_s=5, capture_stdout=False))
    assert r.returncode == 0 and r.stdout == b""


def test_stderr_flood_keeps_only_a_tail(tmp_path):
    r = LocalExecutor(require_isolation=False).run(
        ["sh", "-c", "i=0; while [ $i -lt 20000 ]; do echo err-line >&2; i=$((i+1)); done"],
        tmp_path, None, Limits(timeout_s=30),
    )
    assert r.returncode == 0 and len(r.stderr_tail) <= 2000


def test_fingerprint_is_stable_short_hash():
    class Fake:
        def run(self, argv, workdir, stdin, limits, cpu=None):
            from codeperf.measure.exec import ExecResult

            return ExecResult(0, b"v1\n", "", False, 0.0)

    fp = toolchain_fingerprint(Fake())
    assert fp == toolchain_fingerprint(Fake()) and len(fp) == 12


def test_python_program_gets_empty_env_and_no_site_packages(tmp_path, monkeypatch):
    # Covers what `python3 -I` used to give: no inherited env, no user site, no site-packages,
    # no sibling imports. Only PYTHONHASHSEED is added, by program_argv itself.
    monkeypatch.setenv("HF_TOKEN", "secret-value")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    (tmp_path / "neighbour.py").write_text("MARK = 1\n")
    (tmp_path / "probe.py").write_text(
        "import os, sys\n"
        "print(sorted(os.environ))\n"
        "print(sys.flags.no_user_site, sys.flags.no_site, 'site' in sys.modules)\n"
        "try:\n    import neighbour\n    print('neighbour:importable')\n"
        "except ImportError:\n    print('neighbour:blocked')\n"
    )
    r = LocalExecutor(require_isolation=False).run(program_argv("py", Path("probe.py")), tmp_path, None, Limits(timeout_s=10))
    env_line, flags_line, neighbour_line = r.stdout.decode().splitlines()
    # LC_CTYPE is set by CPython's own locale coercion.
    assert set(ast.literal_eval(env_line)) <= {"PATH", "PYTHONHASHSEED", "LC_CTYPE"}
    assert flags_line == "1 1 False"
    assert neighbour_line == "neighbour:blocked"


def test_local_executor_refuses_without_a_network_namespace(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(LocalExecutor, "_probe_netns", staticmethod(list))
    with pytest.raises(RuntimeError, match="allow-network"):
        LocalExecutor().run(["true"], tmp_path, None, Limits(timeout_s=5))
    assert LocalExecutor(require_isolation=False).run(["true"], tmp_path, None, Limits(timeout_s=5)).returncode == 0
