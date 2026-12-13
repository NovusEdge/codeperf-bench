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
        "-I",
        "-S",
        "x.py",
    ]


def test_local_executor_empty_env_and_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-value")
    ex = LocalExecutor()
    r = ex.run(["sh", "-c", "env"], tmp_path, None, Limits(timeout_s=5))
    assert b"secret-value" not in r.stdout and b"HF_TOKEN" not in r.stdout
    r = ex.run(["sh", "-c", "while :; do :; done"], tmp_path, None, Limits(timeout_s=1))
    assert r.timed_out


def test_fingerprint_is_stable_short_hash():
    class Fake:
        def run(self, argv, workdir, stdin, limits, cpu=None):
            from codeperf.measure.exec import ExecResult

            return ExecResult(0, b"v1\n", "", False, 0.0)

    fp = toolchain_fingerprint(Fake())
    assert fp == toolchain_fingerprint(Fake()) and len(fp) == 12
