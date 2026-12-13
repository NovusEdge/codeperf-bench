import os
from pathlib import Path

import pytest

from codeperf.measure.exec import DockerExecutor, Limits, compile_cpp, program_argv

FIX = Path(__file__).parents[1] / "fixtures/toy"
IMAGE = os.environ.get("CODEPERF_IMAGE", "")
pytestmark = pytest.mark.toolchain


@pytest.fixture
def ex():
    return DockerExecutor(IMAGE)


def test_compile_and_run(ex, tmp_path):
    ok, sha = compile_cpp(FIX / "hello.cpp", tmp_path / "a.out", ex)
    assert ok and len(sha) == 64
    r = ex.run(program_argv("cpp", Path("a.out")), tmp_path, None, Limits(timeout_s=10))
    assert r.returncode == 0 and r.stdout == b"hello\n"


def test_timeout_recorded_and_shard_continues(ex, tmp_path):
    (tmp_path / "hang.py").write_bytes((FIX / "hang.py").read_bytes())
    r = ex.run(program_argv("py", Path("hang.py")), tmp_path, None, Limits(timeout_s=2))
    assert r.timed_out


def test_crash_is_error_not_exception(ex, tmp_path):
    ok, _ = compile_cpp(FIX / "crash.cpp", tmp_path / "c.out", ex)
    r = ex.run(program_argv("cpp", Path("c.out")), tmp_path, None, Limits(timeout_s=5))
    assert ok and r.returncode != 0 and not r.timed_out


def test_program_sees_no_secrets_or_network(ex, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-value")
    (tmp_path / "snoop.py").write_bytes((FIX / "snoop.py").read_bytes())
    r = ex.run(
        program_argv("py", Path("snoop.py")), tmp_path, None, Limits(timeout_s=10)
    )
    out = r.stdout.decode()
    assert "secret-value" not in out and "HF_TOKEN" not in out and "net:blocked" in out
