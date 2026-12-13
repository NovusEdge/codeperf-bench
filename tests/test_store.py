from types import SimpleNamespace

import pytest

from codeperf.store import Store


class FakeApi:
    def __init__(self, private, uploads):
        self.private, self.uploads = private, uploads

    def repo_info(self, repo_id, repo_type):
        assert repo_type == "dataset"
        return SimpleNamespace(private=self.private)

    def upload_file(self, **kw):
        self.uploads.append(kw)


@pytest.mark.parametrize("private", [False, None])
def test_push_refuses_a_repo_that_is_not_private(monkeypatch, tmp_path, private):
    uploads = []
    monkeypatch.setattr("codeperf.store.HfApi", lambda token=None: FakeApi(private, uploads))
    f = tmp_path / "a.txt"
    f.write_text("x")
    with pytest.raises(RuntimeError, match="not private"):
        Store("o/r", token="t").push(f, "a.txt", "m")
    assert uploads == []


def test_push_uploads_to_a_private_repo(monkeypatch, tmp_path):
    uploads = []
    monkeypatch.setattr("codeperf.store.HfApi", lambda token=None: FakeApi(True, uploads))
    f = tmp_path / "a.txt"
    f.write_text("x")
    Store("o/r", token="t").push(f, "a.txt", "m")
    assert len(uploads) == 1


def test_pull_passes_patterns(monkeypatch, tmp_path):
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return str(tmp_path)

    monkeypatch.setattr("codeperf.store.snapshot_download", fake)
    Store("o/r", token="t").pull(["pilot/shards/003/**"], tmp_path)
    assert seen["repo_type"] == "dataset" and seen["allow_patterns"] == ["pilot/shards/003/**"]
