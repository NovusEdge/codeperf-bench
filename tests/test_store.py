from codeperf.store import Store


def test_pull_passes_patterns(monkeypatch, tmp_path):
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return str(tmp_path)

    monkeypatch.setattr("codeperf.store.snapshot_download", fake)
    Store("o/r", token="t").pull(["pilot/shards/003/**"], tmp_path)
    assert seen["repo_type"] == "dataset" and seen["allow_patterns"] == ["pilot/shards/003/**"]
