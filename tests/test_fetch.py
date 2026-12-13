import io
import tarfile

from codeperf.fetch import stream_extract


def make_tar(path, files):
    with tarfile.open(path, "w:gz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))


def test_extracts_only_kept_members(tmp_path):
    make_tar(tmp_path / "a.tar.gz", {"P/data/p1/C++/s1.cpp": b"x", "P/data/p2/C++/s2.cpp": b"y"})
    got = stream_extract(str(tmp_path / "a.tar.gz"), lambda n: "/p1/" in n, tmp_path / "out")
    assert got == ["P/data/p1/C++/s1.cpp"] and not (tmp_path / "out/P/data/p2").exists()


def test_rejects_path_traversal(tmp_path):
    make_tar(tmp_path / "b.tar.gz", {"../evil.txt": b"z"})
    got = stream_extract(str(tmp_path / "b.tar.gz"), lambda n: True, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists() and got == []
