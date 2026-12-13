import io
import json
import logging
import tarfile
import zipfile
from pathlib import Path

from codeperf.schema import read_table
from codeperf.select.run import dry_run, run_select

FIX = Path(__file__).parents[1] / "fixtures/toy"
MARKER = "UNIQUE_SOURCE_MARKER"

PY = {
    "s000000001": f"import sys\nprint(sum(int(x) for x in sys.stdin.read().split()))  # {MARKER}\n",
    "s000000002": "n = 0\nfor x in open(0).read().split():\n    n += int(x)\nprint(n)\n",
    "s000000003": "import heapq\nh = []\nfor x in map(int, open(0).read().split()):\n    heapq.heappush(h, x)\nprint(sum(h))\n",
    "s000000004": "def f(a):\n    if not a:\n        return 0\n    return a[0] + f(a[1:])\nprint(f([int(x) for x in open(0).read().split()]))\n",
    "s000000005": "from functools import reduce\nprint(reduce(lambda p, q: p + q, [int(x) for x in open(0).read().split()], 0))\n",
    "s000000006": "import numpy as np\nprint(np.sum(np.array(open(0).read().split(), dtype=int)))\n",
}
CPP = {
    "s000000011": "#include <iostream>\nint main(){int a,b;std::cin>>a>>b;std::cout<<a+b<<std::endl;}\n",
    "s000000012": "#include <cstdio>\nint main(){int a,b;scanf(\"%d %d\",&a,&b);printf(\"%d\\n\",a+b);}\n",
    "s000000013": "#include <vector>\n#include <numeric>\n#include <iostream>\nint main(){std::vector<int> v(2);for(auto&x:v)std::cin>>x;std::cout<<std::accumulate(v.begin(),v.end(),0)<<\"\\n\";}\n",
    "s000000014": "#include <cstdio>\nint add(int a,int b){return b?add(a+1,b-1):a;}\nint main(){int a,b;scanf(\"%d %d\",&a,&b);printf(\"%d\\n\",add(a,b));}\n",
    "s000000015": "#include <iostream>\nint main(){long long s=0,x;while(std::cin>>x)s+=x;std::cout<<s<<'\\n';}\n",
}
STATEMENT = '<span class="lang-ja"><p>JA</p></span><span class="lang-en"><p>Add the numbers.</p></span>'


def add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def toy_archive(path: Path) -> None:
    with tarfile.open(path, "w:gz") as tar:
        add(tar, "Project_CodeNet/metadata/p00001.csv", (FIX / "meta_p00001.csv").read_bytes())
        add(tar, "Project_CodeNet/problem_descriptions/p00001.html", STATEMENT.encode())
        add(tar, "Project_CodeNet/problem_descriptions/p00002.html", STATEMENT.replace("Add", "Multiply").encode())
        for sid, src in PY.items():
            add(tar, f"Project_CodeNet/data/p00001/Python/{sid}.py", src.encode())
        for sid, src in CPP.items():
            add(tar, f"Project_CodeNet/data/p00001/C++/{sid}.cpp", src.encode())


def toy_pie(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as z:
        for n in range(4):
            z.writestr(f"public_test_cases/p00001/input.{n}.txt", "1 2\n" * (n + 1))
            z.writestr(f"public_test_cases/p00001/output.{n}.txt", "3\n" * (n + 1))


def test_run_select_end_to_end(tmp_path, caplog):
    toy_archive(tmp_path / "a.tar.gz")
    toy_pie(tmp_path / "pie")
    with caplog.at_level(logging.DEBUG):
        counts = run_select(str(tmp_path / "a.tar.gz"), tmp_path / "pie", tmp_path / "out", lang_n=4, oversample=2)
    out = tmp_path / "out"
    pairs, programs = read_table("pairs", out / "tables"), read_table("programs", out / "tables")
    assert counts["pairs"] == len(pairs) > 0 and set(pairs.split) <= {"dev", "test"}
    assert "s000000006" not in set(programs.program_id)
    assert set(pairs.a) | set(pairs.b) == set(programs.program_id)
    assert (pairs.a != pairs.b).all() and pairs.pair_id.is_unique

    features = read_table("features", out / "tables")
    assert set(features.pair_id) == set(pairs.pair_id) and "d_n_loops" in features
    statements = read_table("statements", out / "tables")
    assert statements.text.iloc[0] == "Add the numbers."
    assert statements.input_desc.iloc[0].startswith("16 bytes, 4 lines")

    everything = read_table("statements_all", out / "tables")
    assert set(everything.problem_id) == {"p00001", "p00002"} and len(statements) == 1

    for row in programs.itertuples():
        stripped = (out / "stripped" / Path(row.path).name).read_text()
        assert (row.n_bytes, row.n_lines) == (len(stripped.encode()), len(stripped.splitlines()))
    marked = programs[programs.program_id == "s000000001"]
    if len(marked):
        assert marked.n_bytes.iloc[0] < len((out / "programs" / "s000000001.py").read_bytes())

    for sid in set(programs.program_id) & {"s000000001"}:
        assert MARKER not in (out / "stripped" / f"{sid}.py").read_text()
        assert MARKER in (out / "programs" / f"{sid}.py").read_text()

    inputs = read_table("inputs", out / "tables")
    assert len(inputs) == 4 and (out / inputs.path.iloc[0]).exists()
    manifest = json.loads((out / "shards/000/manifest.json").read_text())
    assert {p["program_id"] for p in manifest["programs"]} == set(programs.program_id)
    assert all((out / p["path"]).exists() for p in manifest["programs"])
    assert not (tmp_path / "out_raw").exists()
    assert MARKER not in caplog.text and "Add the numbers" not in caplog.text


def test_stream_extract_stops_after_max_members(tmp_path):
    from codeperf.fetch import stream_extract

    toy_archive(tmp_path / "a.tar.gz")
    got = stream_extract(str(tmp_path / "a.tar.gz"), lambda n: n.endswith(".csv"), tmp_path / "o", max_members=1)
    assert got == ["Project_CodeNet/metadata/p00001.csv"]


def test_preflight_limits_problems(tmp_path):
    toy_archive(tmp_path / "a.tar.gz")
    toy_pie(tmp_path / "pie")
    counts = run_select(
        str(tmp_path / "a.tar.gz"), tmp_path / "pie", tmp_path / "out", lang_n=4, oversample=2, preflight_problems=1
    )
    assert counts["problems"] == 1


def test_dry_run_prints_counts_only():
    report = dry_run([FIX / "meta_p00001.csv"], lang_n=4, oversample=2)
    assert report["eligible_rows"] == {"cpp": 5, "py": 7}
    assert set(report["pairs"]) == {"cpp", "py"} and report["pairs"]["py"]["total"] > 0
