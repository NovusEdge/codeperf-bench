import io
import tarfile
import zipfile

from codeperf.select.pie import PieTests, choose_inputs, extract_inputs, input_desc
from codeperf.select.statements import statement_text


def test_keeps_english_section():
    html = '<span class="lang-ja"><p>日本語</p></span><span class="lang-en"><p>Given N.</p></span>'
    assert statement_text(html).strip() == "Given N."


def test_single_language_page_keeps_body_not_scripts():
    assert statement_text("<html><script>x()</script><body><p>Add.</p></body></html>").strip() == "Add."


def test_choose_inputs_takes_largest_and_spread():
    sizes = {f"t{i}": s for i, s in enumerate([5, 50, 500, 5000, 50000, 500000, 9])}
    got = choose_inputs(sizes, k_max=5)
    assert "t5" in got and len(got) == 4 and len(set(got)) == 4


def test_choose_inputs_few_tests():
    assert choose_inputs({"a": 1, "b": 2}) == ["b", "a"]
    assert choose_inputs({"a": 1}) == ["a"]


def test_input_desc_cuts_first_line(tmp_path):
    f = tmp_path / "x.in"
    f.write_text("7" * 300 + "\n2\n")
    desc = input_desc(f)
    assert desc.startswith("303 bytes, 2 lines, first line: ") and desc.endswith("7" * 200)


def toy_members():
    return {f"pie/p00001/{k}.{n}.txt": f"{n}\n" * (n + 1) for n in range(4) for k in ("input", "output") if not (k == "output" and n == 3)}


def test_pie_tests_zip_and_tar(tmp_path):
    zpath, tpath = tmp_path / "z", tmp_path / "t"
    with zipfile.ZipFile(zpath, "w") as z:
        for name, text in toy_members().items():
            z.writestr(name, text)
    with tarfile.open(tpath, "w:gz") as t:
        for name, text in toy_members().items():
            info = tarfile.TarInfo(name)
            info.size = len(text)
            t.addfile(info, io.BytesIO(text.encode()))
    for path in (zpath, tpath):
        tests = PieTests(path)
        assert tests.input_sizes() == {"p00001": {f"p00001_{n}": 2 * (n + 1) for n in range(4)}}
        rows = extract_inputs(tests, {"p00001": ["p00001_3", "p00001_0"]}, tmp_path / f"out_{path.name}")
        by_id = {r.input_id: r for r in rows}
        assert by_id["p00001_3"].expected_path is None and by_id["p00001_0"].expected_path
        assert (tmp_path / f"out_{path.name}" / by_id["p00001_0"].path).read_text() == "0\n"
