import pandas as pd
import pytest
import yaml

from codeperf.bundle import build, build_views, token_meta, toolchain_label
from codeperf.gates import main as gates_main
from codeperf.gates import preflight
from codeperf.infer.prompts import PairView
from codeperf.schema import REPO, write_table

TOOLCHAIN = yaml.safe_load((REPO / "config/toolchain.yaml").read_text())


class FakeTok:
    """One token per whitespace-separated word, and a leading space adds a token, like the
    digit-splitting vocabularies."""

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
        return "\n".join(m["content"] for m in msgs) + "\nASSISTANT:"

    def encode(self, s, add_special_tokens=False):
        return [0] * (len(s.split()) + s.startswith(" "))


MODELS = {
    "m1": {"repo": "x/m1", "templates": ["ab", "digit", "native"], "answer_prefix": ""},
    "m2": {"repo": "x/m2", "templates": ["ab", "digit"], "answer_prefix": "<final>"},
}


@pytest.fixture
def prefix_dir(tmp_path):
    root = tmp_path / "pilot"
    tables = root / "tables"
    programs = [{"program_id": f"s{i}", "path": f"programs/s{i}.{'cpp' if i < 4 else 'py'}"}
                for i in range(8)]
    pairs = [
        {"pair_id": "s0_s1", "problem_id": "p1", "lang": "cpp", "a": "s0", "b": "s1", "split": "dev"},
        {"pair_id": "s2_s3", "problem_id": "p2", "lang": "cpp", "a": "s2", "b": "s3", "split": "test"},
        {"pair_id": "s4_s5", "problem_id": "p3", "lang": "py", "a": "s4", "b": "s5", "split": "dev"},
        {"pair_id": "s6_s7", "problem_id": "p4", "lang": "py", "a": "s6", "b": "s7", "split": "test"},
    ]
    labels = pd.DataFrame({
        "pair_id": [p["pair_id"] for p in pairs],
        "status": ["kept", "kept", "kept", "dropped"], "faster": ["A", "B", "A", None]})
    statements = pd.DataFrame({"problem_id": [f"p{i}" for i in range(1, 5)],
                               "text": [f"statement {i}" for i in range(1, 5)],
                               "input_desc": "one integer"})
    for name, df in (("programs", pd.DataFrame(programs)), ("pairs", pd.DataFrame(pairs)),
                     ("labels", labels), ("statements", statements)):
        write_table(df, name, tables)
    (root / "stripped").mkdir()
    for p in programs:
        name = p["path"].split("/")[-1]
        (root / "stripped" / name).write_text(f"stripped source of {p['program_id']}")
    return root


def test_toolchain_label_names_compiler_and_flags():
    assert toolchain_label("cpp", TOOLCHAIN) == "g++ 14.2.0 -O2 -std=gnu++17"
    assert toolchain_label("py", TOOLCHAIN) == "Python 3.13.14"


def test_views_hold_only_kept_pairs_with_stripped_sources(prefix_dir):
    labels = pd.read_parquet(prefix_dir / "tables" / "labels.parquet")
    views = build_views(prefix_dir, labels, TOOLCHAIN)
    assert sorted(views.pair_id) == ["s0_s1", "s2_s3", "s4_s5"]
    row = views.set_index("pair_id").loc["s0_s1"]
    assert row.src_a == "stripped source of s0" and row.split == "dev"
    assert row.statement == "statement 1" and row.toolchain.startswith("g++")
    # The box builds PairView from exactly these columns.
    assert set(PairView.__dataclass_fields__) | {"split"} == set(views.columns)


def test_build_writes_views_labels_and_source_free_meta(prefix_dir):
    counts = build(prefix_dir, MODELS, lambda repo: FakeTok())
    assert counts == {"pairs": 3, "models": 2}
    out = prefix_dir / "bundle"
    assert len(pd.read_parquet(out / "views.parquet")) == 3
    assert set(pd.read_parquet(out / "labels.parquet").status) == {"kept"}
    meta = pd.read_parquet(out / "bundle_meta.parquet")
    assert list(meta.columns) == ["pair_id", "lang", "split", "tok_m1", "tok_m2"]
    assert (meta.tok_m1 > 0).all()


def test_token_meta_fails_when_an_option_cannot_be_one_token(prefix_dir):
    class NoSingleToken(FakeTok):
        def encode(self, s, add_special_tokens=False):
            return [0, 0]

    labels = pd.read_parquet(prefix_dir / "tables" / "labels.parquet")
    views = build_views(prefix_dir, labels, TOOLCHAIN)
    with pytest.raises(ValueError, match="no single-token spelling"):
        token_meta(views, MODELS, lambda repo: NoSingleToken())


def _meta(rows):
    return pd.DataFrame(rows, columns=["pair_id", "lang", "split", "tok_m1"])


def test_preflight_reports_counts_and_skips():
    meta = _meta([("a", "cpp", "dev", 100), ("b", "py", "dev", 200), ("c", "cpp", "test", 13000),
                  ("d", "py", "test", 300)])
    text, ok = preflight(meta, max_tokens=12000)
    assert ok and "dev cpp: 1" in text and "m1: max 13000, skipped 1" in text


def test_preflight_fails_when_a_language_is_missing_from_a_split():
    meta = _meta([("a", "cpp", "dev", 1), ("b", "py", "dev", 1), ("c", "cpp", "test", 1)])
    text, ok = preflight(meta)
    assert not ok and "no py rows in test" in text


def test_preflight_cli_exit_code(tmp_path, capsys):
    path = tmp_path / "bundle_meta.parquet"
    _meta([("a", "cpp", "dev", 1)]).to_parquet(path)
    with pytest.raises(SystemExit) as e:
        gates_main(["preflight", "--bundle-meta", str(path)])
    assert e.value.code == 1 and "MISSING" in capsys.readouterr().out
