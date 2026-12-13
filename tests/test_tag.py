import pandas as pd

from codeperf.infer.client import Result
from codeperf.infer.prompts import PairView
from codeperf.tag import (
    EDIT_TYPES,
    agreement,
    build_tag_prompt,
    render_check_page,
    stratified_sample,
    tag_job,
)


def sample_frames(n=300):
    tags = pd.DataFrame({"pair_id": [f"p{i}" for i in range(n)], "edit_type": [EDIT_TYPES[i % 6] for i in range(n)],
                         "p_max": 0.9})
    labels = pd.DataFrame({"pair_id": tags.pair_id, "lang": ["cpp", "py"] * (n // 2)})
    return tags, labels


class FakeTok:
    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
        return "\n".join(m["content"] for m in msgs) + "\nASSISTANT:"


class FakeScorer:
    def __init__(self, parsed=True):
        self.parsed = parsed
        self.prompts = []

    def score(self, prompt, options):
        self.prompts.append(prompt)
        probs = {o: 0.02 for o in options} | {"C": 0.9}
        return Result(probs if self.parsed else None, self.parsed, 1.0, 10, "")


def views(n):
    return [PairView(f"p{i}", "q", "py", "s", "i", "py3", "x = 1  # old\n", "x = 2\n") for i in range(n)]


def test_sample_size_and_coverage():
    s = stratified_sample(*sample_frames())
    assert len(s) == 100 and s.edit_type.value_counts().min() >= 5


def test_sample_takes_all_when_short():
    tags, labels = sample_frames(12)
    assert len(stratified_sample(tags, labels, n=50)) == 12


def test_page_is_blind_and_self_contained(tmp_path):
    tags, labels = sample_frames(12)
    s = stratified_sample(tags, labels, n=12)
    html = render_check_page(s, {f"p{i}": "int main(){}" for i in range(12)}, tmp_path / "c.html").read_text()
    assert "http://" not in html and "https://" not in html
    assert html.count('class="pair"') == 12
    # Blind: the model's tag for each pair must not be embedded anywhere next to it.
    assert "data-model-tag" not in html and "p_max" not in html


def test_page_shows_diff_and_escapes_sources(tmp_path):
    tags, labels = sample_frames(6)
    s = stratified_sample(tags, labels, n=6)
    src = {f"p{i}": ("a = 1\n", "<b>a = 2</b>\n") for i in range(6)}
    html = render_check_page(s, src, tmp_path / "c.html").read_text()
    assert "&lt;b&gt;a = 2&lt;/b&gt;" in html and "<b>a" not in html
    assert 'class="add"' in html and html.count("Program B") == 6


def test_agreement():
    r = agreement({"a": "io_method", "b": "algorithmic"}, {"a": "io_method", "b": "constant_factor"})
    assert r["n"] == 2 and r["agreement"] == 0.5


def test_prompt_strips_comments_and_shows_no_speed_label():
    p = build_tag_prompt("x = 1  # old\n", "x = 2\n", "py", FakeTok())
    assert "# old" not in p and "-x = 1" in p and "+x = 2" in p
    assert "faster" not in p.lower() and p.count("language_feature") == 1


def test_tag_job_writes_and_resumes(tmp_path):
    out = tmp_path / "tags.parquet"
    sc = FakeScorer()
    tag_job(views(3), sc, FakeTok(), out)
    df = pd.read_parquet(out)
    assert list(df.columns) == ["pair_id", "edit_type", "p_max"]
    assert set(df.edit_type) == {"io_method"} and len(df) == 3
    tag_job(views(5), sc, FakeTok(), out)
    assert len(sc.prompts) == 5 and len(pd.read_parquet(out)) == 5


def test_tag_job_drops_unparsed(tmp_path):
    out = tmp_path / "tags.parquet"
    tag_job(views(2), FakeScorer(parsed=False), FakeTok(), out)
    assert len(pd.read_parquet(out)) == 0
