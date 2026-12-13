import pandas as pd

from codeperf.infer.client import Result
from codeperf.infer.prompts import PairView
from codeperf.infer.run import combine_orders, run_job


class Tok:
    def apply_chat_template(self, msgs, **kw):
        return "x" * sum(len(m["content"]) for m in msgs)

    def encode(self, s, add_special_tokens=False):
        return list(range(len(s) // 4))


class FakeScorer:
    model = "fake"

    def __init__(self, die_after=None):
        self.calls, self.die_after = 0, die_after

    def score(self, prompt, options):
        self.calls += 1
        if self.die_after and self.calls > self.die_after:
            raise KeyboardInterrupt
        return Result({"A": 0.8, "B": 0.2}, True, 5.0, 100, "A")


def views(n=5, long_src=False):
    return [PairView(f"p{i}", "x", "py", "s", "d", "t", "a" * (60000 if long_src and i == 0 else 10), "b")
            for i in range(n)]


def test_run_job_resumes(tmp_path):
    out = tmp_path / "o.parquet"
    try:
        run_job(views(), FakeScorer(die_after=4), "ab", Tok(), "", out, workers=1, flush_every=1)
    except KeyboardInterrupt:
        pass
    s = FakeScorer()
    run_job(views(), s, "ab", Tok(), "", out, workers=1, flush_every=1)
    df = pd.read_parquet(out)
    assert len(df) == 10 and s.calls == 6 and not df.duplicated(["pair_id", "order"]).any()


def test_too_long_skipped(tmp_path):
    out = tmp_path / "o.parquet"
    run_job(views(2, long_src=True), FakeScorer(), "ab", Tok(), "", out, workers=1,
            max_prompt_tokens=12000)
    df = pd.read_parquet(out)
    assert (df[df.pair_id == "p0"].skipped == "too_long").all() and df[df.pair_id == "p1"].parsed.all()


def test_combine_orders_averages_swap():
    df = pd.DataFrame({"pair_id": ["p", "p"], "model": "m", "template": "ab", "order": ["ab", "ba"],
                       "p_first": [0.8, 0.4], "parsed": True})
    c = combine_orders(df)
    assert abs(c.p_a.iloc[0] - 0.7) < 1e-9 and bool(c.swap_ok.iloc[0])


def test_combine_orders_missing_order_is_nan():
    df = pd.DataFrame({"pair_id": ["p"], "model": "m", "template": "ab", "order": ["ab"],
                       "p_first": [0.8], "parsed": True})
    c = combine_orders(df)
    assert pd.isna(c.p_a.iloc[0]) and not bool(c.swap_ok.iloc[0])
