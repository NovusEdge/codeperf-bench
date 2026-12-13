import httpx
import respx

from codeperf.infer.client import Scorer


class Tok:
    ids = {  # noqa: RUF012
        "A": [10], " A": [11], "B": [20], " B": [21]}

    def encode(self, s, add_special_tokens=False):
        return self.ids[s]


def body(top):
    return {"choices": [{"text": "A", "logprobs": {"top_logprobs": [top]}}],
            "usage": {"prompt_tokens": 1500}}


@respx.mock
def test_probs_sum_both_spellings_and_renormalise():
    respx.post("http://x/v1/completions").mock(return_value=httpx.Response(
        200, json=body({"A": -0.5108, " A": -2.3026, "B": -1.6094})))     # 0.6, 0.1, 0.2
    r = Scorer("http://x/v1", "m", Tok()).score("prompt", ["A", "B"])
    assert r.parsed and abs(r.probs["A"] - 0.7 / 0.9) < 1e-3 and r.prompt_tokens == 1500


@respx.mock
def test_server_error_is_unparsed():
    respx.post("http://x/v1/completions").mock(return_value=httpx.Response(500, text="oom"))
    r = Scorer("http://x/v1", "m", Tok()).score("prompt", ["A", "B"])
    assert not r.parsed and r.probs is None and "500" in r.raw
