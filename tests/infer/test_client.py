import json

import httpx
import pytest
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


class SplitDigitTok:
    """Splits a space from a digit, as the Qwen3, Qwen3.5, gpt-oss and deepseek-coder vocabularies do."""

    def encode(self, s, add_special_tokens=False):
        if s.startswith(" "):
            return [1, 100 + int(s[1:])]
        return [100 + int(s)]


DIGITS = [str(d) for d in range(10)]


@respx.mock
def test_digit_options_use_only_single_token_spellings():
    scorer = Scorer("http://x/v1", "m", SplitDigitTok())
    assert scorer.option_token_ids(DIGITS)["7"] == [107]
    route = respx.post("http://x/v1/completions").mock(return_value=httpx.Response(
        200, json=body({d: -2.3026 for d in DIGITS})))
    r = scorer.score("prompt", DIGITS)
    assert r.parsed and abs(r.probs["3"] - 0.1) < 1e-6
    sent = json.loads(route.calls.last.request.content)
    assert sorted(sent["allowed_token_ids"]) == [100 + d for d in range(10)]


def test_option_without_any_single_token_spelling_raises():
    class Never:
        def encode(self, s, add_special_tokens=False):
            return [1, 2]

    with pytest.raises(ValueError, match="no single-token spelling"):
        Scorer("http://x/v1", "m", Never()).option_token_ids(["A"])


@respx.mock
def test_option_missing_from_top_logprobs_is_unparsed():
    # The mask did not apply: B fell outside the top 20, so P(A) = 1.0 would be an artefact.
    respx.post("http://x/v1/completions").mock(return_value=httpx.Response(
        200, json=body({"A": -0.1, " A": -3.0})))
    r = Scorer("http://x/v1", "m", Tok()).score("prompt", ["A", "B"])
    assert not r.parsed and r.probs is None and "B" in r.raw


@respx.mock
def test_server_error_is_unparsed():
    respx.post("http://x/v1/completions").mock(return_value=httpx.Response(500, text="oom"))
    r = Scorer("http://x/v1", "m", Tok()).score("prompt", ["A", "B"])
    assert not r.parsed and r.probs is None and "500" in r.raw
