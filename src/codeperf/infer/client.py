import math
import time
from dataclasses import dataclass

import httpx


@dataclass
class Result:
    probs: dict[str, float] | None
    parsed: bool
    latency_ms: float
    prompt_tokens: int
    raw: str


def option_spellings(tok, options: list[str]) -> dict[str, dict[str, int]]:
    """Per option, the spellings ("7", " 7") that encode to one token, as {text: token id}.

    Qwen3, Qwen3.5, gpt-oss and deepseek-coder split a space from a digit, so " 7" is two tokens
    there and only "7" can be scored. An option with no single-token spelling cannot be scored.
    """
    spellings = {}
    for o in options:
        found = {}
        for text in (o, " " + o):
            enc = tok.encode(text, add_special_tokens=False)
            if len(enc) == 1:
                found[text] = enc[0]
        if not found:
            raise ValueError(f"option {o!r} has no single-token spelling")
        spellings[o] = found
    return spellings


class Scorer:
    def __init__(self, base_url: str, model: str, tok, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.tok = tok
        self._http = httpx.Client(timeout=timeout)

    def option_token_ids(self, options: list[str]) -> dict[str, list[int]]:
        return {o: list(s.values()) for o, s in option_spellings(self.tok, options).items()}

    def score(self, prompt: str, options: list[str]) -> Result:
        spellings = option_spellings(self.tok, options)
        allowed = [i for s in spellings.values() for i in s.values()]
        body = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": 20,
            "allowed_token_ids": allowed,
        }
        t0 = time.perf_counter()
        try:
            resp = self._http.post(f"{self.base_url}/completions", json=body)
        except httpx.HTTPError as e:
            return Result(None, False, _ms(t0), 0, f"transport error: {e}")
        latency = _ms(t0)
        if resp.status_code != 200:
            return Result(None, False, latency, 0, f"HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            data = resp.json()
            choice = data["choices"][0]
            top = choice["logprobs"]["top_logprobs"][0]
            tokens = data["usage"]["prompt_tokens"]
        except (KeyError, IndexError, TypeError, ValueError):
            return Result(None, False, latency, 0, f"unparseable response: {resp.text[:200]}")
        # The server runs with processed logprobs, so every allowed token is in the top 20. An
        # option with no logprob at all means the mask did not apply, and its zero mass would
        # read as a confident answer.
        missing = [o for o in options if not any(t in top for t in spellings[o])]
        if missing:
            return Result(None, False, latency, tokens, f"no logprob for options {missing}")
        mass = {o: sum(math.exp(top.get(t, -math.inf)) for t in spellings[o]) for o in options}
        total = sum(mass.values())
        if total <= 0:
            return Result(None, False, latency, tokens, choice.get("text", ""))
        return Result({o: m / total for o, m in mass.items()}, True, latency, tokens,
                      choice.get("text", ""))


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000
