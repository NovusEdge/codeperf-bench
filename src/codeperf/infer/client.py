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


class Scorer:
    def __init__(self, base_url: str, model: str, tok, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.tok = tok
        self._http = httpx.Client(timeout=timeout)

    def option_token_ids(self, options: list[str]) -> dict[str, list[int]]:
        ids = {}
        for o in options:
            spellings = []
            for text in (o, " " + o):
                enc = self.tok.encode(text, add_special_tokens=False)
                if len(enc) != 1:
                    raise ValueError(f"option {text!r} is {len(enc)} tokens, need exactly 1")
                spellings.append(enc[0])
            ids[o] = spellings
        return ids

    def score(self, prompt: str, options: list[str]) -> Result:
        allowed = self.option_token_ids(options)
        body = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": 20,
            "allowed_token_ids": [i for ids in allowed.values() for i in ids],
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
        mass = {o: sum(math.exp(top.get(s, -math.inf)) for s in (o, " " + o)) for o in options}
        total = sum(mass.values())
        if total <= 0:
            return Result(None, False, latency, tokens, choice.get("text", ""))
        return Result({o: m / total for o, m in mass.items()}, True, latency, tokens,
                      choice.get("text", ""))


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000
