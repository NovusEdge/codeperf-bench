import math
import re

_INTEGER = re.compile(r"[+-]?\d+")


def _tokens_match(got: str, want: str, rel_tol: float, abs_tol: float) -> bool:
    if got == want:
        return True
    # Answers modulo 1e9+7 and large counts differ by 1 and must not pass a float tolerance.
    if _INTEGER.fullmatch(got) and _INTEGER.fullmatch(want):
        return int(got) == int(want)
    try:
        return math.isclose(float(got), float(want), rel_tol=rel_tol, abs_tol=abs_tol)
    except ValueError:
        return False


def outputs_match(got: bytes, expected: bytes, rel_tol: float = 1e-6, abs_tol: float = 1e-6) -> bool:
    got_tokens = got.decode("utf-8", errors="replace").split()
    want_tokens = expected.decode("utf-8", errors="replace").split()
    if len(got_tokens) != len(want_tokens):
        return False
    return all(_tokens_match(g, w, rel_tol, abs_tol) for g, w in zip(got_tokens, want_tokens))


def expected_by_majority(outputs: dict[str, bytes]) -> bytes | None:
    """Output that a strict majority of at least three programs agree on, else None."""
    if len(outputs) < 3:
        return None
    for candidate in outputs.values():
        agree = sum(outputs_match(o, candidate) for o in outputs.values())
        if agree * 2 > len(outputs):
            return candidate
    return None
