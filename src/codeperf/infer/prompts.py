from dataclasses import dataclass
from typing import Literal

from codeperf.schema import Lang

TEMPLATES = ("ab", "digit", "native")
OPTIONS = {
    "ab": ["A", "B"],
    "native": ["A", "B"],
    "digit": [str(d) for d in range(10)],
}

_LANG_NAME = {"cpp": "C++", "py": "Python"}

_SYSTEM_AB = (
    "You compare two programs that solve the same problem and decide which one runs faster "
    "on the given input. Answer with one letter: A or B."
)
_SYSTEM_DIGIT = (
    "You compare two programs that solve the same problem. Give the probability that "
    "Program A runs faster than Program B on the given input, as one digit from 0 to 9, "
    "where 0 means certainly slower and 9 means certainly faster. Answer with that digit only."
)
_USER_QUESTION = {
    "ab": "Which program is faster? Answer A or B.",
    "digit": "Probability (0-9) that Program A is faster:",
    "native": "Which program is faster?",
}
_NATIVE_PREFILL = "The faster program is Program"


@dataclass
class PairView:
    """Sources are already comment-stripped."""

    pair_id: str
    problem_id: str
    lang: Lang
    statement: str
    input_desc: str
    toolchain: str
    src_a: str
    src_b: str


def _user_turn(v: PairView, template: str, first: str, second: str) -> str:
    lang = _LANG_NAME[v.lang]
    return (
        f"Problem:\n{v.statement}\n\n"
        f"Language: {lang} ({v.toolchain})\n"
        f"Test input: {v.input_desc}\n\n"
        f"Program A:\n{first}\n\n"
        f"Program B:\n{second}\n\n"
        f"{_USER_QUESTION[template]}"
    )


def build_prompt(
    v: PairView, template: str, order: Literal["ab", "ba"], tok, answer_prefix: str
) -> str:
    first, second = (v.src_a, v.src_b) if order == "ab" else (v.src_b, v.src_a)
    user = {"role": "user", "content": _user_turn(v, template, first, second)}
    system = {"ab": _SYSTEM_AB, "digit": _SYSTEM_DIGIT}.get(template)
    msgs = ([{"role": "system", "content": system}] if system else []) + [user]
    # Templates that do not know enable_thinking ignore it as an extra jinja variable.
    text = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prefill = _NATIVE_PREFILL if template == "native" else ""
    return text + prefill + answer_prefix


def p_first(template: str, probs: dict[str, float]) -> float:
    if template == "digit":
        return sum(int(d) * p for d, p in probs.items()) / 9
    return probs["A"]
