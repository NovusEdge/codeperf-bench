from codeperf.infer.prompts import PairView, build_prompt, p_first


class Tok:
    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking=None):
        return "|".join(m["content"] for m in msgs) + "|<gen>"


V = PairView("p", "x", "cpp", "Sum numbers.", "largest input: 10 bytes", "gcc -O2", "SRC_A", "SRC_B")


def test_order_swaps_program_positions():
    ab, ba = build_prompt(V, "ab", "ab", Tok(), ""), build_prompt(V, "ab", "ba", Tok(), "")
    assert ab.index("SRC_A") < ab.index("SRC_B") and ba.index("SRC_B") < ba.index("SRC_A")


def test_answer_prefix_appended_last():
    assert build_prompt(V, "native", "ab", Tok(), "<|channel|>final<|message|>").endswith(
        "<|channel|>final<|message|>"
    )


def test_digit_expectation():
    assert p_first("digit", {str(d): (1.0 if d == 9 else 0.0) for d in range(10)}) == 1.0
    assert abs(p_first("digit", {str(d): 0.1 for d in range(10)}) - 0.5) < 1e-9
