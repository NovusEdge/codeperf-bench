import pytest

from codeperf.gpu_session import load_models
from codeperf.infer.prompts import PairView, build_prompt

NAMES = {"qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b",
         "deepseek-coder-1.3b-instruct", "qwen3.5-9b", "gpt-oss-20b", "gpt-oss-120b",
         "qwen4-35b-a3b"}
SMALL = {"qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b",
         "deepseek-coder-1.3b-instruct"}

V = PairView("p", "x", "cpp", "Sum.", "10 bytes", "gcc -O2", "SRC_A", "SRC_B")


class Tok:
    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking=None):
        return "|".join(m["content"] for m in msgs) + "<|start|>assistant"


def test_model_list_matches_spec_and_fits_disk():
    models = load_models()
    assert set(models) == NAMES
    assert sum(m["size_gb"] for m in models.values()) < 200
    assert {n for n, m in models.items() if m["probe"]} == SMALL
    assert {m["role"] for m in models.values()} == {"small", "mid", "large"}
    assert len({m["repo"] for m in models.values()}) == len(NAMES)


def test_only_deepseek_coder_base_is_1_3b():
    # The fine-tuned 1.3B judge has no public weights; only its public base model is listed.
    assert [n for n, m in load_models().items() if "1.3b" in m["repo"].lower()] == [
        "deepseek-coder-1.3b-instruct"
    ]


def test_gpt_oss_opens_final_channel_and_skips_native():
    for name, m in load_models().items():
        if name.startswith("gpt-oss"):
            assert "final" in m["answer_prefix"]
            assert "native" not in m["templates"]


@pytest.mark.parametrize("name", sorted(NAMES))
def test_answer_prefix_ends_every_allowed_prompt(name):
    m = load_models()[name]
    for template in m["templates"]:
        prompt = build_prompt(V, template, "ab", Tok(), m["answer_prefix"])
        assert prompt.endswith(m["answer_prefix"])
        if m["answer_prefix"]:
            # The harmony opener must follow the generation prompt with nothing between them.
            assert prompt.endswith("<|start|>assistant" + m["answer_prefix"])


def test_native_prefill_would_precede_the_prefix():
    # Why gpt-oss cannot use `native`: the prefill lands before the harmony opener.
    prompt = build_prompt(V, "native", "ab", Tok(), "<|channel|>final<|message|>")
    assert prompt.index("The faster program is Program") < prompt.index("<|channel|>final")
