import numpy as np
import pytest

pytestmark = pytest.mark.torch


def test_extract_tiny_model(tmp_path):
    from codeperf.probe import extract

    items = [("p0", "ab", "hello world"), ("p0", "ba", "world hello")]
    out = extract("hf-internal-testing/tiny-random-LlamaForCausalLM", items,
                  out=tmp_path / "f.npz", device="cpu")
    z = np.load(out)
    assert z["layer_0"].shape[0] == 2 and list(z["order"]) == ["ab", "ba"]
    again = extract("hf-internal-testing/tiny-random-LlamaForCausalLM", items,
                    out=out, device="cpu")
    assert np.load(again)["layer_0"].shape[0] == 2


def test_extract_tiny_qwen3_5_multimodal_config(tmp_path):
    """A randomly initialised Qwen3.5 checkpoint with a vision tower, written and reloaded locally."""
    from transformers import (
        AutoTokenizer,
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
    )

    from codeperf.probe import extract

    text = {"vocab_size": 32000, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 4,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
            "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_num_key_heads": 2,
            "linear_num_value_heads": 2}
    vision = {"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
              "out_hidden_size": 32}
    repo = tmp_path / "tiny-qwen3_5"
    Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text, vision_config=vision)
                                    ).save_pretrained(repo)
    AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-LlamaForCausalLM"
                                  ).save_pretrained(repo)
    out = extract(str(repo), [("p0", "ab", "hello world"), ("p0", "ba", "world hello")],
                  out=tmp_path / "f.npz", device="cpu")
    z = np.load(out)
    assert z["layer_4"].shape == (2, 32)
