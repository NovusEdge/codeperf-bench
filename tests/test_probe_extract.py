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
