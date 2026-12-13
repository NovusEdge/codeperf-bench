from types import SimpleNamespace

import numpy as np

from codeperf.probe import antisym, fit_probe, num_hidden_layers

rng = np.random.default_rng(0)


def test_layer_count_reads_text_config_of_multimodal_configs():
    text = SimpleNamespace(num_hidden_layers=24)
    assert num_hidden_layers(SimpleNamespace(text_config=text)) == 24
    assert num_hidden_layers(text) == 24


def data(signal):
    ids = [f"p{i}" for i in range(400)]
    y = {i: int(rng.integers(0, 2)) for i in ids}
    w = rng.normal(size=64)
    X = np.stack([rng.normal(size=64) + (3 * w * (2 * y[i] - 1) if signal else 0) for i in ids])
    return {12: (np.array(ids), X)}, y, {i: f"g{k // 8}" for k, i in enumerate(ids)}


def test_planted_direction_found():
    f, y, g = data(True)
    assert fit_probe(f, y, g).auroc.iloc[0] > 0.9


def test_noise_near_chance():
    f, y, g = data(False)
    r = fit_probe(f, y, g).iloc[0]
    assert r.acc_lo < 0.5 < r.acc_hi


def test_antisym_pairs_orders():
    z = {"pair_id": np.array(["a", "a", "b"]), "order": np.array(["ab", "ba", "ab"]),
         "layer_3": np.array([[3.0], [1.0], [9.0]])}
    ids, d = antisym(z)[3]
    assert list(ids) == ["a"] and d.tolist() == [[2.0]]
