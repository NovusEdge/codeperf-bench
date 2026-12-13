import json

import pandas as pd
import pytest

from codeperf.schema import write_table
from codeperf.tag import EDIT_TYPES
from codeperf.tagcheck import compute_agreement, export_sources, main, render


def sample_frame(n=6):
    return pd.DataFrame({
        "pair_id": [f"s{2 * i}_s{2 * i + 1}" for i in range(n)],
        "edit_type": [EDIT_TYPES[i % 3] for i in range(n)], "p_max": 0.9,
        "lang": ["cpp", "py"] * (n // 2)})


@pytest.fixture
def prefix_dir(tmp_path):
    root = tmp_path / "pilot"
    sample = sample_frame()
    pairs = pd.DataFrame({"pair_id": sample.pair_id, "lang": sample.lang,
                          "a": [p.split("_")[0] for p in sample.pair_id],
                          "b": [p.split("_")[1] for p in sample.pair_id]})
    write_table(pairs, "pairs", root / "tables")
    (root / "stripped").mkdir()
    for r in pairs.itertuples():
        for side in (r.a, r.b):
            (root / "stripped" / f"{side}.{r.lang}").write_text(f"source {side}")
    return root


def test_export_holds_only_the_sampled_pairs(prefix_dir):
    out = export_sources(prefix_dir, ["s0_s1", "s2_s3"])
    assert out == {"s0_s1": ["source s0", "source s1"], "s2_s3": ["source s2", "source s3"]}
    with pytest.raises(ValueError, match="not in the pairs table"):
        export_sources(prefix_dir, ["nope"])


def test_render_page_from_exported_sources(prefix_dir, tmp_path):
    sample = sample_frame()
    sources = tmp_path / "sources.json"
    sources.write_text(json.dumps(export_sources(prefix_dir, list(sample.pair_id))))
    html = render(sample, sources, tmp_path / "check.html").read_text()
    assert html.count('class="pair"') == 6 and "source s0" in html
    assert "p_max" not in html and "algorithmic" in html  # the type names are the choices only


def test_agreement_counts_confusions():
    sample = sample_frame()
    human = dict(zip(sample.pair_id, sample.edit_type, strict=True))
    human[sample.pair_id[0]] = "io_method"
    result = compute_agreement(sample, human)
    assert result["n"] == 6 and abs(result["agreement"] - 5 / 6) < 1e-9
    assert result["confusions"] == [{"model": "algorithmic", "human": "io_method", "n": 1}]


def test_agreement_cli_writes_json_that_the_report_reads(tmp_path, capsys):
    sample = sample_frame()
    sample.to_parquet(tmp_path / "sample.parquet")
    human = tmp_path / "labels.json"
    human.write_text(json.dumps(dict(zip(sample.pair_id, sample.edit_type, strict=True))))
    out = tmp_path / "tagcheck" / "agreement.json"
    main(["agreement", "--sample", str(tmp_path / "sample.parquet"), "--human", str(human),
          "--out", str(out)])
    data = json.loads(out.read_text())
    assert {"n", "agreement", "kappa"} <= set(data) and data["agreement"] == 1.0
    assert "n=6 agreement=1.000" in capsys.readouterr().out


def test_sample_cli_writes_blind_ids(tmp_path):
    tags = pd.DataFrame({"pair_id": sample_frame().pair_id, "edit_type": sample_frame().edit_type,
                         "p_max": 0.9})
    tags.to_parquet(tmp_path / "tags.parquet")
    write_table(sample_frame()[["pair_id", "lang"]], "pairs", tmp_path)
    main(["sample", "--tags", str(tmp_path / "tags.parquet"), "--root", str(tmp_path),
          "--out", str(tmp_path / "tagcheck"), "--n", "4"])
    ids = json.loads((tmp_path / "tagcheck" / "sample_ids.json").read_text())
    assert len(ids) == 4 and all(isinstance(i, str) for i in ids)
    assert len(pd.read_parquet(tmp_path / "tagcheck" / "sample.parquet")) == 4
