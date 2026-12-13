import json

import httpx
import respx

from codeperf.fresh.assemble import fresh_write_job, parse_problem, parse_variants

GOOD = {"title": "t", "statement": "s", "input_format": "f", "constraints": "c",
        "generator_py": "def gen(size, seed):\n    return f'{size}\\n'\n", "reference_py": "print(input())\n"}


def test_rejects_missing_gen_and_bad_python():
    assert parse_problem(GOOD) is not None
    assert parse_problem({**GOOD, "generator_py": "x = 1\n"}) is None
    assert parse_problem({**GOOD, "reference_py": "def (:\n"}) is None


def test_rejects_third_party_imports_and_missing_fields():
    assert parse_problem({**GOOD, "reference_py": "import numpy\nprint(1)\n"}) is None
    assert parse_problem({**GOOD, "reference_py": "import os.path\nprint(1)\n"}) is not None
    assert parse_problem({k: v for k, v in GOOD.items() if k != "title"}) is None


def test_variants_get_ids_and_drop_unparseable_python():
    v = parse_variants({"variants": [{"lang": "py", "intended_edit": "algorithmic", "source": "print(1)\n"},
                                     {"lang": "py", "intended_edit": "io_method", "source": "def (:\n"},
                                     {"lang": "cpp", "intended_edit": "io_method", "source": "int main(){}"}]}, "f001")
    assert [p.lang for p in v] == ["py", "cpp"] and all(p.source == "fresh" and p.problem_id == "f001" for p in v)
    assert len({p.program_id for p in v}) == 2


def _reply(content: dict) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content)}}]})


def _variants() -> dict:
    return {"variants": [{"lang": "py", "intended_edit": e, "source": f"print({i})\n"}
                         for i, e in enumerate(["naive", "algorithmic"])]}


@respx.mock
def test_write_job_resumes_and_sends_json_schema(tmp_path):
    route = respx.post("http://box/v1/chat/completions")
    route.side_effect = lambda req: _reply(
        GOOD if "response_format" in json.loads(req.content) and "generator_py" in req.content.decode()
        else _variants())
    out = tmp_path / "w.jsonl"
    fresh_write_job("http://box/v1", "GPT-OSS-120B", 2, out, seed=1, workers=1)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["status"] for r in rows] == ["ok", "ok"] and rows[0]["problem_id"] != rows[1]["problem_id"]
    assert all(p["source"] == "fresh" for r in rows for p in r["programs"])
    sent = json.loads(route.calls[0].request.content)
    assert sent["response_format"]["type"] == "json_schema"
    calls = route.call_count
    fresh_write_job("http://box/v1", "GPT-OSS-120B", 3, out, seed=1, workers=1)
    assert route.call_count == calls + 2 and len(out.read_text().splitlines()) == 3


@respx.mock
def test_unusable_replies_are_recorded_as_rejected(tmp_path):
    respx.post("http://box/v1/chat/completions").mock(return_value=httpx.Response(500))
    out = fresh_write_job("http://box/v1", "m", 1, tmp_path / "w.jsonl", seed=0, workers=1, attempts=1)
    row = json.loads(out.read_text())
    assert row["status"] == "rejected" and row["programs"] == []
