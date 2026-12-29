import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from openai import OpenAI
from typer.testing import CliRunner

from verilog_agent.agent import EXAMPLES, run
from verilog_agent.cli import app
from verilog_agent.llm import LanguageModel
from verilog_agent.models import Patch
from verilog_agent.semantic_ir.schema import Timing
from verilog_agent.semantic_ir.source import Alignment, Match, compare, source_document

TASK = "module extend8(input wire [7:0] x, output wire [15:0] y);\nCombinational signed extension of x to y."
RTL = TASK.splitlines()[0] + "\nassign y = $signed(x);\nendmodule"
SAVED = {
    "task": TASK,
    "schema_version": "3.0",
    "questions": [
        {"key": "style", "default": "default_choice"},
        {"key": "extra", "default": "INVENTED"},
    ],
    "decisions": {
        "style": {"source": "answer", "value": "continuous assignment"},
        "extra": {"source": "default", "value": "INVENTED"},
    },
    "requirements": [
        {"id": 99, "evidence": "saturation", "summary": "INVENTED_SATURATION"},
        *[
            {"id": i, "evidence": "signed extension", "summary": "INVENTED_SATURATION"}
            for i in range(30)
        ],
    ],
}


def test_offline_preview_preserves_condition_and_interface(tmp_path):
    task = "功能要求：\n当使能时，累加输入，溢出时饱和。否则保持。否则保持。\nmodule a(\n input en,\n output reg done\n);"
    result = CliRunner().invoke(app, ["extract", "--source-only", task, "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    doc = json.loads(Path(result.stdout.strip()).read_text())
    assert doc["task"] == task and doc["schema_version"] == "4.0"
    items = doc["requirements"]
    assert len(items) == 3 and items[0]["summary"] == "当使能时，累加输入，溢出时饱和"
    assert items[-1]["kind"] == "structural"
    assert all(i["evidence"] == i["summary"] and i["summary"] in task for i in items)
    assert source_document("双时钟 FIFO")["clock_domains"]["clock_count"]["value"] == 2
    assert source_document("用自检测试台检查边界。")["requirements"][0]["paths"] == [
        "/verification/testbench_type"
    ]


def test_resume_only_explicit_answers():
    doc = source_document(TASK, SAVED)
    assert doc["decisions"] == {"style": SAVED["decisions"]["style"]}
    assert source_document(TASK, doc) == doc
    with pytest.raises(ValueError, match="不匹配"):
        source_document("other task", SAVED)
    with pytest.raises(ValueError, match="用户补充"):
        source_document(TASK, {**SAVED, "decisions": {"style": {"value": 42, "source": "answer"}}})


@pytest.mark.parametrize("lines", [(), (0,), (4,), (2,)])
def test_invalid_rtl_evidence(lines):
    row = Match(id=1, status="satisfied", lines=lines, reason="check")
    ask = Mock(return_value=Alignment(matches=(row,)))
    with pytest.raises(ValueError, match="evidence"):
        compare(ask, "task", source_document("task"), "wire a;\n// comment", None)
    ask.return_value = Alignment(matches=(row, row))
    with pytest.raises(ValueError, match="IDs"):
        compare(ask, "task", source_document("task"), "wire a;", None)


def facts():
    unknown = {"value": None, "status": "unknown", "evidence": None}

    def fact(value):
        return {"value": value, "status": "explicit", "evidence": TASK}

    return {
        "module": fact("extend8"),
        "function": fact("signed extension"),
        "behavior": unknown,
        "boundaries": unknown,
        "arithmetic": fact("signed"),
        "timing": {**dict.fromkeys(Timing.model_fields, unknown), "kind": fact("combinational")},
        "ports": [
            {
                "name": fact(name),
                "direction": fact(direction),
                "width": fact(width),
                "signedness": unknown,
            }
            for name, direction, width in [("x", "input", 8), ("y", "output", 16)]
        ],
    }


def offline_model(tmp_path, monkeypatch, respond):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "test")
    for name in ("LLM_BASE_URL", "LLM_MODEL_ID"):
        monkeypatch.delenv(name, raising=False)
    model = LanguageModel(SAVED, timing_defaults=False)  # Strict extraction regression.
    assert model.client.base_url.host == "api.deepseek.com"

    def post(request):
        assert request.url.path == "/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "deepseek-flash"
        assert body["thinking"] == {"type": "disabled"}
        assert body["response_format"] == {"type": "json_object"}
        system, user = body["messages"]
        schema = json.loads(system["content"].splitlines()[-1])
        if schema["title"] == "Recovery":
            assert body["max_tokens"] == 300
            assert len(user["content"].encode()) <= 2000
        content = respond(schema["title"], json.loads(user["content"]))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(content)},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    model.client.close()
    model.client = OpenAI(
        api_key="test",
        base_url="https://api.deepseek.com",
        http_client=httpx.Client(transport=httpx.MockTransport(post)),
    )
    return model


def test_invalid_provider_json_rejected(tmp_path, monkeypatch):
    model = offline_model(tmp_path, monkeypatch, lambda *_: {"unexpected": 1})
    with pytest.raises(RuntimeError, match="ValidationError"):
        model.ask(Patch, "patch")


@pytest.mark.parametrize(
    "outcome", ["satisfied", "missing", "malformed", "repair", "auto", "bad_import"]
)
def test_source_first_full_workflow(tmp_path, monkeypatch, outcome):
    monkeypatch.setenv("VERILOG_AGENT_SUPERVISOR", "1")
    calls = []
    queries = []
    monkeypatch.setenv("VERILOG_AGENT_RAG", "1")
    monkeypatch.setattr(
        "verilog_agent.generation.search", lambda query, spec: queries.append(query) or []
    )

    def respond(stage, data):
        calls.append(stage)
        if stage != "Alignment":
            assert "INVENTED" not in json.dumps(data)
        if stage == "SemanticIR":
            assert data["task"].startswith(TASK) and "continuous assignment" in data["task"]
            return facts()
        if stage == "Generated":
            ctx = data["context"]
            assert "requirements" not in ctx and ctx["task"] == TASK
            assert set(ctx["interface"]) == {"module", "ports", "arithmetic", "timing"}
            rtl = RTL if outcome != "repair" else RTL.replace("$signed(x)", "{8'b0, x}")
            return {"rtl": rtl, "implemented_ids": [], "assumptions": [], "unresolved": []}
        if stage == "CodeReview":
            assert set(data["requirements"]) == {"task", "top", "decisions"}
            assert data["requirements"]["task"] == TASK
            return {"errors": [], "warnings": []}
        if stage == "Suite":
            assert "rtl" not in data and data["task"] == TASK
            return {
                "cases": [{"goal": "all_ones", "ids": [2]}, {"goal": "zero", "ids": [2]}],
                "review_only": [1],
                "rows": [
                    {"case": 1, "inputs": [255], "expected": []},
                    {"case": 2, "inputs": [0], "expected": []},
                ],
            }
        if stage == "Recovery":
            assert "patch" in data["allowed"]
            return {"action": "patch", "reason": "local error", "focus": "sign"}
        if stage == "Patch":
            assert data["task"] == TASK and data["answers"]["style"]["source"] == "answer"
            return {"old": "{8'b0, x}", "new": "$signed(x)"}
        assert stage == "Alignment"
        assert data["task"] == TASK and data["rtl"][1] == [2, "assign y = $signed(x);"]
        if data["requirements"][0]["kind"] == "imported":
            assert len(data["requirements"]) == 1
            assert data["requirements"][0]["summary"] == "INVENTED_SATURATION"
            if outcome == "bad_import":
                return {"matches": []}
            return {
                "matches": [
                    {"id": 3, "status": "unsupported", "lines": [], "reason": "not requested"}
                ]
            }
        assert len(data["requirements"]) == 2 and "INVENTED" not in json.dumps(data)
        if outcome == "malformed":
            return {"matches": []}
        missing = outcome == "missing"
        return {
            "matches": [
                {"id": 1, "status": "satisfied", "lines": [1], "reason": "header"},
                {
                    "id": 2,
                    "status": "missing" if missing else "satisfied",
                    "lines": [] if missing else [2],
                    "reason": "extension",
                },
            ]
        }

    model = offline_model(tmp_path, monkeypatch, respond)
    report = run(
        model,
        TASK,
        "extend8",
        [EXAMPLES / "smoke.v", EXAMPLES / "regression.v"],
        tmp_path,
        display=lambda _: None,
        auto_tb=outcome == "auto",
    )
    folder = Path(report["directory"])
    passed = outcome in {"satisfied", "repair", "bad_import", "auto"}
    assert report["status"] == ("passed" if passed else "inconclusive"), report
    assert (folder / "verified.v").exists() == passed
    assert report["repairs"] == int(outcome == "repair")
    assert calls == ["SemanticIR", "Generated", "CodeReview"] + (
        ["Recovery", "Patch", "CodeReview"] if outcome == "repair" else []
    ) + (["Suite"] if outcome == "auto" else []) + ["Alignment"] * (
        1 if outcome == "malformed" else 2
    )
    if outcome == "auto":
        coverage = json.loads((folder / "coverage.json").read_text())
        assert coverage["total"] == 2 and coverage["missing"] == []
    assert len(queries) == 1 and queries[0].startswith(TASK) and "INVENTED" not in queries[0]
    audit = json.loads((folder / "requirement_alignment.json").read_text())
    if outcome == "malformed":
        assert "IDs" in audit["error"]
    elif outcome == "bad_import":
        assert "IDs" in audit["advisory_error"] and audit["needs_review"] == []
    else:
        assert audit["needs_review"] == ([2] if outcome == "missing" else [])
        assert len(audit["ignored"]) == 30 and audit["checks"][-1]["advisory"]
