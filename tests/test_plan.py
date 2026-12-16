import json

import pytest
from typer.testing import CliRunner

from verilog_agent.cli import app
from verilog_agent.semantic_ir.plan import (
    Inventory,
    Projection,
    Requirement,
    plan,
    resolve,
    structural_path,
)
from verilog_agent.semantic_ir.review import Finding, Review, audit


def fake_plan(task):
    def ask(schema, prompt, **kwargs):
        if schema is Review:
            return Review(findings=())
        if schema is Inventory:
            return Inventory(items=())
        return Projection(constraints=(), questions=())

    return plan(task, ask, lambda *a, **kw: None)


def test_fifo_defaults_and_partial_answers():
    draft = fake_plan("双时钟、异步 FIFO、溢出/下溢统计、可编程几乎满/几乎空阈值")
    assert not draft["coverage"]["missing"]
    assert draft["clock_domains"]["clock_count"]["value"] == 2
    assert {"overflow_statistics", "underflow_statistics"} <= draft["features"].keys()
    result = resolve(draft, {"depth": 64})
    assert result["decisions"]["depth"]["source"] == "answer"
    assert result["decisions"]["almost_full_threshold"] == {"source": "default", "value": 56}
    assert "depth" not in result["unanswered"]
    with pytest.raises(ValueError):
        resolve(draft, {"depth": 3})
    with pytest.raises(ValueError):
        resolve(draft, {"almost_empty_threshold": 15})


def test_explicit_depth_and_missing():
    draft = fake_plan("异步 FIFO、深度为64、记录时间戳")
    assert "depth" not in resolve(draft, {})["decisions"]
    assert draft["parameters"]["depth"]["value"] == 64
    assert resolve(draft, {})["status"] == "incomplete"


def test_resume_offline(tmp_path):
    draft = resolve(fake_plan("异步 FIFO"), {"depth": 32})
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(draft))
    answers = tmp_path / "answers.json"
    answers.write_text('{"data_width": 64}')
    result = CliRunner().invoke(
        app, ["extract", "--resume", str(path), "--answers", str(answers), "--out", str(tmp_path)]
    )
    assert result.exit_code == 0
    saved = json.loads(next(tmp_path.glob("*/semantic_ir.json")).read_text())
    assert saved["decisions"]["depth"]["value"] == 32
    assert saved["decisions"]["data_width"]["value"] == 64


def test_review_recovers_omission_without_planner_context():
    task = "8 位无符号计数器"
    calls = []

    def ask(schema, prompt, **inputs):
        assert inputs["task"] == task
        calls.append(schema)
        if schema is Inventory:
            return Inventory(items=())
        if schema is Projection:
            return Projection.model_validate_json(
                json.dumps(
                    {
                        "constraints": [
                            {
                                "category": "parameters",
                                "name": "width",
                                "value": 8,
                                "requirement": 1,
                                "evidence": "8 位",
                            }
                        ],
                        "questions": [],
                    }
                )
            )
        assert set(inputs) == {"task", "ir"}
        if "signedness" in inputs["ir"]["parameters"]:
            return Review(findings=())
        return Review.model_validate_json(
            json.dumps(
                {
                    "findings": [
                        {
                            "action": "add",
                            "path": "/parameters/signedness",
                            "value": "unsigned",
                            "evidence": "无符号",
                            "reason": "missing signedness",
                        }
                    ]
                }
            )
        )

    result = plan(task, ask, lambda *a, **kw: None)
    assert calls == [Inventory, Projection, Review, Review]
    assert result["parameters"]["signedness"]["value"] == "unsigned"
    assert result["requirements"][-1]["summary"] == "signedness = unsigned"
    assert result["coverage"]["mapped"] == 2


def test_invalid_reviewer_evidence_is_blocked():
    def ask(schema, prompt, **inputs):
        if schema is Inventory:
            return Inventory(items=())
        if schema is Projection:
            return Projection(constraints=(), questions=())
        return Review.model_validate_json(
            json.dumps(
                {
                    "findings": [
                        {
                            "action": "replace",
                            "path": "/clock_domains/clock_count",
                            "value": 3,
                            "evidence": "三时钟",
                            "reason": "wrong",
                        }
                    ]
                }
            )
        )

    result = resolve(plan("双时钟", ask, lambda *a, **kw: None), {})
    assert result["status"] == "incomplete"
    assert result["clock_domains"]["clock_count"]["value"] == 2


def test_scaffolding_and_wrapped_sentences():
    task = """### Instruction to Generate Verilog Code
1. **Key Control Flow**:
When enable is low, hold
the previous result.
Module Interface:
module hold_word (
  input clk,
  output reg q
);
Behavioral Clarifications:
Never use clk as data."""
    result = fake_plan(task)
    assert result["task"] == task
    quotes = [r["evidence"] for r in result["requirements"]]
    assert len(quotes) == 3
    assert quotes[0] == "When enable is low, hold\nthe previous result."
    assert quotes[1].startswith("module hold_word") and quotes[1].endswith(");")
    assert quotes[2] == "Never use clk as data."


def test_auxiliary_is_outside_required_ids():
    task = "背景：用于教学演示。双时钟。Module Interface:"

    def ask(schema, prompt, **kwargs):
        if schema is Inventory:
            return Inventory(
                items=tuple(
                    Requirement(summary=s, evidence=s)
                    for s in ("背景：用于教学演示", "Module Interface:", "双时钟")
                )
            )
        if schema is Review:
            return Review(findings=())
        return Projection(constraints=(), questions=())

    result = resolve(plan(task, ask, lambda *a, **kw: None), {})
    assert result["status"] == "resolved"
    assert result["coverage"]["total"] == 1
    assert result["requirements"][0]["kind"] == "core"
    assert any("教学演示" in text for text in result["auxiliary"])
    assert resolve(fake_plan("双时钟、禁止写入覆盖"), {})["status"] == "incomplete"


def reviewed_clock(*findings):
    def ask(schema, prompt, **kwargs):
        if schema is Inventory:
            return Inventory(items=())
        if schema is Projection:
            return Projection(constraints=(), questions=())
        return Review(findings=findings)

    return resolve(plan("双时钟", ask, lambda *a, **kw: None), {})


def test_remove_cannot_orphan_last_mapping():
    result = reviewed_clock(
        Finding(
            action="remove",
            path="/clock_domains/clock_count",
            value=None,
            evidence="",
            reason="duplicate",
        )
    )
    assert result["status"] == "resolved"
    assert result["requirements"][0]["paths"] == ["/clock_domains/clock_count"]
    assert result["clock_domains"]["clock_count"]["value"] == 2
    assert result["warnings"][0]["warning"] == "retained_last_mapping"


def test_merge_identical_fields_preserves_both_ids():
    paths = ["/behavior/reset", "/behavior/duplicate"]
    items = {i: {"paths": [path]} for i, path in enumerate(paths, 1)}
    mapping = {
        "behavior": {
            name: {"requirement": i, "value": 0, "evidence": "clear"}
            for i, name in enumerate(("reset", "duplicate"), 1)
        }
    }

    def ask(schema, prompt, **kwargs):
        if "duplicate" not in kwargs["ir"]["behavior"]:
            return Review(findings=())
        return Review(
            findings=(
                Finding(
                    action="remove",
                    path=paths[1],
                    value=paths[0],
                    evidence="",
                    reason="duplicate",
                ),
            )
        )

    review = audit("clear", mapping, items, ask, lambda *a, **kw: None)
    assert not review["unresolved"]
    assert "duplicate" not in mapping["behavior"]
    assert items[1]["paths"] == items[2]["paths"] == [paths[0]]


def test_rejected_suggestion_warns_but_real_conflict_blocks():
    suggestion = Finding(
        action="add",
        path="/ports/input_width",
        value=8,
        evidence="non...verbatim",
        reason="suggested width",
    )
    result = reviewed_clock(suggestion)
    assert result["warnings"] and result["status"] == "resolved"
    assert "ports" not in result
    conflict = Finding(
        action="conflict",
        path="/clock_domains/clock_count",
        value=None,
        evidence="双时钟",
        reason="inconsistent",
    )
    result = reviewed_clock(suggestion, conflict)
    assert result["status"] == "incomplete"
    assert result["blockers"] == ["Unresolved review: ['/clock_domains/clock_count']"]


def test_duplicate_assignment_is_a_no_op_but_different_value_blocks():
    def check(value):
        mapping = {"behavior": {"enable": {"value": "y = a && b", "requirement": 1}}}
        suggestion = Finding(
            action="add",
            path="/behavior/enable",
            value=value,
            evidence="a && b",
            reason="missing logic",
        )
        result = audit(
            "a && b",
            mapping,
            {},
            lambda *a, **kw: Review(findings=(suggestion,)),
            lambda *a, **kw: None,
        )
        assert mapping["behavior"]["enable"]["value"] == "y = a && b"
        return result

    assert check("a && b")["warnings"][0]["warning"] == "already_satisfied"
    assert check("a || b")["unresolved"]


def test_unsubstantiated_conflict_requires_second_review():
    conflict = Finding(
        action="conflict",
        path="/behavior/done",
        value=None,
        evidence="count ... done",
        reason="ambiguous",
    )
    calls = []

    def ask(schema, prompt, **kwargs):
        calls.append(kwargs)
        return Review(findings=(conflict,) if len(calls) == 1 else ())

    result = audit("count to 31 then done", {}, {}, ask, lambda *a, **kw: None)
    assert calls[1]["disputed"] == [conflict.path]
    assert result["warnings"] and not result["unresolved"]
    assert reviewed_clock(conflict)["status"] == "incomplete"


def test_fixed_header_rejects_invented_ports_but_accepts_missing_declarations():
    task = "module sample(input clk, output [1:0] code);\nInternal reg pending"
    findings = tuple(
        Finding(action="add", path=f"/ports/{name}", value=value, evidence=quote, reason="missing")
        for name, value, quote in (
            ("pending", "reg pending", "reg pending"),
            ("code", "output [1:0] code", "output [1:0] code"),
        )
    )
    rounds = iter([Review(findings=findings), Review(findings=())])
    mapping = {}
    result = audit(task, mapping, {}, lambda *a, **kw: next(rounds), lambda *a, **kw: None)
    assert set(mapping["ports"]) == {"code"}
    assert result["warnings"][0]["warning"] == "outside_declared_interface"
    assert not result["unresolved"]


def test_behavior_in_wrong_category_is_not_structural():
    assert structural_path("/parameters/width_name")
    assert structural_path("/ports/q", "output [7:0] q")
    assert not structural_path("/ports/q", "output q holds the previous value")
    assert not structural_path("/ports/q", "output [7:0] wrong")
    assert structural_path("/ports/data_width")
    assert structural_path("/module/name")
    assert not structural_path("/ports/overflow_output_constant")
    assert not structural_path("/parameters/pr_state_b_next_state")


def test_application_context_does_not_hide_mandatory_behavior():
    task = (
        "This module converts parallel input to serial output, making it useful in applications. "
        "This module must not lose input, making it useful in applications."
    )
    result = fake_plan(task)
    assert len(result["auxiliary"]) == 1
    assert result["requirements"][0]["summary"].startswith("This module must not")
    assert resolve(result, {})["status"] == "incomplete"
