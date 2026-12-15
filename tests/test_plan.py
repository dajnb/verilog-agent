import json

import pytest
from typer.testing import CliRunner

from verilog_agent.cli import app
from verilog_agent.semantic_ir.plan import Inventory, Projection, plan, resolve
from verilog_agent.semantic_ir.review import Review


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
