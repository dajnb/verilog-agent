import json

import pytest
from typer.testing import CliRunner

from verilog_agent.cli import app
from verilog_agent.semantic_ir.plan import Inventory, Projection, plan, resolve


def fake_plan(task):
    def ask(schema, prompt, **kwargs):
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
