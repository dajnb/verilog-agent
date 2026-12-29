import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from verilog_agent.agent import EXAMPLES, Demo, run
from verilog_agent.cli import app
from verilog_agent.cycle_model import Logic, Observation
from verilog_agent.generation import CodeReview
from verilog_agent.llm import LanguageModel
from verilog_agent.models import Patch
from verilog_agent.plan_repair import PlanFix
from verilog_agent.semantic_ir import Clarification
from verilog_agent.semantic_ir.compact import TaskSpec, from_header

HEADER = "module top(input [1:0] x, output [1:0] y);"
TASK = HEADER + " Bitwise invert x."
RTL = HEADER + " assign y = ~x; endmodule"


class Offline(Demo):
    requirements = None
    lightweight = True
    parse = LanguageModel.parse
    expression = "x ^ 3"
    alignment = "ambiguous"

    def ask(self, schema, prompt, **kw):
        if schema is PlanFix:
            assert set(kw["errors"]) == {"outputs/0/expression"}
            raise RuntimeError("invalid plan could not be corrected")
        if schema is CodeReview:
            return CodeReview(errors=(), warnings=())
        assert schema is Logic and "rtl" not in kw and "candidate" not in kw
        return Logic(outputs=(Observation(name="y", expression=self.expression),))

    def align(self, task, spec, source):
        return {
            "needs_review": [1],
            "checks": [
                {"id": 1, "status": self.alignment, "advisory": False, "lines": []}
            ],
        }


def simulate(tmp_path, model):
    result = run(
        model, TASK, "top", [], tmp_path, auto_tb=True, seed=RTL, display=lambda e: None
    )
    return result, Path(result["directory"])


def test_ansi_extract_offline(tmp_path):
    text = "module t(input clk,rst_n,input signed [0:7] a,b,output y);"
    result = CliRunner().invoke(app, ["extract", text, "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    data = json.loads(Path(result.output.strip()).read_text())
    assert data["raw_requirement"] == text
    assert data["ports"][3] == {
        "name": "b",
        "direction": "input",
        "width": 8,
        "signedness": "signed",
    }
    assert data["defaults"] == {
        "edge": "posedge",
        "reset_type": "synchronous",
        "active_level": "low",
    }
    assert data["arithmetic"] is None
    with pytest.raises(Clarification):
        from_header("module t(input a,output a);")


def test_natural_language_one_request():
    model = Offline()
    calls = []

    def ask(schema, prompt, **kw):
        calls.append(schema)
        return from_header(HEADER)

    model.ask = ask
    assert model.parse("Invert two bits.").interface()["module"] == "top"
    assert calls == [TaskSpec]


def test_unknown_is_a_warning_after_real_simulation(tmp_path):
    result, path = simulate(tmp_path, Offline())
    assert result["status"] == "passed", result
    assert result["verification"]["warnings"]
    delivery = json.loads((path / result["delivery_json"]).read_text())
    assert delivery["grade"] == "A" and delivery["verified"]
    assert delivery["candidate"] == "verified.v"
    assert delivery["checks"]["synthesis"] == "pass"
    assert delivery["requirements"][0]["review"] == "ambiguous"
    assert (path / "verified.v").exists()
    assert (path / "round-0/smoke.log").read_text().count("VECTOR_PASS") == 4


@pytest.mark.parametrize("issue", ["mismatch", "contradicted", "invalid"])
def test_missing_tests_and_real_conflicts_cannot_pass(tmp_path, issue):
    model = Offline()
    if issue == "mismatch":
        model.expression = "x"
    elif issue == "invalid":
        model.expression = "unknown_variable"
    else:
        model.alignment = "contradicted"
    result, path = simulate(tmp_path, model)
    assert not (path / "verified.v").exists()
    assert result["repairs"] == 0
    delivery = json.loads((path / "delivery.json").read_text())
    assert not delivery["verified"] and delivery["candidate_round"] == 0
    assert (path / result["candidate"]).read_text() == RTL
    if issue == "invalid":
        assert delivery["grade"] == "C" and delivery["vectors"] == {}
        assert result["status"] == "partial", result
        assert (path / "round-0/compile_only.log").exists()
        assert (path / "round-0/synthesis.log").exists()
        assert (path / "candidate.v").read_text() == RTL
    else:
        assert result["status"] == "inconclusive", result
        assert delivery["grade"] == "B"
        if issue == "mismatch":
            assert delivery["attribution"]["origin"] == "oracle"
            assert "synthesis" not in delivery["checks"]
        else:
            assert delivery["requirements"][0]["review"] == "contradicted"
            assert delivery["checks"]["synthesis"] == "pass"


def test_failure_reports_the_retained_version(tmp_path):
    class FailedRepairs(Demo):
        steps = iter(["{8'hff, x}", "bad )", "{8'h00, x}"])

        def repair(self, task, spec, hints, source, diagnostic):
            return Patch(
                old="{8'b0, x}" if "8'b0" in source else "{8'hff, x}",
                new=next(self.steps),
            )

    result = run(
        FailedRepairs(),
        (EXAMPLES / "spec.txt").read_text(),
        "extend8",
        [EXAMPLES / "smoke.v", EXAMPLES / "regression.v"],
        tmp_path,
        seed=(EXAMPLES / "broken.v").read_text(),
        max_repairs=3,
        display=lambda e: None,
    )
    root = Path(result["directory"])
    failure = json.loads((root / "failure.json").read_text())
    assert failure == json.loads((root / "delivery.json").read_text())
    assert failure["grade"] == "D"
    assert failure["checks"]["smoke"] == "pass"
    assert failure["checks"]["regression1"] == "fail"
    assert failure["best_round"] == 1 and failure["repairs"] == 3
    assert not failure["verified"] and not (root / "verified.v").exists()
    assert failure["partial_requirements"][0]["text"].startswith("x=ff -> y=ffff")
    assert failure["attribution"]["stage"] == "regression1"
    assert (root / failure["candidate"]).read_bytes() == (
        root / "round-1/dut.v"
    ).read_bytes()
    report = (root / result["failure_report"]).read_text()
    assert "x=ff -> y=ffff" in report and "actual=ff00" in report


def test_conflict_keeps_full_vector_and_no_extra_request(tmp_path):
    class TwoInputs(Offline):
        calls = 0

        def ask(self, schema, prompt, **kw):
            self.calls += 1
            assert schema is Logic
            return Logic(outputs=(Observation(name="y", expression="a"),))

    model = TwoInputs()
    header = "module top(input a, b, output y);"
    rtl = header + "assign y = a ^ b; endmodule"
    result = run(
        model,
        header + " XOR the inputs.",
        "top",
        [],
        tmp_path,
        seed=rtl,
        auto_tb=True,
        display=lambda e: None,
    )
    root = Path(result["directory"])
    delivery = json.loads((root / "delivery.json").read_text())
    assert model.calls == 1 and delivery["grade"] == "B"
    assert delivery["vectors"]["inputs"] == {"a": "1'b0", "b": "1'b1"}
    assert delivery["vectors"]["passed_prefix"] == 2
    assert not delivery["partial_requirements"]
    assert (root / "candidate.v").read_text() == rtl
    assert not (root / "verified.v").exists()
    replay = CliRunner().invoke(app, ["replay", str(root)])
    assert (root / "delivery.md").read_text() in replay.stdout


def test_clarification_does_not_invent_a_candidate(tmp_path):
    result = run(
        Offline(),
        "module t(input a,output a);",
        "t",
        [],
        tmp_path,
        auto_tb=True,
        display=lambda e: None,
    )
    assert result["status"] == "need_clarification" and result["grade"] == "C"
    assert result["candidate"] is None and result["candidate_round"] is None
    root = Path(result["directory"])
    assert "当前没有可交付的代码" in (root / "delivery.md").read_text()
    assert not list(root.glob("*.v"))


def test_tool_error_keeps_unverified_source(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    result, root = simulate(tmp_path, Offline())
    assert result["grade"] == "C" and result["status"] == "tool_error"
    assert (root / result["candidate"]).read_text() == RTL
    assert not (root / "verified.v").exists()
    delivery = json.loads((root / "delivery.json").read_text())
    assert delivery["checks"] == {}
    assert delivery["attribution"]["origin"] == "tool"
