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
    if issue == "invalid":
        assert result["status"] == "partial", result
        assert (path / "round-0/compile_only.log").exists()
        assert (path / "round-0/synthesis.log").exists()
        assert (path / "candidate.v").read_text() == RTL
    else:
        assert result["status"] == "inconclusive", result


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
    assert failure["best_round"] == 1 and failure["repairs"] == 3
    assert not failure["verified"] and not (root / "verified.v").exists()
    assert failure["partial_requirements"][0]["text"].startswith("x=ff -> y=ffff")
    assert failure["attribution"]["stage"] == "regression1"
    assert (root / failure["candidate"]).read_bytes() == (
        root / "round-1/dut.v"
    ).read_bytes()
    report = (root / result["failure_report"]).read_text()
    assert "x=ff -> y=ffff" in report and "actual=ff00" in report
