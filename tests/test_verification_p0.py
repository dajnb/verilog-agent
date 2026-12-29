import json
from pathlib import Path

import pytest

from verilog_agent.agent import Demo, run
from verilog_agent.cycle_model import Logic, Observation
from verilog_agent.generation import CodeReview
from verilog_agent.llm import LanguageModel
from verilog_agent.models import Patch, Recovery
from verilog_agent.plan_repair import InvalidPlan, PlanFix, Replacement, validate_plan
from verilog_agent.verification_planner import CycleSuite

HEADER = "module top(input [1:0] a, output [1:0] y);"
TASK = HEADER + " Output the complement of a."
RTL = HEADER + " assign y = ~a; endmodule"


def logic(expr):
    return Logic(outputs=(Observation(name="y", expression=expr),))


class Blind(Demo):
    lightweight = True
    requirements = None
    parse = LanguageModel.parse
    first = "a"
    second = "a ^ 3"

    def __init__(self):
        self.calls = []

    def ask(self, schema, prompt, **kw):
        self.calls.append(schema.__name__)
        if schema is Logic:
            return logic(self.first)
        assert schema is CodeReview
        return CodeReview(errors=(), warnings=())

    def review_rule(self, **kw):
        self.calls.append("review")
        assert set(kw) == {
            "task",
            "inputs",
            "outputs",
            "timing",
            "clocked",
            "decisions",
            "signal",
            "stimulus",
        }
        assert kw["task"] == TASK and kw["stimulus"] == [(0,)]
        if self.second is None:
            raise RuntimeError("no review")
        return logic(self.second)

    def align(self, *args):
        return {"checks": [], "needs_review": []}


def trial(tmp_path, model, task=TASK, source=RTL):
    result = run(
        model, task, "top", [], tmp_path, seed=source, auto_tb=True, display=lambda e: None
    )
    path = Path(result["directory"])
    quality = json.loads((path / "verification_quality.json").read_text())
    return result, path, quality


@pytest.mark.parametrize(
    "rule,verdict",
    [
        ("a ^ 3", "alternate_replayed"),
        ("3", "regression_failed"),
        ("2", "unresolved"),
        ("a", "duplicate_rule"),
        ("(a)", "duplicate_rule"),
        ("a & 3", "rules_agree"),
        (None, "unavailable"),
    ],
)
def test_blind_conflict_review(tmp_path, rule, verdict):
    model = Blind()
    model.second = rule
    result, root, quality = trial(tmp_path, model)
    assert model.calls.count("review") == 1
    assert quality["review"]["outcome"] == verdict
    assert result["repairs"] == 0
    if verdict == "alternate_replayed":
        assert result["status"] == "passed" and (root / "round-0/synthesis.log").exists()
        assert (root / "verified.v").read_text() == RTL
        assert (root / "round-0/initial_smoke.log").read_text().find("MISMATCH") >= 0
        assert (root / "round-0/review_sim.log").read_text().count("VECTOR_PASS") == 4
        for name in ("vectors.json", "reference_rule.json", "auto_tb.v"):
            assert (root / name).read_bytes() != (root / ("initial_" + name)).read_bytes()
    else:
        assert result["grade"] == "B" and not (root / "verified.v").exists()
        assert (root / "candidate.v").read_text() == RTL
        assert (
            json.loads((root / "reference_rule.json").read_text())["outputs"][0]["expression"]
            == "a"
        )


def test_agreement_only_routes_to_supervisor(tmp_path, monkeypatch):
    monkeypatch.setenv("VERILOG_AGENT_SUPERVISOR", "1")

    class Guided(Blind):
        first = "a ^ 3"
        second = "~a"

        def supervise(self, **kw):
            self.calls.append("supervise")
            assert "reference_evidence" in kw
            return Recovery(action="patch", focus="operator", reason="invert the data")

        def repair(self, *args):
            return Patch(old="y = a", new="y = ~a")

    model = Guided()
    result, root, quality = trial(tmp_path, model, source=RTL.replace("~a", "a"))
    assert result["status"] == "passed" and result["repairs"] == 1
    assert quality["review"]["outcome"] == "rules_agree"
    assert model.calls.count("supervise") == model.calls.count("review") == 1
    assert (root / "verified.v").read_text() == RTL


@pytest.mark.parametrize("bad", ["schema", "expression", "outside"])
def test_scoped_repairs(tmp_path, bad):
    class Fix(Blind):
        def ask(self, schema, prompt, **kw):
            if schema is Logic:
                if bad == "schema":
                    return validate_plan(Logic, '{"outputs":[{"name":"y"}]}')
                return logic("a[invalid]")
            if schema is PlanFix:
                self.calls.append("fix")
                assert set(kw["errors"]) == {"outputs/0/expression"}
                path = "outputs/0/name" if bad == "outside" else "outputs/0/expression"
                return PlanFix(edits=(Replacement(path=path, value_json='"a ^ 3"'),))
            return super().ask(schema, prompt, **kw)

    model = Fix()
    result, root, quality = trial(tmp_path, model)
    assert model.calls.count("fix") == 1 and "review" not in model.calls
    if bad == "outside":
        assert result["status"] == "partial"
        assert not (root / "verified.v").exists()
    else:
        assert result["status"] == "passed"
        assert quality["field_repair"]["status"] == "schema_valid"


@pytest.mark.parametrize(
    "control,description,active",
    [
        ("rst_n", "Synchronous active-low reset clears the register.", 0),
        ("load", "Synchronous load stores d, otherwise invert the register.", 1),
    ],
)
def test_python_initialization(tmp_path, control, description, active):
    header = f"module top(input clk, input {control}, input d, output reg y);"
    initial = "d" if control == "load" else "0"
    expr = f"{initial} if {control} == {active} else 1-y"
    data = {
        "equations": {
            "registers": [{"name": "y", "width": "1", "update": expr}],
            "outputs": [{"name": "y", "expression": "y"}],
        },
        "cases": [
            {
                "ids": [1],
                "goal": "advance",
                "segments": [
                    {"inputs": [1 - active, 0], "repeat": "2"},
                    {"inputs": [1 - active, 1], "repeat": 2},
                ],
            }
        ],
        "review_only": [],
    }

    class Clocked(Blind):
        def ask(self, schema, prompt, **kw):
            if schema is CycleSuite:
                return validate_plan(schema, "```json\n" + json.dumps(data) + "\n```")
            return super().ask(schema, prompt, **kw)

    rtl = header + f"always @(posedge clk) y <= ({control} == {active}) ? {initial} : ~y; endmodule"
    result, root, quality = trial(tmp_path, Clocked(), header + description, rtl)
    assert result["status"] == "passed", result
    assert quality["initialization"]["added"] == 1
    rows = json.loads((root / "vectors.json").read_text())["rows"]
    assert [r["inputs"] for r in rows] == [[active, 0]] + [[1 - active, 0]] * 2 + [
        [1 - active, 1]
    ] * 2
    assert [r["case"] for r in rows] == [1, 2, 2, 2, 2]


def test_invalid_schema_reports_exact_path():
    with pytest.raises(InvalidPlan) as err:
        validate_plan(Logic, '{"outputs":[{"name":"y","expression":27}]}')
    assert set(err.value.issues) == {"outputs/0/expression"}


def test_schema_echo_but_never_two_competing_answers():
    rule = logic("a")
    text = rule.model_dump_json()
    assert validate_plan(Logic, json.dumps(Logic.model_json_schema()) + "\n" + text) == rule
    with pytest.raises(ValueError, match="extra data"):
        validate_plan(Logic, text + logic("~a").model_dump_json())
