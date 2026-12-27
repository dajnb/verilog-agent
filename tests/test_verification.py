import json
from pathlib import Path

import pytest

from verilog_agent.agent import EXAMPLES, Demo, run
from verilog_agent.cycle_model import Logic, Machine, Observation
from verilog_agent.models import Patch, Spec
from verilog_agent.reference_model import evaluate, select_reference
from verilog_agent.semantic_ir.schema import SemanticIR, Timing
from verilog_agent.verification import (
    Binding,
    Trace,
    absence_check,
    coverage,
    port_check,
    render,
    simulation_coverage,
)
from verilog_agent.verification_planner import (
    IndependentReview,
    LogicSuite,
    Scenario,
    Suite,
    Vector,
    Vectors,
    VerificationPlan,
    Witness,
    check_plan,
    plan_tests,
)

PLAN = VerificationPlan(
    cases=(Scenario(goal="negative", ids=(1,)), Scenario(goal="positive", ids=(1,))),
    review_only=(2,),
)
VECTORS = Vectors(
    rows=(
        Vector(case=1, inputs=(255,), expected=(65535,)),
        Vector(case=2, inputs=(1,), expected=(1,)),
    )
)


def fact(value):
    if value is None:
        return {"status": "unknown", "value": None, "evidence": None}
    return {"status": "explicit", "value": value, "evidence": str(value)}


def design(sequential=False):
    timing = dict.fromkeys(Timing.model_fields, fact(None))
    timing["kind"] = fact("sequential" if sequential else "combinational")
    ports = [("x", 8), ("y", 16)]
    if sequential:
        timing.update(
            clock=fact("clk"),
            edge=fact("negedge"),
            reset=fact("rst_n"),
            active_level=fact("low"),
            reset_type=fact("asynchronous"),
        )
        ports.extend([("clk", 1), ("rst_n", 1)])
    data = {
        "module": fact("extend8"),
        "function": fact("extend"),
        "timing": timing,
        "behavior": fact(None),
        "boundaries": fact(None),
        "arithmetic": fact("signed"),
        "ports": [
            {
                "name": fact(name),
                "width": fact(width),
                "direction": fact("output" if name == "y" else "input"),
                "signedness": fact(None),
            }
            for name, width in ports
        ],
    }
    spec = Spec.from_ir(SemanticIR.model_validate_json(json.dumps(data)))
    return spec.model_copy(
        update={
            "requirements": {
                "requirements": [
                    {"id": 1, "summary": "sign extend"},
                    {"id": 2, "summary": "port declarations"},
                ]
            }
        }
    )


def test_absence_requires_elaborated_evidence():
    spec = design(True)
    ports = {
        "clk": {"direction": "input", "bits": [1]},
        "spare": {"direction": "input", "bits": [2]},
        "rst_n": {"direction": "input", "bits": [5]},
        "out": {"direction": "output", "bits": [4]},
    }
    pins = {"CLK": [1], "D": [3], "Q": [4], "ARST": [5]}
    module = {"ports": ports, "cells": {"ff": {"type": "$adff", "connections": pins}}}

    def check(quote):
        return absence_check({"evidence": quote}, spec, {"modules": {"top": module}}, "top")

    clock = "The implementation must not use `clk` as a data operand."
    spare = "The `spare` input is unused"
    reset = spare + "; only `rst_n` drives the reset behavior."
    assert check(clock) is True
    assert check(spare) is True
    assert check(reset) is True
    assert check(spare + " when idle") is None
    assert check(spare + "; out must stay low") is None
    pins["ARST"] = [3]
    assert check(reset) is False
    pins["D"] = [1]
    assert check(clock) is False
    pins["D"] = [2]
    assert check(spare) is False
    pins["D"] = [3]
    ports["out"]["bits"] = [2]
    assert check(spare) is False


def logic(expression):
    return Logic(outputs=(Observation(name="y", expression=expression),))


class Model(Demo):
    def __init__(self):
        self.calls = []
        self.review = IndependentReview(
            logic=logic("x - 256 if x >= 128 else x"),
            witnesses=(Witness(case=1, step=1), Witness(case=2, step=2)),
            missing=(),
        )
        self.trace = Trace(bindings=(Binding(id=1, lines=(2,)), Binding(id=2, lines=(1,))))

    def parse(self, task, emit=None):
        return design()

    def ask(self, schema, instruction, **context):
        self.calls.append(schema)
        if schema is not Trace:
            assert "rtl" not in context
        if schema is IndependentReview:
            assert context["steps"] == [
                {"step": 1, "case": 1, "inputs": {"x": 255}},
                {"step": 2, "case": 2, "inputs": {"x": 1}},
            ]
            assert "expected" not in context
            return self.review
        if schema is LogicSuite:
            return LogicSuite(
                **PLAN.model_dump(),
                rows=tuple(r.model_copy(update={"expected": ()}) for r in VECTORS.rows),
                logic=logic("signed(x, 8)"),
            )
        if schema is Suite:
            return Suite(
                cases=(Scenario(goal="all_ones", ids=(1,)), Scenario(goal="zero", ids=(1,))),
                review_only=(2,),
                rows=VECTORS.rows,
            )
        assert schema is Trace
        return self.trace


def test_auto_repair_keeps_original_oracle(tmp_path):
    model = Model()
    report = run(
        model,
        (EXAMPLES / "spec.txt").read_text(),
        "extend8",
        [],
        tmp_path,
        auto_tb=True,
        seed=(EXAMPLES / "broken.v").read_text(),
    )
    assert report["status"] == "passed" and report["repairs"] == 1
    assert model.calls == [Suite, Trace]
    path = Path(report["directory"])
    assert "MISMATCH" in (path / "round-0/smoke.log").read_text()
    assert "VECTOR_PASS 2 2" in (path / "round-1/smoke.log").read_text()
    rows = json.loads((path / "coverage.json").read_text())["requirements"]
    assert rows[0]["passed_cases"] == [1, 2] and rows[1]["passed_cases"] == []


@pytest.mark.parametrize("conflict", [False, True])
def test_supervisor_replays_and_recomputes_frozen_vectors(tmp_path, monkeypatch, conflict):
    monkeypatch.setenv("VERILOG_AGENT_SUPERVISOR", "1")
    model = Model()
    actions = iter(["review_test", "patch"])
    model.supervise = lambda **data: {"action": next(actions), "reason": "check", "focus": ""}
    replayed = []

    def reference(*args):
        result = evaluate(*args)
        if list(tmp_path.glob("*/review-0")):
            replayed.append(result)
            if conflict:
                return result.model_copy(update={"rows": ()})
        return result

    monkeypatch.setattr("verilog_agent.verification.evaluate", reference)
    result = run(
        model,
        (EXAMPLES / "spec.txt").read_text(),
        "extend8",
        [],
        tmp_path,
        auto_tb=True,
        seed=(EXAMPLES / "broken.v").read_text(),
    )
    root = Path(result["directory"])
    assert len(replayed) == 1
    assert json.loads((root / "vectors.json").read_text()) == replayed[0].model_dump(mode="json")
    assert result["status"] == ("inconclusive" if conflict else "passed")
    assert result["repairs"] == int(not conflict)
    assert (root / "verified.v").exists() is not conflict


def test_manual_and_auto_coverage_gap_blocks_acceptance(tmp_path):
    model = Model()
    model.trace = Trace(bindings=(Binding(id=1, lines=(2,)),))
    correct = (EXAMPLES / "broken.v").read_text().replace("{8'b0, x}", "$signed(x)")
    result = run(
        model, "extend", "extend8", [EXAMPLES / "smoke.v"], tmp_path, auto_tb=True, seed=correct
    )
    path = Path(result["directory"])
    assert result["reason"] == "coverage_gap"
    assert (path / "round-0/regression1.log").exists()
    assert json.loads((path / "coverage.json").read_text())["missing"] == [2]
    assert not (path / "verified.v").exists()


def test_sequential_negedge_and_async_reset(tmp_path):
    from verilog_agent.eda import verify

    vectors = Vectors(
        rows=(
            Vector(case=1, inputs=(0, 0), expected=(0,)),
            Vector(case=2, inputs=(1, 1), expected=(1,)),
        )
    )
    bench = render("extend8", design(True), PLAN, vectors)
    (tmp_path / "auto_tb.v").write_text(bench)
    folder = tmp_path / "round-0"
    folder.mkdir()
    rtl = """module extend8(input clk, rst_n, input [7:0] x, output reg [15:0] y);
    always @(negedge clk or negedge rst_n) if (!rst_n) y <= 0; else y <= x;
    endmodule"""
    (folder / "dut.v").write_text(rtl)
    assert verify(folder, "extend8", ["auto_tb.v"], 10, lambda *a, **kw: None) is None
    (folder / "dut.v").write_text(rtl.replace(" or negedge rst_n", ""))
    assert verify(folder, "extend8", ["auto_tb.v"], 10, lambda *a, **kw: None).stage == "smoke"


def test_malformed_plan_and_missing_simulation_evidence():
    with pytest.raises(ValueError, match="missing"):
        check_plan(PLAN, {1, 3})
    with pytest.raises(ValueError, match="vector results"):
        simulation_coverage(PLAN, VECTORS, "VECTOR_PASS 1 1\nTEST_PASS\n")
    with pytest.raises(ValueError, match="vector results"):
        simulation_coverage(PLAN, VECTORS, "VECTOR_PASS 2 2\nVECTOR_PASS 1 1\nTEST_PASS\n")


@pytest.mark.parametrize(
    "row",
    [
        Vector(case=1, inputs=(1,), expected=(1,)),
        Vector(case=2, inputs=(256,), expected=(0,)),
        Vector(case=2, inputs=(1,), expected=()),
    ],
)
def test_bad_vectors(row):
    with pytest.raises(ValueError):
        render("extend8", design(), PLAN, Vectors(rows=(VECTORS.rows[0], row)))


def test_negative_requirement_requires_netlist_evidence():
    spec = design()
    item = {"paths": ["/clock_domains/has_clock"]}
    spec.requirements["clock_domains"] = {"has_clock": {"value": False}}
    module = {"ports": {"x": {}, "y": {}}, "cells": {}}
    netlist = {"modules": {"extend8": module}}
    assert absence_check(item, spec, netlist, "extend8")
    module["cells"]["reg0"] = {"type": "$dff"}
    assert not absence_check(item, spec, netlist, "extend8")


def test_invalid_auto_inputs_are_rejected():
    spec = design()
    spec.requirements["clock_domains"] = {"clock_count": {"value": 2}}
    with pytest.raises(ValueError, match="Multiple clocks"):
        render("extend8", spec, PLAN, VECTORS)
    with pytest.raises(ValueError, match="DUT"):
        render("bad; name", design(), PLAN, VECTORS)


def test_review_only_ids_are_not_counted_as_simulation():
    overlapping = VerificationPlan(
        cases=(Scenario(goal="port", ids=(2,)), Scenario(goal="value", ids=(1, 2))),
        review_only=(2,),
    )
    checked = check_plan(overlapping, {1, 2})
    assert len(checked.cases) == 1 and checked.cases[0].ids == (1,)
    assert checked.review_only == (2,)


def test_missing_structural_id_requires_review_but_core_still_blocks():
    spec = design()
    item = spec.requirements["requirements"][1]

    class OmitPort:
        def ask(self, *args, **kwargs):
            return Suite(cases=PLAN.cases, review_only=(), rows=VECTORS.rows)

    args = (OmitPort(), "extend", spec, {"x": 8}, {"y": 16}, None, "model", "", [])
    item["kind"] = "core"
    with pytest.raises(ValueError, match="missing"):
        plan_tests(*args)
    item["kind"] = "structural"
    plan, _, deferred = plan_tests(*args)
    assert plan.review_only == (2,) and deferred == [2]
    model = Model()
    model.trace = Trace(bindings=(Binding(id=1, lines=(1,)),))
    report = coverage(model, "extend", spec, "assign y=x;", {1: [1], 2: []}, {}, "extend8")
    assert report["missing"] == [2] and report["simulated_ids"] == [1]


def test_signed_widening_calculated_before_simulation():
    wrong = Vectors(rows=(Vector(case=1, inputs=(170,), expected=(65362,)), VECTORS.rows[1]))
    args = (design(), {"x": 8}, {"y": 16})
    kind = select_reference((EXAMPLES / "spec.txt").read_text(), *args)
    result = evaluate(kind, args[0], wrong, *args[1:])
    assert result.rows[0].expected == (0xFFAA,)
    assert select_reference("sign extend then invert", *args) == "model"


def test_accumulator_reference_continuous_across_cases():
    spec = design(True)
    timing = spec.ir.timing.model_copy(
        update={
            "reset_value": spec.ir.timing.reset_value.model_copy(
                update={"value": 0, "status": "explicit", "evidence": "0"}
            )
        }
    )
    spec = spec.model_copy(update={"ir": spec.ir.model_copy(update={"timing": timing})})
    inputs, outputs = {"din": 8, "rst_n": 1, "en": 1}, {"sum": 8}
    kind = select_reference((EXAMPLES / "sat_acc8.txt").read_text(), spec, inputs, outputs)
    assert kind == "saturating_accumulator"
    stimuli = Vectors(
        rows=tuple(
            Vector(case=i, inputs=values, expected=())
            for i, values in enumerate(
                [(3, 0, 1), (200, 1, 1), (100, 1, 0), (100, 1, 1), (10, 1, 1), (0, 0, 0)], 1
            )
        )
    )
    result = evaluate(kind, spec, stimuli, inputs, outputs)
    assert [r.expected[0] for r in result.rows] == [0, 200, 200, 255, 255, 0]


def test_port_and_bench_evidence_without_rtl_lines():
    spec = design()
    spec.requirements["ports"] = {"port_x_direction": {"value": "input"}}
    item, other = spec.requirements["requirements"]
    item["paths"] = ["/ports/port_x_direction"]
    other.update(paths=["/verification/testbench_type"], evidence="自检测试台")
    port = {"direction": "input", "bits": list(range(8))}
    netlist = {"modules": {"extend8": {"ports": {"x": port}}}}
    model = Model()
    model.trace = Trace(bindings=())
    report = coverage(model, "extend", spec, "", {1: [1, 2], 2: []}, netlist, "extend8")
    assert not report["missing"]
    assert report["requirements"][1]["passed_cases"] == [1, 2]
    port["direction"] = "output"
    assert not port_check(item, spec, netlist, "extend8")


@pytest.mark.parametrize(
    "invalid",
    [
        {"logic": logic("x")},
        {"witnesses": (Witness(case=1, step=2), Witness(case=2, step=1))},
        {"missing": ("add boundary",)},
    ],
)
def test_untrusted_suite_never_triggers_rtl_repair(tmp_path, invalid):
    model = Model()
    model.review = model.review.model_copy(update=invalid)
    report = run(
        model,
        "extend",
        "extend8",
        [],
        tmp_path,
        auto_tb=True,
        seed=(EXAMPLES / "broken.v").read_text(),
    )
    assert model.calls == [LogicSuite, IndependentReview] * 2
    assert report["status"] == "inconclusive" and report["repairs"] == 0
    root = Path(report["directory"])
    quality = json.loads((root / "verification_quality.json").read_text())
    assert quality["status"] == "rejected" and len(quality["rejections"]) == 2
    assert not (root / "round-0").exists()


def test_replan_after_missing_witness(tmp_path):
    class Missing(Model):
        def ask(self, schema, instruction, **context):
            result = super().ask(schema, instruction, **context)
            if schema is IndependentReview and self.calls.count(schema) == 1:
                return result.model_copy(update={"witnesses": result.witnesses[:1]})
            if schema is LogicSuite and self.calls.count(schema) == 2:
                assert "positive" in context["feedback"]
            return result

    model = Missing()
    correct = (EXAMPLES / "broken.v").read_text().replace("{8'b0, x}", "$signed(x)")
    report = run(model, "extend", "extend8", [], tmp_path, auto_tb=True, seed=correct)
    assert report["status"] == "passed"
    assert model.calls == [LogicSuite, IndependentReview] * 2 + [Trace]


def test_extension_adds_boundary_patterns():
    from verilog_agent.reference_model import probes
    from verilog_agent.verification import strengthen

    spec = design()
    plan = VerificationPlan(cases=(Scenario(goal="all_ones", ids=(1,)),), review_only=(2,))
    rows = Vectors(
        rows=(Vector(case=1, inputs=(1,), expected=()), Vector(case=1, inputs=(2,), expected=()))
    )
    inputs, outputs = {"x": 8}, {"y": 16}
    kind = "sign_extension"
    plan, result, report = strengthen(
        kind,
        spec,
        inputs,
        outputs,
        plan,
        evaluate(kind, spec, rows, inputs, outputs),
        probes(kind, spec, inputs),
    )
    values = {r.inputs[0]: r.expected[0] for r in result.rows}
    assert values == {1: 1, 2: 2, 0: 0, 127: 127, 128: 65408, 255: 65535}
    assert report["witnesses"][1] == 3
    assert all(not c.ids for c in plan.cases[1:])


def test_saturation_missed_by_original_sequence_is_caught(tmp_path):
    from verilog_agent.eda import verify
    from verilog_agent.reference_model import probes
    from verilog_agent.verification import strengthen

    data = design(True).ir.model_dump(mode="json")
    data["timing"].update(edge=fact("posedge"), reset_value=fact(0))
    data["module"] = fact("sat_acc8")
    data["ports"] = [
        {
            "name": fact(name),
            "width": fact(width),
            "direction": fact("output" if name == "sum" else "input"),
            "signedness": fact(None),
        }
        for name, width in (("clk", 1), ("rst_n", 1), ("en", 1), ("din", 8), ("sum", 8))
    ]
    spec = Spec.from_ir(SemanticIR.model_validate_json(json.dumps(data)))
    spec = spec.model_copy(
        update={
            "requirements": {
                "requirements": [
                    {"id": 15, "paths": ["/verification/coverage_saturation_boundary"]}
                ]
            }
        }
    )
    inputs, outputs = {"rst_n": 1, "en": 1, "din": 8}, {"sum": 8}
    kind = "saturating_accumulator"
    goals = (
        "reset",
        "hold_zero",
        "first_add",
        "accumulate",
        "overflow",
        "saturated_add",
        "saturated_hold",
        "recovery",
    )
    plan = VerificationPlan(
        cases=tuple(Scenario(goal=g, ids=(i,)) for i, g in enumerate(goals, 1)), review_only=(15,)
    )
    # Original twelve cycles from the accumulator demo. No crossing from below, no recovery.
    values = [
        (1, 0, 0, 0),
        (1, 0, 1, 255),
        (1, 1, 0, 100),
        (2, 1, 0, 50),
        (3, 1, 1, 10),
        (4, 1, 1, 20),
        (4, 1, 1, 100),
        (4, 1, 1, 125),
        (5, 1, 1, 10),
        (6, 1, 1, 200),
        (7, 1, 0, 0),
        (8, 1, 1, 1),
    ]
    old = Vectors(
        rows=tuple(Vector(case=c, inputs=(r, e, d), expected=()) for c, r, e, d in values)
    )
    old = evaluate(kind, spec, old, inputs, outputs)
    new_plan, new, report = strengthen(
        kind, spec, inputs, outputs, plan, old, probes(kind, spec, inputs)
    )
    assert {"overflow", "overflow_by_one", "hold_nonzero", "reset_nonzero", "recovery"} <= set(
        report["missing_before"]
    )
    assert new.rows[:12] == old.rows
    assert report["witnesses"][5] > 12 and report["witnesses"][8] > 12
    assert all(report["conditions"].values())
    assert 15 not in new_plan.review_only
    assert 15 in new_plan.cases[4].ids
    assert 15 not in new_plan.cases[5].ids
    for n, p, v in (("old", plan, old), ("new", new_plan, new)):
        (tmp_path / f"{n}.v").write_text(render("sat_acc8", spec, p, v))
    folder = tmp_path / "round-0"
    folder.mkdir()
    rtl = """module sat_acc8(input clk, rst_n, en, input [7:0] din, output reg [7:0] sum);
    wire [8:0] total = {1'b0,sum} + din;
    always @(posedge clk or negedge rst_n)
      if (!rst_n) sum <= 0;
      else if (en) sum <= sum == 255 ? 255 : total[7:0];
    endmodule"""

    def execute_bench(name):
        return verify(folder, "sat_acc8", [name + ".v"], 10, lambda *a, **kw: None)

    (folder / "dut.v").write_text(rtl)
    assert execute_bench("old") is None
    failure = execute_bench("new")
    assert failure.stage == "smoke" and failure.cycle > 12
    (folder / "dut.v").write_text(rtl.replace("sum == 255", "total > 255"))
    assert execute_bench("new") is None


def test_manual_wrong_expected_is_not_repaired_as_rtl(tmp_path):
    model = Model()
    bench = tmp_path / "wrong_expected.v"
    bench.write_text((EXAMPLES / "smoke.v").read_text().replace("ffff", "00ff"))
    correct = (EXAMPLES / "broken.v").read_text().replace("{8'b0, x}", "$signed(x)")
    result = run(
        model, (EXAMPLES / "spec.txt").read_text(), "extend8", [bench], tmp_path, seed=correct
    )
    assert result["reason"] == "oracle_error" and result["repairs"] == 0
    entry = json.loads((Path(result["directory"]) / "repair_history.json").read_text())["history"][
        0
    ]
    assert entry["origin"] == "oracle"
    assert "reference=ffff" in entry["diagnostic"]["message"]


def test_auto_progress_promotes_longer_verified_prefix(tmp_path):
    class Steps(Model):
        def repair(self, task, spec, hints, source, diagnostic):
            if diagnostic.cycle == 1:
                return Patch(old="{8'b0, x}", new="16'hffff")
            assert source.count("16'hffff") == 1
            return Patch(old="16'hffff", new="$signed(x)")

    model = Steps()
    result = run(
        model,
        (EXAMPLES / "spec.txt").read_text(),
        "extend8",
        [],
        tmp_path,
        auto_tb=True,
        seed=(EXAMPLES / "broken.v").read_text(),
    )
    root = Path(result["directory"])
    entries = json.loads((root / "repair_history.json").read_text())["history"]
    assert [entry["outcome"] for entry in entries] == ["baseline", "improved", "passed"]
    assert entries[1]["progress"][1] == 1 and entries[2]["base_round"] == 1
    assert model.calls == [Suite, Trace]


class Clocked(Model):
    def __init__(self, alternate=None):
        super().__init__()
        self.alternate = alternate

    def parse(self, task, emit=None):
        return design(True)

    def repair(self, *args):
        pytest.fail("unconfirmed model feedback must not change RTL")

    def ask(self, schema, instruction, **context):
        from verilog_agent.cycle_model import Equations, Observation, Register
        from verilog_agent.verification_planner import (
            CycleAudit,
            CycleCase,
            CycleSuite,
            Segment,
        )

        if schema is Trace:
            return self.trace
        assert "rtl" not in context and "expected" not in context and "equations" not in context
        self.calls.append(schema)
        expr = "x if rst_n else 0"
        if schema is CycleAudit and self.alternate:
            expr = self.alternate
        program = Equations(
            registers=(Register(name="r", width=16, update=expr),),
            outputs=(Observation(name="y", expression="r"),),
        )
        if schema is CycleAudit:
            return CycleAudit(equations=program, witnesses=(Witness(case=1, step=2),), missing=())
        assert schema is CycleSuite
        return CycleSuite(
            cases=(
                CycleCase(
                    goal="capture",
                    ids=(1,),
                    segments=(Segment(inputs=(0, 0), repeat=1), Segment(inputs=(9, 1), repeat=3)),
                ),
            ),
            review_only=(2,),
            equations=program,
        )


CAPTURE = """module extend8(input clk, rst_n, input [7:0] x, output reg [15:0] y);
always @(negedge clk or negedge rst_n) if (!rst_n) y <= 0; else y <= x;
endmodule"""


def test_clocked_reference_checked_with_real_tools(tmp_path):
    result = run(Clocked(), "capture", "extend8", [], tmp_path, auto_tb=True, seed=CAPTURE)
    root = Path(result["directory"])
    assert result["status"] == "passed"
    quality = json.loads((root / "verification_quality.json").read_text())
    assert quality["vectors"] == 4 and quality["witnesses"] == {"1": 4}
    assert len(quality["startup"]) == 2
    assert (root / "cycle_models.json").exists()
    assert (root / "round-0/startup1.log").read_text().startswith("TEST_PASS")


def test_clocked_disagreement_never_patches(tmp_path):
    result = run(Clocked("0"), "capture", "extend8", [], tmp_path, auto_tb=True, seed=CAPTURE)
    assert result["status"] == "inconclusive" and result["repairs"] == 0
    assert "disagree" in result["reason"]
    assert not (Path(result["directory"]) / "round-0").exists()


@pytest.mark.parametrize(
    "bug,stage",
    [
        ("if (!rst_n) y <= x[0] ? 16'bx : 0; else y <= x;", "startup1"),
        ("if (!rst_n) y <= 0; else y <= x + 1;", "smoke"),
    ],
)
def test_startup_and_behavior_conflicts_preserve_candidate(tmp_path, bug, stage):
    rtl = CAPTURE.replace("if (!rst_n) y <= 0; else y <= x;", bug)
    result = run(Clocked(), "capture", "extend8", [], tmp_path, auto_tb=True, seed=rtl)
    root = Path(result["directory"])
    assert result["status"] == "inconclusive" and result["repairs"] == 0
    assert result["reason"].startswith(stage)
    assert (root / "round-0/dut.v").read_text() == rtl
    assert not (root / "verified.v").exists()


def test_probe_preserves_controls_and_catches_disconnected_bus(tmp_path):
    from verilog_agent.verification_planner import CycleSuite, Segment

    class Zeros(Clocked):
        def ask(self, schema, instruction, **context):
            response = super().ask(schema, instruction, **context)
            if schema is CycleSuite:
                case = response.cases[0].model_copy(
                    update={
                        "segments": (
                            Segment(inputs=(0, 0), repeat=1),
                            Segment(inputs=(0, 1), repeat=1),
                        )
                    }
                )
                return response.model_copy(update={"cases": (case,)})
            return response

    rtl = CAPTURE.replace("else y <= x;", "else y <= 0;")
    result = run(Zeros(), "capture", "extend8", [], tmp_path, auto_tb=True, seed=rtl)
    assert result["status"] == "inconclusive" and result["repairs"] == 0
    root = Path(result["directory"])
    rows = json.loads((root / "vectors.json").read_text())["rows"]
    assert [r["inputs"] for r in rows] == [[0, 0], [0, 1], [128, 0], [255, 1]]
    assert "cycle=4" in result["reason"]


@pytest.mark.parametrize("lines,missing", [((2,), []), ((1,), [1]), ((500,), [1]), ((), [1])])
def test_targeted_behavior_trace_requires_valid_evidence(lines, missing):
    spec = design()
    spec.requirements["requirements"][0]["paths"] = ["/behavior/extend"]

    class Recheck:
        def ask(self, schema, prompt, **context):
            assert schema is Trace
            if len(context["requirements"]) == 2:
                return Trace(bindings=(Binding(id=2, lines=(1,)),))
            assert context["requirements"] == [(1, "sign extend")]
            return Trace(bindings=(Binding(id=1, lines=lines),))

    report = coverage(
        Recheck(),
        "extend",
        spec,
        "module demo;\nassign y=$signed(x);\nendmodule",
        {1: [1], 2: []},
        {"modules": {}},
        "demo",
    )
    assert report["trace_rechecked"] == [1]
    assert report["missing"] == missing


def test_clocked_review_alone_never_rewrites_or_skips_coverage(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from verilog_agent.generation import CodeReview, DesignPlan

    state = {
        "files": {"extend8": CAPTURE},
        "review": CodeReview(errors=("possible reset conflict",), warnings=()),
        "plan": DesignPlan(
            blocks=(), signals=(), datapath="", control_and_timing="", verification_goals=()
        ),
    }
    monkeypatch.setattr(
        "verilog_agent.agent.workflow", lambda *a: SimpleNamespace(invoke=lambda _: state)
    )
    result = run(Clocked(), "capture", "extend8", [], tmp_path, auto_tb=True)
    assert result["reason"] == "passed_with_review_warning" and result["repairs"] == 0
    assert (Path(result["directory"]) / "coverage.json").exists()

    model = Clocked()
    model.trace = Trace(bindings=())
    result = run(model, "capture", "extend8", [], tmp_path, auto_tb=True)
    assert result["reason"] == "coverage_gap" and result["repairs"] == 0
    assert not (Path(result["directory"]) / "verified.v").exists()


@pytest.mark.parametrize("width", [3, 17, 93, 256])
def test_combinational_rules_bit_width_signedness_and_output_order(width):
    rules = Logic(outputs=(
        Observation(name="ones", expression=f"popcount(~word, {width})"),
        Observation(name="delta", expression=f"signed(word, {width}) - bias"),
        Observation(name="parity", expression=f"popcount(word, {width}) & 1"),
    ))
    machine = Machine(rules, {"word": width, "bias": 3}, {"delta": 6, "ones": 9, "parity": 1})
    assert list(machine.trace([((1 << width) - 1, 3), (0, 2)])) == [
        (60, 0, width % 2), (62, width, 0)
    ]


def test_boundary_probes_detect_hidden_disagreement(tmp_path):
    from verilog_agent.verification_planner import boundary_inputs

    assert set(boundary_inputs({"a": 2, "b": 1})) == {
        (a, b) for a in range(4) for b in (0, 1)
    }
    model = Model()
    # Both planned rows agree. A generated probe with the MSB set distinguishes them.
    model.review = model.review.model_copy(update={"logic": logic("x - 256 if x > 128 else x")})
    result = run(model, "extend", "extend8", [], tmp_path, auto_tb=True,
                 seed=(EXAMPLES / "broken.v").read_text())
    assert result["status"] == "inconclusive" and result["repairs"] == 0
    assert "inputs=(128,)" in result["reason"]


def test_two_matching_wrong_rules_do_not_rewrite_correct_rtl(tmp_path):
    class Wrong(Model):
        def ask(self, schema, instruction, **context):
            response = super().ask(schema, instruction, **context)
            if schema in (LogicSuite, IndependentReview):
                assert "logic" not in context and "rtl" not in context
                return response.model_copy(update={"logic": logic("x")})
            return response

        def repair(self, *args):
            pytest.fail("model-derived rules cannot authorize RTL repair")

    rtl = (EXAMPLES / "broken.v").read_text().replace("{8'b0, x}", "$signed(x)")
    result = run(Wrong(), "preserve negative inputs", "extend8", [], tmp_path,
                 auto_tb=True, seed=rtl)
    root = Path(result["directory"])
    assert result["status"] == "inconclusive" and result["repairs"] == 0
    assert (root / "round-0/dut.v").read_text() == rtl
    assert (root / "combinational_models.json").is_file()
    assert not (root / "verified.v").exists()
    quality = json.loads((root / "verification_quality.json").read_text())
    assert quality["on_mismatch"] == "stop_inconclusive"
    assert quality["conflict"]["cycle"] == 1
    history = json.loads((root / "repair_history.json").read_text())["history"]
    assert history[0]["origin"] == "oracle"
    assert history[0]["diagnostic"]["actual"] == "ffff"
