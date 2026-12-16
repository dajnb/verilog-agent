import json
from pathlib import Path

import pytest

from verilog_agent.agent import EXAMPLES, Demo, run
from verilog_agent.models import Spec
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
    Scenario,
    Suite,
    Vector,
    Vectors,
    VerificationPlan,
    check_plan,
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


class Model(Demo):
    def __init__(self):
        self.calls = []
        self.trace = Trace(bindings=(Binding(id=1, lines=(2,)), Binding(id=2, lines=(1,))))

    def parse(self, task, emit=None):
        return design()

    def ask(self, schema, instruction, **context):
        self.calls.append(schema)
        if schema is not Trace:
            assert "rtl" not in context
        return {Suite: Suite(**PLAN.model_dump(), rows=VECTORS.rows), Trace: self.trace}[schema]


def test_auto_repair_keeps_original_oracle(tmp_path):
    model = Model()
    report = run(
        model,
        "extend",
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
