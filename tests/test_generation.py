import json
from graphlib import CycleError
from pathlib import Path

import pytest

from verilog_agent.agent import EXAMPLES, Demo, run
from verilog_agent.generation import (
    Block,
    CodeReview,
    DesignPlan,
    Generated,
    context,
    ordered,
    route,
    workflow,
)
from verilog_agent.routing import RouteReview


def block(name, deps=()):
    return Block(name=name, interface="x,y", responsibility="sign extend", dependencies=deps)


def design(*blocks):
    return DesignPlan(
        blocks=blocks,
        signals=(),
        datapath="x to y",
        control_and_timing="comb",
        verification_goals=(),
    )


class Fake(Demo):
    def ask(self, schema, prompt, **inputs):
        if schema is RouteReview:
            return RouteReview(judgments=())
        if schema is DesignPlan:
            if "submodule" in inputs["task"]:
                return design(block("extend8", ("pad",)), block("pad"))
            return design(block("extend8"))
        if schema is Generated:
            target = inputs["target"]
            if target == "pad":
                rtl = "module pad(input x, output [7:0] p); assign p={8{x}}; endmodule"
            elif inputs["dependency_interfaces"]:
                assert "module pad" in inputs["dependency_interfaces"]["pad"]
                rtl = "module extend8(input [7:0] x,output [15:0] y); pad u(x[7],y[15:8]); assign y[7:0]=x; endmodule"
            else:
                rtl = (
                    "module extend8(input [7:0] x,output [15:0] y); assign y=$signed(x); endmodule"
                )
            return Generated(rtl=rtl, implemented_ids=(), assumptions=(), unresolved=())
        assert schema is CodeReview
        return CodeReview(errors=(), warnings=())


@pytest.mark.parametrize(
    "task,timing,mode",
    [
        ("extend", "combinational", "direct"),
        ("register", "sequential", "direct"),
        ("parameterized register", "sequential", "planned"),
        ("FSM FIFO", "sequential", "planned"),
        ("parameterized UART FIFO FSM pipeline", "sequential", "planned"),
        ("use submodule", "combinational", "hierarchical"),
    ],
)
def test_routes(task, timing, mode):
    spec = Demo().parse(task).model_copy(update={"timing": timing})
    result = workflow(Fake(), lambda *a, **k: None).invoke(
        {"task": task, "spec": spec, "top": "extend8", "hints": ["a", "a"]}
    )
    assert result["mode"] == mode
    assert result["routing"].mode == mode
    if mode != "hierarchical":
        assert list(result["files"]) == ["extend8"]
        assert not result["plan"].blocks[0].dependencies
    assert result["context"]["hints"] == ["a"]
    with pytest.raises(ValueError, match="budget"):
        context(result, budget=1)


def test_hierarchy_eda(tmp_path):
    report = run(
        Fake(),
        "use submodule",
        "extend8",
        [EXAMPLES / "smoke.v", EXAMPLES / "regression.v"],
        tmp_path,
    )
    root = Path(report["directory"])
    assert report["status"] == "passed"
    decision = json.loads((root / "routing.json").read_text())
    assert decision["overrides"] == ["explicit_modules"]
    assert decision["mode"] == "hierarchical"
    assert (root / "generated/pad.v").exists()
    assert (root / "code_review.json").exists()


def test_bad_dag():
    with pytest.raises(CycleError):
        ordered(design(block("x", ("y",)), block("y", ("x",))), "x", True)
    with pytest.raises(ValueError, match="Undefined"):
        ordered(design(block("x", ("y",))), "x", True)


def test_review_blocks_acceptance(tmp_path):
    class Reject(Fake):
        def ask(self, schema, prompt, **inputs):
            if schema is CodeReview:
                return CodeReview(errors=("missing behavior",), warnings=())
            return super().ask(schema, prompt, **inputs)

    result = run(Reject(), "extend", "extend8", [EXAMPLES / "smoke.v"], tmp_path, max_repairs=0)
    assert result["reason"] == "repair_limit"
    assert not (Path(result["directory"]) / "verified.v").exists()


def test_elaborated_interface_mismatch(tmp_path):
    from types import SimpleNamespace

    from verilog_agent.eda import check_interface
    from verilog_agent.semantic_ir.schema import Fact, Port

    (tmp_path / "dut.v").write_text((EXAMPLES / "broken.v").read_text())
    port = Port.model_validate(
        {
            "name": {"value": "x", "status": "explicit", "evidence": "x"},
            "direction": {"value": "input", "status": "explicit", "evidence": "input"},
            "width": {"value": 16, "status": "explicit", "evidence": "16"},
            "signedness": Fact[str](value=None, status="unknown", evidence=None).model_dump(),
        }
    )
    error = check_interface(
        tmp_path, "extend8", SimpleNamespace(ports=[port]), 10, lambda *a, **kw: None
    )
    assert error.kind == "interface" and "expected 16, got 8" in error.message


def test_many_facts_do_not_force_submodules():
    spec = (
        Demo().parse("accumulate").model_copy(update={"requirements": {"requirements": [{}] * 25}})
    )
    assert route("饱和累加器", spec) == "simple"
    assert route("同步FIFO设计", spec) == "medium"


def test_review_changes_graph_path():
    from verilog_agent.routing import Judgment

    class Controller(Fake):
        def ask(self, schema, prompt, **inputs):
            if schema is RouteReview:
                return RouteReview(
                    judgments=(Judgment(feature="fsm", present=True, evidence="状态转移"),)
                )
            return super().ask(schema, prompt, **inputs)

    spec = Demo().parse("").model_copy(update={"timing": "sequential"})
    result = workflow(Controller(), lambda *args, **kw: None).invoke(
        {"task": "控制器状态转移", "spec": spec, "top": "extend8", "hints": []}
    )
    assert result["routing"].initial_score == 1
    assert result["mode"] == "planned"
    assert result["plan"].datapath == "x to y"


def test_candidate_survives_rejected_verification_plan(tmp_path):
    report = run(Fake(), "extend", "extend8", [], tmp_path, auto_tb=True)
    root = Path(report["directory"])
    assert report["status"] == "error" and report["repairs"] == 0
    assert (root / "generated/extend8.v").exists()
    assert not (root / "verified.v").exists()
    assert not (root / "round-0").exists()
