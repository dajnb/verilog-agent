"""Script only model outputs. Exercise the real loop, local index, Icarus and Yosys."""

import json
from pathlib import Path

import pytest

from verilog_agent.agent import EXAMPLES, Demo, run
from verilog_agent.generation import Block, CodeReview, DesignPlan, Generated
from verilog_agent.models import Patch
from verilog_agent.supervisor import MAX_INPUT_BYTES
from verilog_agent.verification import VerificationExecutor

BAD = (EXAMPLES / "broken.v").read_text()
OLD = "{8'b0, x}"
GOOD = BAD.replace(OLD, "$signed(x)")
TASK = (EXAMPLES / "spec.txt").read_text()
TESTS = [EXAMPLES / "smoke.v", EXAMPLES / "regression.v"]


@pytest.fixture(autouse=True)
def enable(monkeypatch):
    monkeypatch.setenv("VERILOG_AGENT_SUPERVISOR", "1")
    monkeypatch.setenv("VERILOG_AGENT_RAG", "1")
    monkeypatch.setenv("VERILOG_AGENT_RAG_MODE", "sparse")


class Script(Demo):
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.snapshots = []

    def supervise(self, **data):
        assert len(json.dumps(data, ensure_ascii=False).encode()) <= MAX_INPUT_BYTES
        self.snapshots.append(data)
        action = next(self.actions)
        if action == "timeout":
            raise RuntimeError("provider error")
        return {"action": action, "reason": "test", "focus": "saturation accumulator"}

    def ask(self, schema, instruction, **inputs):
        if schema is DesignPlan:
            assert inputs["repair_feedback"]["base_round"] == 0
            return DesignPlan(
                blocks=(
                    Block(
                        name="extend8", interface="x,y", responsibility="extend", dependencies=()
                    ),
                ),
                signals=(),
                datapath="signed",
                control_and_timing="comb",
                verification_goals=(),
            )
        if schema is Generated:
            assert "rtl_references" not in inputs["context"]
            return Generated(rtl=GOOD, implemented_ids=(), assumptions=(), unresolved=())
        assert schema is CodeReview
        return CodeReview(errors=(), warnings=())


def trial(tmp_path, model, seed=BAD, task=TASK, top="extend8", tests=TESTS, **opts):
    report = run(model, task, top, tests, tmp_path, seed=seed, display=lambda _: None, **opts)
    root = Path(report["directory"])
    steps = json.loads((root / "repair_history.json").read_text())["supervisor"]
    assert len(steps) == report.get("supervisor_decisions", 0) == len(model.snapshots)
    return report, root, steps


def test_no_supervisor_on_pass_limit_bad_bench_or_disabled(tmp_path, monkeypatch):
    model = Script()
    assert trial(tmp_path, model, GOOD)[0]["status"] == "passed"
    assert trial(tmp_path, model, max_repairs=0)[0]["reason"] == "repair_limit"
    bad = tmp_path / "bad.v"
    bad.write_text("module tb; initial $finish; endmodule")
    assert trial(tmp_path, model, tests=[bad])[0]["reason"] == "testbench_error"
    monkeypatch.setenv("VERILOG_AGENT_SUPERVISOR", "0")
    assert trial(tmp_path, model)[0]["status"] == "passed"
    assert not model.snapshots


def test_repeat_forces_change_and_replans_from_best(tmp_path):
    class Stalled(Script):
        def repair(self, *args):
            return Patch(old=OLD, new="16'h0")

    model = Stalled("patch", "replan")
    result, root, steps = trial(tmp_path, model)
    assert result["status"] == "passed" and result["repairs"] == 2
    assert steps[-1]["repeated_failure"] and "patch" not in steps[-1]["allowed"]
    assert model.snapshots[-1]["history"][-1][2] == "rollback"
    assert steps[-1]["base_round"] == 0
    assert (root / "round-2/design_plan.json").exists()
    assert "256 vectors passed" in (root / "round-2/regression1.log").read_text()
    assert (root / "verified.v").read_text() == GOOD


def test_review_then_real_rag_then_patch(tmp_path):
    class Accumulator(Script):
        def parse(self, *args):
            return (
                super()
                .parse(*args)
                .model_copy(
                    update={"timing": "sequential", "signedness": "unsigned", "function": "sat_acc"}
                )
            )

        def repair(self, task, spec, hints, source, diagnostic):
            assert any("arithmetic.sat_acc.al" in hint for hint in hints)
            return Patch(old="sum + din", new="(sum > 255 - din) ? 255 : sum + din")

    spec = (EXAMPLES / "sat_acc8.txt").read_text()
    rtl = (
        spec.splitlines()[-1]
        + """
    always @(posedge clk or negedge rst_n)
      if (!rst_n) sum <= 0;
      else if (en) sum <= sum + din;
    endmodule
    """
    )
    model = Accumulator("review_test", "retrieve", "patch")
    tb = EXAMPLES / "sat_acc8_tb.v"
    report, root, steps = trial(tmp_path, model, rtl, spec, "sat_acc8", [tb], max_repairs=1)
    assert report["status"] == "passed" and report["repairs"] == 1
    assert steps[0]["result"] == "reproduced"
    assert "arithmetic.sat_acc.al" in steps[1]["result"]
    assert model.snapshots[-1]["actions"][-1][1] == steps[1]["result"]
    assert "review_test" not in steps[-1]["allowed"] and "retrieve" not in steps[-1]["allowed"]
    assert (root / "review-0/dut.v").read_text() == rtl
    assert (root / "tb0.v").read_bytes() == tb.read_bytes()
    assert (root / "round-1/synthesis.log").exists()


def test_disputed_replay_cannot_authorize_patch_or_pass(tmp_path, monkeypatch):
    verify = VerificationExecutor.verify

    def flaky(self, folder):
        if folder.name.startswith("review-"):
            return None
        return verify(self, folder)

    monkeypatch.setattr(VerificationExecutor, "verify", flaky)
    result, root, steps = trial(tmp_path, Script("review_test"))
    assert result["status"] == "inconclusive" and result["repairs"] == 0
    assert steps[0]["result"] == "not_reproduced"
    assert not (root / "verified.v").exists()


@pytest.mark.parametrize("action", ["finish", "retrieve", "timeout"])
def test_invalid_or_disabled_decision_falls_back_and_verifies(tmp_path, action):
    model = Script(action)
    result, root, steps = trial(tmp_path, model, task=TASK + "验证" * 5000, dynamic=False)
    assert steps[0]["action"] == "patch" and steps[0]["fallback"]
    assert result["status"] == "passed"
    assert (root / "round-1/synthesis.log").exists()


def test_stop_and_budget_never_approve_a_failed_candidate(tmp_path, monkeypatch):
    result, root, _ = trial(tmp_path, Script("stop"))
    assert result["reason"] == "supervisor_stop" and not (root / "verified.v").exists()
    monkeypatch.setattr("verilog_agent.supervisor.MAX_DECISIONS", 1)

    class BadPatch(Script):
        def repair(self, *args):
            return Patch(old=OLD, new=OLD)

    result, root, steps = trial(tmp_path, BadPatch("patch"))
    assert result["reason"] == "supervisor_limit"
    assert len(steps) == 1 and result["repairs"] == 1
    assert not (root / "verified.v").exists()
