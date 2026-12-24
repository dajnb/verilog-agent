import json
from pathlib import Path

import pytest

from verilog_agent.agent import EXAMPLES, Demo, run
from verilog_agent.generation import Block, CodeReview, DesignPlan, Generated
from verilog_agent.models import Patch

TASK = (EXAMPLES / "spec.txt").read_text()
BAD = (EXAMPLES / "broken.v").read_text()
OLD = "{8'b0, x}"
GOOD = BAD.replace(OLD, "$signed(x)")
TESTS = [EXAMPLES / "smoke.v", EXAMPLES / "regression.v"]


def trial(tmp_path, model, tests=TESTS, **kwargs):
    events = []
    report = run(model, TASK, "extend8", tests, tmp_path, seed=BAD, display=events.append, **kwargs)
    root = Path(report["directory"])
    data = json.loads((root / "repair_history.json").read_text())
    assert data["best_round"] == report["best_round"]
    return report, root, data["history"], events


class Replan(Demo):
    def __init__(self, replacement):
        self.replacement = replacement
        self.plans = 0

    def repair(self, *args):
        return Patch(old=OLD, new=self.replacement)

    def ask(self, schema, prompt, **context):
        if schema is DesignPlan:
            self.plans += 1
            assert context["repair_feedback"]["base_round"] == 0
            assert context["repair_feedback"]["diagnostic"]["kind"] == "sign_extension"
            return DesignPlan(
                blocks=(
                    Block(
                        name="extend8", interface="x,y", responsibility="extend", dependencies=()
                    ),
                ),
                signals=(),
                datapath="signed x",
                control_and_timing="combinational",
                verification_goals=(),
            )
        if schema is Generated:
            assert context["repair_feedback"]["attempts"][-1]["outcome"] in (
                "rollback",
                "repeated_candidate",
            )
            return Generated(rtl=GOOD, implemented_ids=(), assumptions=(), unresolved=())
        assert schema is CodeReview
        return CodeReview(errors=(), warnings=())


@pytest.mark.parametrize(
    "replacement,reason",
    [("bad )", "regression"), ("16'h0", "no_progress"), (OLD, "repeated_candidate")],
)
def test_stalled_patch_replans_once(tmp_path, replacement, reason):
    model = Replan(replacement)
    result, root, history, events = trial(tmp_path, model, max_repairs=2)
    assert result["status"] == "passed" and result["repairs"] == 2
    assert [entry["method"] for entry in history] == ["seed", "patch", "replan"]
    assert history[-1]["base_round"] == 0 and history[-1]["outcome"] == "passed"
    assert any(e["event"] == "rollback" and e["reason"] == reason for e in events)
    assert model.plans == 1
    assert (root / "round-2/design_plan.json").exists()
    assert (root / "verified.v").read_text() == GOOD
    assert "256 vectors passed" in (root / "round-2/regression1.log").read_text()
    assert (root / "tb0.v").read_bytes() == TESTS[0].read_bytes()


def test_preserve_best_unverified_candidate_after_regression(tmp_path):
    class Steps(Demo):
        def repair(self, task, spec, hints, source, diagnostic):
            if source == BAD:
                return Patch(old=OLD, new="16'hffff")
            assert diagnostic.stage == "regression1"
            return Patch(old="16'hffff", new="bad )")

    result, root, history, _events = trial(tmp_path, Steps(), max_repairs=2)
    assert result["reason"] == "repair_limit" and result["best_round"] == 1
    assert [r["outcome"] for r in history] == ["baseline", "improved", "rollback"]
    assert history[2]["location"].startswith("dut.v:")
    assert (root / "best_candidate.v").read_text() == BAD.replace(OLD, "16'hffff")
    assert not (root / "verified.v").exists()


def test_next_patch_uses_restored_source_and_previous_diagnostic(tmp_path):
    class Steps(Demo):
        def repair(self, task, spec, hints, source, diagnostic):
            assert source == BAD and diagnostic.stage == "smoke"
            if len(diagnostic.history) == 1:
                return Patch(old=OLD, new="bad )")
            assert diagnostic.history[-1]["outcome"] == "rollback"
            assert "bad )" in diagnostic.history[-1]["change"]
            return Patch(old=OLD, new="$signed(x)")

    result, _root, history, _events = trial(tmp_path, Steps())
    assert result["status"] == "passed" and result["repairs"] == 2
    assert history[2]["base_round"] == 0


@pytest.mark.parametrize(
    "tb",
    [
        "module tb; initial begin #1; $finish; end endmodule",
        "module tb; initial begin syntax error! end endmodule",
        "module wrong_top; endmodule",
        "module tb; nonexistent_helper helper(); endmodule",
    ],
)
def test_bad_bench_does_not_repair_rtl(tmp_path, tb):
    test = tmp_path / "test.v"
    test.write_text(tb)
    result, _root, history, events = trial(tmp_path, Demo(), [test])
    assert result["reason"] == "testbench_error" and result["repairs"] == 0
    assert history[0]["origin"] == "testbench"
    assert not any(e["event"] == "patch" for e in events)


def test_no_replan_at_budget_limit(tmp_path):
    model = Replan("bad )")
    result, root, _history, _events = trial(tmp_path, model, max_repairs=1)
    assert result["reason"] == "repair_limit"
    assert model.plans == 0 and result["best_round"] == 0
    assert (root / "best_candidate.v").read_text() == BAD


def test_tool_failure_stops_without_rtl_patch(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    result, root, history, _events = trial(tmp_path, Demo())
    assert result["status"] == "tool_error"
    assert history[0]["origin"] == "tool"
    assert result["repairs"] == 0 and not (root / "verified.v").exists()


def test_no_second_replan_or_repeated_eda(tmp_path):
    class Stalled(Replan):
        def ask(self, schema, prompt, **context):
            result = super().ask(schema, prompt, **context)
            if schema is Generated:
                return result.model_copy(update={"rtl": BAD})
            return result

    model = Stalled(OLD)
    result, root, history, _ = trial(tmp_path, model, max_repairs=3)
    assert model.plans == 1
    assert result["reason"] == "repeated_candidate"
    assert [h["method"] for h in history] == ["seed", "patch", "replan", "patch"]
    assert not (root / "round-1").exists() and not (root / "verified.v").exists()
