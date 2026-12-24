from unittest.mock import Mock

import pytest

from verilog_agent.agent import Demo
from verilog_agent.routing import Judgment, RouteReview, decide, level


def spec(count=0, timing="sequential", ports="clk x y", **facts):
    return (
        Demo()
        .parse("")
        .model_copy(
            update={
                "requirements": {"requirements": [{}] * count, **facts},
                "ports": ports,
                "timing": timing,
            }
        )
    )


def test_thresholds():
    assert [level(n) for n in range(11)] == (
        ["simple"] * 2 + ["medium"] * 3 + ["complex"] * 4 + ["advanced"] * 2
    )


@pytest.mark.parametrize("count", [0, 9, 10, 19, 20, 50])
def test_atom_count_never_changes_route(count):
    decision = decide("计数", spec(count, ports="a b c d e f"))
    assert decision.score == 1 and decision.mode == "direct"
    assert "requirement_count" not in decision.features
    assert decision.score_breakdown["interface"] == 0


def test_all_features_and_no_extra_call():
    ask = Mock()
    decision = decide(
        "参数化UART，含 FIFO 子模块，流水线、状态机、跨时钟域同步",
        spec(25, ports="a b c d e f g"),
        ask,
    )
    assert decision.score == sum(decision.score_breakdown.values()) == 18
    assert decision.complexity == "advanced"
    assert decision.mode == "hierarchical"
    ask.assert_not_called()


def test_ir_facts_and_decisions():
    data = spec(
        features={"has_fsm": {"value": True}},
        parameters={"pipeline_stages": {"value": 3}},
        decisions={"clock_count": {"value": 2, "source": "answer"}},
    )
    decision = decide("控制器", data)
    assert not decision.features["fsm"] and not decision.features["datapath"]
    assert decision.overrides == ("cdc",)
    assert decision.complexity == "advanced"
    assert decision.mode == "planned"


@pytest.mark.parametrize(
    "task,score",
    [
        ("parameterized FIFO", 4),
        ("FSM FIFO", 5),
        ("parameterized UART FIFO FSM", 8),
        ("UART FIFO FSM pipeline", 9),
    ],
)
def test_only_the_planning_boundary_triggers_score_review(task, score):
    ask = Mock()
    decision = decide(task, spec(), ask)
    assert decision.score == score
    assert decision.mode == "planned"
    ask.assert_not_called()


@pytest.mark.parametrize(
    "task,mode",
    [
        ("UART FIFO with no submodules", "planned"),
        ("FIFO interfaces with external submodules", "planned"),
        ("单模块，内部包含 FIFO 子模块的功能", "planned"),
        ("UART，使用 FIFO 子模块", "hierarchical"),
        ("Implement two modules", "hierarchical"),
        ("Instantiate a FIFO submodule", "hierarchical"),
        ("Do not use submodules", "direct"),
    ],
)
def test_hierarchy_requires_explicit_request(task, mode):
    assert decide(task, spec()).mode == mode


def test_negation_and_single_module():
    decision = decide("单模块，禁止使用 FIFO，不需要状态机，无需双时钟", spec())
    assert decision.score == 1
    assert decision.mode == "direct"
    assert decide("单模块双时钟异步 FIFO", spec()).mode == "planned"


def test_semantic_review_changes_level_once():
    ask = Mock(
        return_value=RouteReview(
            judgments=(Judgment(feature="fsm", present=True, evidence="三个状态之间转移"),)
        )
    )
    decision = decide("控制器在三个状态之间转移", spec(), ask)
    ask.assert_called_once()
    assert decision.initial_score == 1 and decision.score == 3
    assert decision.review_status == "reviewed"
    assert decision.mode == "planned"


def test_missing_info_and_conflicts():
    ask = Mock(return_value=RouteReview(judgments=()))
    assert decide("逻辑", spec(timing="unknown"), ask).triggers == ("missing_info",)
    result = decide("FIFO", spec(decisions={"memory": {"value": False, "source": "answer"}}), ask)
    assert result.triggers == ("conflict",)
    assert ask.call_count == 2


@pytest.mark.parametrize(
    "bad",
    [
        Mock(side_effect=TimeoutError()),
        Mock(side_effect=RuntimeError("provider private detail")),
        Mock(return_value={"score": 99}),
        Mock(
            return_value=RouteReview(
                judgments=(
                    Judgment(feature="memory", present=True, evidence="控制器"),
                    Judgment(feature="fsm", present=True, evidence="虚构内容"),
                )
            )
        ),
    ],
)
def test_fallback_is_atomic(bad):
    result = decide("控制器", spec(), bad)
    assert result.review_status == "fallback" and result.fallback_reason
    assert not result.corrections and result.score == result.initial_score == 1
    assert "private" not in result.model_dump_json()
