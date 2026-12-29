import json
from types import SimpleNamespace

from verilog_agent.cli import display
from verilog_agent.failure import finalize
from verilog_agent.guidance import focus_checks, plan_issue


def example(*texts):
    items = [{"id": i, "summary": "abstract", "evidence": text} for i, text in enumerate(texts, 1)]
    spec = SimpleNamespace(requirements={"requirements": items}, ir=None)
    return SimpleNamespace(spec=spec, benches=[])


def test_rejections_translated_only_for_readers(tmp_path, capsys):
    raw = "cases/4/segments: Tuple should have at most 10 items after validation, not 15"
    earlier = "Exercise a visible output transition after initialization"
    (tmp_path / "verification_quality.json").write_text(json.dumps({"rejections": [earlier, raw]}))
    warning = {"stage": "verification_unavailable", "reason": raw}
    result = {
        "status": "partial",
        "directory": str(tmp_path),
        "best_round": 0,
        "repairs": 0,
        "reason": "functional_test_unavailable",
        "verification": {"warnings": [warning]},
    }
    executor = example("每帧包含起始位、7 位数据和停止位。", "若停止位无效，等待直到线路恢复。")
    finalize(result, 3, executor=executor, source="module rx; endmodule")
    report = (tmp_path / "delivery.md").read_text()
    data = json.loads((tmp_path / "delivery.json").read_text())
    assert data["verification"]["warnings"] == [warning] and data["grade"] == "C"
    assert not data["verified"] and data["partial_requirements"] == []
    assert "仿真未能开始" in report and "预期输出始终相同" in report
    assert "第 5 个测试场景包含 15 个输入片段" in report and "最多允许 10 个" in report
    assert "7 个数据位" in report and "停止位条件" in report and "done" not in report
    display({"event": "verification_unavailable", "round": 0, "reason": raw})
    display(dict(event="finish", round=0, **result))
    output = capsys.readouterr().out
    assert "第 5 个测试场景" in output
    for error in (raw, earlier, result["reason"]):
        assert error not in report + output


def test_only_pending_original_clauses_and_failed_scenario_first():
    executor = example(
        "FIFO 满时忽略写入。",
        "输出延迟两个周期。",
        "检查溢出。",
        "使能时加载。",
        "Synchronous reset.",
        "module t(input enable, output full);",
    )
    executor.plan = SimpleNamespace(cases=[SimpleNamespace(ids=[5])])
    data = {
        "verified": False,
        "candidate": "candidate.v",
        "unconfirmed_ids": [2, 3, 4, 5, 6],
        "vectors": {"case": 1},
        "attribution": {},
    }
    checks = focus_checks(data, executor)
    assert len(checks) == 3 and checks[0]["ids"] == [5] and "复位" in checks[0]["text"]
    assert all(set(c["ids"]) <= {2, 3, 4, 5} for c in checks)
    data["verified"] = True
    assert not focus_checks(data, executor)


def test_unknown_errors_and_unrecognized_requirements():
    assert "internal" not in plan_issue("internal traceback")
    data = {
        "verified": False,
        "candidate": "candidate.v",
        "unconfirmed_ids": [1],
        "vectors": {},
        "attribution": {},
    }
    checks = focus_checks(data, example("Invert every input bit."))
    assert len(checks) == 1 and "Invert every input bit." in checks[0]["text"]
    assert not focus_checks(data, example("module invert(input a, output y);"))
    assert not focus_checks(data, None)
