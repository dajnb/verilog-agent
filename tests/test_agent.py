import json
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from verilog_agent.agent import EXAMPLES, Demo, run
from verilog_agent.cli import app
from verilog_agent.eda import ToolError, execute
from verilog_agent.models import Patch

TASK = (EXAMPLES / "spec.txt").read_text()
TESTS = [EXAMPLES / "smoke.v", EXAMPLES / "regression.v"]


def scenario(tmp_path, model=None, **kwargs):
    events = []
    result = run(model or Demo(), TASK, "extend8", TESTS, tmp_path, display=events.append, **kwargs)
    return result, events, Path(result["directory"])


def test_real_repair_and_replay(tmp_path):
    result, events, folder = scenario(tmp_path)
    assert result["status"] == "passed"
    assert result["repairs"] == 1
    retrievals = [e for e in events if e["event"] == "retrieve"]
    assert [e["ranked"][0]["name"] for e in retrievals] == ["widen", "sign"]
    assert all(e["query"].startswith(TASK) for e in retrievals)
    assert "sign_extension" in retrievals[1]["query"]
    assert (folder / "round-0/patch.diff").exists()
    assert "256 vectors passed" in (folder / "round-1/regression1.log").read_text()
    assert (folder / "verified.v").exists()
    replay = CliRunner().invoke(app, ["replay", str(tmp_path)])
    assert replay.exit_code == 0
    assert "expected=ffff actual=00ff" in replay.stdout
    assert "synthesis pass" in replay.stdout


def test_first_pass(tmp_path):
    correct = (EXAMPLES / "broken.v").read_text().replace("{8'b0, x}", "$signed(x)")
    result, events, _ = scenario(tmp_path, seed=correct)
    assert (result["status"], result["repairs"]) == ("passed", 0)
    assert not any(e["event"] == "patch" for e in events)


def test_regression_blocks_constant_solution(tmp_path):
    wrong = (EXAMPLES / "broken.v").read_text().replace("{8'b0, x}", "16'hffff")
    result, events, folder = scenario(tmp_path, seed=wrong, max_repairs=0)
    assert result["reason"] == "repair_limit"
    assert any(e.get("stage") == "regression1" and e.get("status") == "fail" for e in events)
    assert not (folder / "verified.v").exists()


@pytest.mark.parametrize("old,reason", [("absent", "invalid_patch"), ("x}", "repeated_candidate")])
def test_bad_patch(tmp_path, old, reason):
    class BadModel(Demo):
        def repair(self, *args):
            return Patch(old=old, new=old)

    result, _, folder = scenario(tmp_path, BadModel())
    assert result["reason"] == reason
    assert not (folder / "verified.v").exists()


def test_timeout(tmp_path):
    with pytest.raises(ToolError, match="timeout"):
        execute([sys.executable, "-c", "import time; time.sleep(5)"], tmp_path, "test", 0.05, print)


def test_missing_tool(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    result, events, _ = scenario(tmp_path)
    assert result["status"] == "tool_error"
    assert not any(e["event"] == "patch" for e in events)


def test_diagnostic_only(tmp_path):
    result, events, folder = scenario(tmp_path, dynamic=False)
    assert result["status"] == "passed"
    assert sum(e["event"] == "retrieve" for e in events) == 1
    assert json.loads((folder / "report.json").read_text()) == result
