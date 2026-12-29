import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from verilog_agent import batch, cli

TASKS = Path(__file__).resolve().parents[1] / "benchmarks/scalebench15/tasks.jsonl"


def test_batch_offline(monkeypatch):
    monkeypatch.setattr(cli, "LanguageModel", lambda: pytest.fail("unexpected LLM"))
    tasks = batch.load_tasks(TASKS)
    assert [t.index for t in tasks] == [
        1,
        6,
        15,
        16,
        171,
        17,
        20,
        48,
        80,
        88,
        62,
        76,
        87,
        117,
        136,
    ]
    assert all(t.top in t.spec for t in tasks)
    result = CliRunner().invoke(cli.app, ["batch", str(TASKS), "--dry-run"])
    assert result.exit_code == 0 and "15 tasks ready" in result.stdout


@pytest.mark.parametrize(
    "line", ["broken", '{"index":2,"top":"test","spec":" "}', None]
)
def test_validate_full_batch_before_running(tmp_path, monkeypatch, line):
    monkeypatch.setattr(cli, "LanguageModel", lambda: pytest.fail("unexpected LLM"))
    path = tmp_path / "tasks.jsonl"
    first = TASKS.read_text().splitlines()[0]
    path.write_text(first + "\n" + (line or first))
    result = CliRunner().invoke(cli.app, ["batch", str(path), "--limit", "1"])
    assert result.exit_code == 2


def test_batch_continues_and_summarizes(tmp_path, monkeypatch):
    def offline_model(*, timing_defaults):
        assert timing_defaults
        return object()

    monkeypatch.setattr(cli, "LanguageModel", offline_model)
    calls = []

    def fake_run(model, spec, top, tests, root, **options):
        calls.append((spec, top, tests, options["auto_tb"]))
        if len(calls) == 1:
            raise KeyError("bad response")
        return {"status": "failed" if len(calls) == 2 else "passed"}

    monkeypatch.setattr(batch, "run", fake_run)
    args = ["batch", str(TASKS), "--limit", "3", "--out", str(tmp_path)]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 1
    assert calls == [(t.spec, t.top, [], True) for t in batch.load_tasks(TASKS)[:3]]
    summary = json.loads(next(tmp_path.glob("batch-*/summary.json")).read_text())
    first = summary["results"][0]
    assert first["grade"] == "C" and first["candidate"] is None
    assert (Path(first["directory"]) / first["delivery_report"]).is_file()
    assert summary["counts"] == {"error": 1, "failed": 1, "passed": 1}
    assert [r["index"] for r in summary["results"]] == [1, 6, 15]
