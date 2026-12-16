import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from verilog_agent.agent import Demo
from verilog_agent.cli import app
from verilog_agent.generation import CodeReview, Generated, with_references, workflow
from verilog_agent.routing import RouteReview
from verilog_agent.rtl_rag import ALIASES, LIBRARY, index, search


def test_catalog():
    mapping = Path(__file__).parents[1] / "knowledge/topic_map.csv"
    with mapping.open() as f:
        tasks = list(csv.DictReader(f))
    assert len({t["task_id"] for t in tasks}) == len(tasks) == 152
    rows = [json.loads(s) for s in LIBRARY.read_text().splitlines()]
    assert len({r["id"] for r in rows}) == len(rows) == 500
    assert len({"".join(r["rtl"].split()) for r in rows}) == 500
    assert set(ALIASES) == {t["topic"] for t in tasks} == {r["topic"] for r in rows}
    groups = index()[0]
    assert len(groups) == 125
    for group in groups:
        assert {r["id"].split(".")[-1] for r in group} == {"sl", "sh", "al", "ah"}
        for r in group:
            rtl = r["rtl"]
            assert rtl.startswith("module example(") and rtl.endswith("endmodule")
            assert (" or " in rtl) == (r["reset_type"] == "asynchronous")
            assert ("if (!rst_n)" in rtl) == (r["active_level"] == "low")


@pytest.mark.parametrize(
    "query, expected",
    [
        ("异步低有效复位的可装载递增计数器", "counter.load_up.al"),
        ("带使能的有符号乘法器", "arithmetic.signed_mul.sl"),
        (
            "unsigned multiplier with asynchronous active-high reset",
            "arithmetic.unsigned_mul.ah",
        ),
        ("同步高有效复位 FIFO 满空判断", "fifo.flags.sh"),
        ("右移并串移位寄存器", "shift.piso_right.sl"),
        ("无符号饱和累加器", "arithmetic.sat_acc.sl"),
        ("two state Mealy FSM", "fsm.mealy.sl"),
        ("UART 波特率分频", "serial.baud.sl"),
    ],
)
def test_ranking(query, expected):
    hits = search(query)
    assert hits[0]["id"] == expected
    assert len(hits) <= 3
    assert len({h["id"].rsplit(".", 1)[0] for h in hits}) == len(hits)
    assert hits == search(query)


def test_no_incompatible_examples():
    for query in (
        "",
        "unknown xyz",
        "无复位计数器",
        "时钟下降沿寄存器",
        "纯组合乘法器",
    ):
        assert search(query) == []
    assert search("counter", Demo().parse("")) == []
    spec = (
        Demo()
        .parse("")
        .model_copy(update={"timing": "sequential", "signedness": "unsigned"})
    )
    assert "arithmetic.signed_mul.sl" not in {
        h["id"] for h in search("signed multiplier", spec)
    }
    timing = SimpleNamespace(
        **{
            k: SimpleNamespace(value=v)
            for k, v in {
                "edge": "posedge",
                "reset_type": "asynchronous",
                "active_level": "high",
            }.items()
        }
    )
    spec = spec.model_copy(update={"ir": SimpleNamespace(timing=timing)})
    assert search("同步低有效复位计数器", spec)[0]["id"].endswith(".ah")


def test_cli_diversity():
    result = CliRunner().invoke(app, ["rag", "8N1 UART 带 FIFO 波特率分频"])
    assert result.exit_code == 0
    assert {h["id"].split(".")[0] for h in json.loads(result.stdout)} == {
        "serial",
        "fifo",
    }


def test_generation_only_and_budget(monkeypatch):
    class Stub:
        def ask(self, schema, prompt, **kw):
            if schema is RouteReview:
                return RouteReview(judgments=())
            if schema is Generated:
                refs = kw["context"]["rtl_references"]
                assert refs[0]["id"] == "counter.load_up.al"
                assert "or negedge rst_n" in refs[0]["rtl"]
                return Generated(
                    rtl="module dut(); endmodule",
                    implemented_ids=(),
                    assumptions=(),
                    unresolved=(),
                )
            assert schema is CodeReview
            assert "rtl_references" not in kw["requirements"]
            return CodeReview(errors=(), warnings=())

    monkeypatch.delenv("VERILOG_AGENT_RAG", raising=False)
    events = []
    task = "异步低有效复位的可装载递增计数器"
    spec = (
        Demo()
        .parse("")
        .model_copy(update={"timing": "sequential", "function": "counter"})
    )
    result = workflow(Stub(), lambda name, **kw: events.append((name, kw))).invoke(
        {"spec": spec, "task": task, "top": "dut", "hints": []}
    )
    assert dict(events)["rtl_rag"]["selected"][0][0] == "counter.load_up.al"
    block = result["plan"].blocks[0]
    size = len(json.dumps(result["context"], ensure_ascii=False).encode())
    assert with_references(result, block, budget=size) == result["context"]
    monkeypatch.setenv("VERILOG_AGENT_RAG", "0")
    assert with_references(result, block) == result["context"]


@pytest.mark.parametrize("mode", ["synchronous", "asynchronous"])
@pytest.mark.parametrize("level", ["low", "high"])
def test_counter_behavior(tmp_path, mode, level):
    import subprocess

    result = search(f"loadable up counter with {mode} active-{level} reset", limit=1)
    active = int(level == "high")
    before_edge = 0 if mode == "asynchronous" else 1
    bench = f"""
module tb;
  reg clk=0, reset={active}, load=0, en=0;
  reg [7:0] d=255;
  wire [7:0] q;
  example dut(clk, reset, load, en, d, q);
  task tick;
    begin #2 clk=1; #2 clk=0; end
  endtask
  initial begin
    tick; if (q !== 0) $fatal;
    reset={1 - active}; en=1; load=1; tick; if (q !== 255) $fatal;
    load=0; tick; if (q !== 0) $fatal;
    tick; if (q !== 1) $fatal;
    en=0; tick; if (q !== 1) $fatal;
    reset={active}; #1; if (q !== {before_edge}) $fatal;
    tick; if (q !== 0) $fatal;
    $finish;
  end
endmodule
"""
    (tmp_path / "case.v").write_text(result[0]["rtl"] + "\n" + bench)
    subprocess.run(
        ["iverilog", "-g2012", "-o", "sim", "case.v"], cwd=tmp_path, check=True
    )
    subprocess.run(["vvp", "sim"], cwd=tmp_path, check=True, timeout=5)
