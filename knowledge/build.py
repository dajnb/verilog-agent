"""Rebuild the offline library from independent, hand-authored clocked patterns."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT.parent / "src/verilog_agent/knowledge/rtl.jsonl"


def declarations(direction, ports):
    lines = []
    for port in ports.split():
        name, _, bits = port.partition(":")
        width = f" [{int(bits) - 1}:0]" if bits else ""
        lines.append(f"{direction}{width} {name};")
    return "\n".join(lines)


def expand(
    topic,
    pattern,
    tags,
    description,
    inputs,
    outputs,
    update,
    extra="",
    init=None,
    wires="",
):
    initial = init or " ".join(f"{p.split(':')[0]} <= 0;" for p in outputs.split())
    for kind, mode, level, active in (
        ("sl", "synchronous", "low", "!rst_n"),
        ("sh", "synchronous", "high", "rst"),
        ("al", "asynchronous", "low", "!rst_n"),
        ("ah", "asynchronous", "high", "rst"),
    ):
        sensitivity = "posedge clk"
        if mode == "asynchronous":
            sensitivity += " or " + (
                "negedge rst_n" if level == "low" else "posedge rst"
            )
        ports = f"clk {active.lstrip('!')} {inputs} {outputs} {wires}"
        header = ", ".join(p.split(":")[0] for p in ports.split())
        code = [
            f"module example({header});",
            declarations("input wire", f"clk {active.lstrip('!')} {inputs}"),
            declarations("output reg", outputs),
            declarations("output wire", wires),
            extra,
            f"always @({sensitivity}) begin",
            f"  if ({active}) begin {initial} end",
            "  else begin",
            *("    " + line for line in update.splitlines()),
            "  end",
            "end",
            "endmodule",
        ]
        yield {
            "id": f"{topic}.{pattern}.{kind}",
            "topic": topic,
            "pattern": pattern,
            "tags": tags.split(),
            "description": description,
            "edge": "posedge",
            "reset_type": mode,
            "active_level": level,
            "source": "original-v1",
            "rtl": "\n".join(line for line in code if line),
        }


def build():
    import patterns

    with (ROOT / "topic_map.csv").open() as f:
        mapping = list(csv.DictReader(f))
    rows = [row for args in patterns.BLOCKS for row in expand(*args)]
    assert len({m["task_id"] for m in mapping}) == len(mapping) == 152
    assert {m["topic"] for m in mapping} == {r["topic"] for r in rows}
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({"".join(r["rtl"].split()) for r in rows}) == len(rows)
    DEST.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(patterns.BLOCKS)} patterns, {len(rows)} entries, {DEST}")


if __name__ == "__main__":
    build()
