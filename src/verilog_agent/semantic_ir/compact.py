"""Lightweight Semantic IR. Only the adapter uses the historical per-fact layout."""

import re
from typing import Literal

from pydantic import Field

from ..prompts import render
from . import Clarification
from .schema import Record, SemanticIR, Sign, Timing


class Pin(Record):
    name: str = Field(pattern=r"^[A-Za-z_]\w*$")
    direction: Literal["input", "output", "inout"]
    width: int | None = Field(gt=0)
    signedness: Sign | None


class TaskSpec(Record):
    module: str | None
    ports: tuple[Pin, ...]
    arithmetic: Sign | None
    kind: Literal["sequential", "combinational"] | None
    clock: str | None
    reset: str | None
    edge: Literal["posedge", "negedge"] | None
    reset_type: Literal["synchronous", "asynchronous"] | None
    active_level: Literal["high", "low"] | None
    reset_value: int | None


_HEADER = re.compile(r"\bmodule\s+([a-zA-Z_]\w*)\s*\(([^()]*)\)\s*;", re.DOTALL)
_DECL = re.compile(
    r"(input|output|inout)\s+(?:(?:wire|reg|logic)\s+)?(?:(signed|unsigned)\s+)?"
    r"(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*)?([a-zA-Z_]\w*)"
)
_CLOCK = re.compile(r"(?:(?:wr|rd|r|w|i|sys)_?)?(?:clk|clock)(?:_?[ab0-9i]+)?$", re.IGNORECASE)
_RESET = re.compile(r"(?:i_?|a|n)?(?:rst|reset)(?:_?[nbi])?$", re.IGNORECASE)


def _choice(text, positive, negative, values):
    found = [v for v, rx in zip(values, (positive, negative)) if re.search(rx, text, re.IGNORECASE)]
    if len(found) > 1:
        raise Clarification(f"conflicting constraints: {values}")
    return next(iter(found), None)


def from_header(task):
    """Accept only complete, constant-range ANSI declarations. Never parse a partial list."""
    clean = re.sub(r"//[^\n]*|/\*.*?\*/", " ", task, flags=re.DOTALL)
    matches = list(_HEADER.finditer(clean))
    if len(matches) != 1 or len(re.findall(r"\bmodule\s+\w+\s*[#(]", clean)) != 1:
        return None
    header = matches[0]
    ports = []
    for part in header[2].split(","):
        part = part.strip()
        match = _DECL.fullmatch(part)
        if match:
            direction, sign, left, right, name = match.groups()
            width = abs(int(left) - int(right)) + 1 if left else 1
        elif ports and re.fullmatch(r"[a-zA-Z_]\w*", part):
            name = part
        else:
            return None
        ports.append(Pin(name=name, direction=direction, width=width, signedness=sign))
    if len({p.name for p in ports}) != len(ports):
        raise Clarification("duplicate port in module declaration")
    inputs = [p.name for p in ports if p.direction == "input" and p.width == 1]
    clocks = [n for n in inputs if _CLOCK.fullmatch(n)]
    resets = [n for n in inputs if _RESET.fullmatch(n)]
    if len(clocks) > 1 or len(resets) > 1:
        return None
    clock = next(iter(clocks), None)
    reset = next(iter(resets), None)
    # Preserve prose following a declaration too, including HDLBits-style // clauses.
    prose = _HEADER.sub(" ", task)
    if not clock and re.search(
        r"\b(clock|posedge|negedge|flip.flop|sequential|register|latch)\b|时钟|时序|锁存|寄存器",
        prose,
        re.IGNORECASE,
    ):
        return None
    edge = level = reset_type = None
    if clock:
        edge = _choice(
            prose,
            r"\bposedge\s+" + clock + r"\b|(?:positive|rising)[ -]edge|上升沿",
            r"\bnegedge\s+" + clock + r"\b|(?:negative|falling)[ -]edge|下降沿",
            ("posedge", "negedge"),
        )
    if reset and clock:
        # A different enable or data pin can have the opposite polarity.
        phrases = re.split(r"[.。;,，；\n]", prose)
        reset_text = " ".join(
            s
            for s in phrases
            if re.search(r"reset|rst|复位|" + re.escape(reset) + r"\b", s, re.IGNORECASE)
        )
        reset_type = _choice(
            reset_text,
            r"\bsync(?:hronous)?\b|同步",
            r"\basync(?:hronous)?\b|异步",
            ("synchronous", "asynchronous"),
        )
        level = _choice(
            reset_text,
            r"active[ -]?high|高(?:电平)?有效",
            r"active[ -]?low|低(?:电平)?有效",
            ("high", "low"),
        )
    signs = set(re.findall(r"\b(?:un)?signed\b", prose.lower()))
    return TaskSpec(
        module=header[1],
        ports=tuple(ports),
        arithmetic=next(iter(signs)) if len(signs) == 1 else None,
        kind="sequential" if clock else "combinational",
        clock=clock,
        reset=reset if clock else None,
        reset_type=reset_type,
        active_level=level,
        edge=edge,
        reset_value=0
        if reset
        and re.search(r"复位清零|复位时清零|reset(?:s)? to (?:0|zero)\b", prose, re.IGNORECASE)
        else None,
    )


def compact(task, ask, emit, single_clock=True):
    data = from_header(task)
    origin = "ansi"
    if data is None:
        origin = "model"
        data = ask(TaskSpec, render("TaskSpec"), task=task)
        if data.kind is None and data.clock:
            data = data.model_copy(update={"kind": "sequential"})
    inputs = {p.name for p in data.ports if p.direction == "input" and p.width == 1}
    if len({p.name for p in data.ports}) != len(data.ports):
        raise Clarification("duplicate port")
    if data.reset and data.reset not in inputs:
        raise Clarification("invalid reset input")
    if data.clock and (
        data.clock not in inputs or data.clock == data.reset or data.kind == "combinational"
    ):
        raise Clarification("inconsistent clock or reset")
    defaults = {}
    if single_clock and data.clock:
        if not data.edge:
            defaults["edge"] = "posedge"
        if data.reset and not data.reset_type:
            defaults["reset_type"] = "synchronous"
        if data.reset and not data.active_level:
            low = re.search(r"(_n|_b|rstn|resetn|nreset|nrst)$", data.reset, re.IGNORECASE)
            defaults["active_level"] = "low" if low else "high"
    if defaults:
        emit("timing_defaults", source="default", values=defaults)
    emit("semantic_ir", extraction=origin, timing=data.kind, ports=len(data.ports))

    # Existing consumers use Fact.value. Keep that representation private.
    def fact(value):
        if value is None:
            return {"value": None, "status": "unknown", "evidence": None}
        return {"value": value, "status": "explicit", "evidence": task}

    payload = data.model_dump()
    ir = SemanticIR.model_validate(
        {
            "module": fact(data.module),
            "function": fact(task[:240]),
            "behavior": fact(None),
            "boundaries": fact(None),
            "arithmetic": fact(data.arithmetic),
            "ports": tuple({k: fact(v) for k, v in port.items()} for port in payload["ports"]),
            "timing": {k: fact(payload.get(k)) for k in Timing.model_fields},
        }
    )
    return ir, defaults
