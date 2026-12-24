import re
from typing import Literal

from .review import HEADER
from .schema import Fact, Record, SemanticIR


class Issue(Record):
    rule: str
    path: str
    message: str
    severity: Literal["error", "warning", "clarify"] = "error"


def facts(node, path=""):
    if isinstance(node, Fact):
        yield path, node
        return
    children = enumerate(node) if isinstance(node, tuple) else node
    for key, child in children:
        yield from facts(child, f"{path}/{key}")


def validate(ir: SemanticIR, task: str) -> list[Issue]:
    issues = []

    def flag(rule, path, message, severity="error"):
        issues.append(Issue(rule=rule, path=path, message=message, severity=severity))

    for path, fact in facts(ir):
        if fact.evidence and fact.evidence not in task:
            flag("EVIDENCE", path, "Quote an exact substring of the task")
        elif fact.status == "ambiguous":
            flag("AMBIGUOUS", path, "Resolve conflicting or ambiguous requirement", "clarify")

    if ir.function.status == "unknown" and ir.behavior.status == "unknown":
        flag("FUNCTION", "/function", "Specify intended behavior", "clarify")
    if not ir.ports or not any(p.direction.value in ("output", "inout") for p in ir.ports):
        flag("INTERFACE", "/ports", "Specify the output interface", "clarify")
    ports = {}
    timing = ir.timing
    # An English phrase like "output data" can precede a wider ANSI declaration.
    # Keep the original task intact for evidence checks and non-ANSI specifications.
    declarations = task
    for header in HEADER.findall(re.sub(r"//[^\n]*|/\*.*?\*/", " ", task, flags=re.DOTALL)):
        if ir.module.value and not re.match(rf"\s*module\s+{re.escape(ir.module.value)}\b", header):
            continue
        if re.search(r"\b(?:input|output|inout)\b", header):
            declarations = header
            break
    for i, port in enumerate(ir.ports):
        base = f"/ports/{i}"
        name = port.name.value
        width = port.width.value
        if not name or not port.direction.value:
            flag("PORT", base, "Specify port name and direction", "clarify")
        if name:
            if name not in task:
                flag("PORT_NAME", base + "/name", "Use a name from the task")
            if name in ports:
                flag("PORT_DUPLICATE", base + "/name", "Duplicate port name")
            ports[name] = port
            declaration = re.search(
                r"\b(input|output|inout)\s+(?:(?:reg|wire|logic)\s+)?(?:(signed|unsigned)\s+)?"
                r"(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*)?" + re.escape(name) + r"\b",
                declarations,
            )
            if declaration:
                direction, sign, msb, lsb = declaration.groups()
                expected = abs(int(msb) - int(lsb)) + 1 if msb else 1
                if width != expected:
                    flag("DECL_WIDTH", base + "/width", f"Declaration implies {expected} bits")
                if (
                    not sign
                    and port.signedness.value
                    and not re.search(
                        r"\b(?:un)?signed\b|[有无]符号", port.signedness.evidence, re.IGNORECASE
                    )
                ):
                    flag(
                        "DECL_SIGN",
                        base + "/signedness",
                        "No signedness keyword. Return unknown with null value and evidence.",
                    )
                if sign and sign != port.signedness.value:
                    flag("DECL_SIGN", base + "/signedness", f"Declaration specifies {sign}")
                if direction != port.direction.value:
                    flag("DECL_DIR", base + "/direction", f"Declaration specifies {direction}")
        if width is not None and width <= 0:
            flag("WIDTH", base + "/width", "Width must be positive")
        if width is None and not (name and name in (timing.clock.value, timing.reset.value)):
            flag("WIDTH_MISSING", base + "/width", "Specify port width", "clarify")

    for role in ("clock", "reset"):
        name = getattr(timing, role).value
        if name and (
            name not in ports
            or ports[name].direction.value != "input"
            or ports[name].width.value not in (None, 1)
        ):
            flag("REFERENCE", "/timing/" + role, "Reference a scalar input")
    if timing.kind.value == "combinational":
        for field in ("clock", "edge", "reset", "reset_type", "active_level", "reset_value"):
            if getattr(timing, field).value is not None:
                flag("COMB", "/timing/" + field, "Conflicting sequential constraint")
    if timing.kind.value == "sequential":
        for field in ("clock", "edge"):
            if getattr(timing, field).status == "unknown":
                flag("CLOCK", "/timing/" + field, "Specify clock and edge", "clarify")
    if timing.clock.value and timing.clock.value == timing.reset.value:
        flag("CLOCK_RESET", "/timing/reset", "Clock and reset must be distinct")
    latency = timing.latency_cycles.value
    if latency is not None and (latency < 0 or (timing.kind.value == "combinational" and latency)):
        flag("LATENCY", "/timing/latency_cycles", "Nonnegative cycles, zero for combinational")
    if timing.reset.value or timing.reset_type.value:
        for field in ("reset", "reset_type", "active_level"):
            if getattr(timing, field).status == "unknown":
                flag("RESET", "/timing/" + field, "Specify reset attributes", "clarify")
    outputs = [p for p in ir.ports if p.direction.value == "output"]
    value = timing.reset_value.value
    if len(outputs) == 1 and value is not None and outputs[0].width.value:
        out = outputs[0]
        sign = out.signedness.value
        bits = (~value if value < 0 else value).bit_length() + int(sign == "signed" or value < 0)
        if bits > out.width.value or (value < 0 and sign == "unsigned"):
            flag("RESET_RANGE", "/timing/reset_value", "Reset value exceeds output range")
    return issues
