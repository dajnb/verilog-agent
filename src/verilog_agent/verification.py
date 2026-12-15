"""Plan black-box checks from the spec, then render a fixed, self-checking bench."""

import re
from collections import Counter

from pydantic import Field

from .semantic_ir.schema import Record


class Scenario(Record):
    goal: str = Field(min_length=1)
    ids: tuple[int, ...] = Field(min_length=1)


class VerificationPlan(Record):
    cases: tuple[Scenario, ...] = Field(min_length=1, max_length=32)
    review_only: tuple[int, ...]


class Vector(Record):
    case: int
    inputs: tuple[int, ...]
    expected: tuple[int, ...]


class Vectors(Record):
    rows: tuple[Vector, ...] = Field(min_length=2, max_length=128)


class Binding(Record):
    id: int
    lines: tuple[int, ...]


class Trace(Record):
    bindings: tuple[Binding, ...]


def interface(spec, top):
    ir = spec.ir
    clocks = (spec.requirements or {}).get("clock_domains", {}).get("clock_count", {}).get("value")
    if str(clocks).isdigit() and int(clocks) > 1:
        raise ValueError("Multiple clocks require a custom --tb")
    if not ir or ir.timing.kind.value is None:
        raise ValueError("Automatic tests need a known combinational or sequential interface")
    inputs, outputs = {}, {}
    clock = None
    if ir.timing.kind.value == "sequential":
        clock = ir.timing.clock.value
        if not clock or not ir.timing.edge.value:
            raise ValueError("Automatic tests require one clock and its active edge")
    for p in ir.ports:
        name, width = p.name.value, p.width.value
        if (
            not name
            or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", name)
            or name in inputs
            or name in outputs
            or not width
            or not 1 <= width <= 256
            or p.direction.value not in ("input", "output")
        ):
            raise ValueError("Automatic tests require unique named inputs/outputs of width 1..256")
        (inputs if p.direction.value == "input" else outputs)[name] = width
    if clock and inputs.pop(clock, None) != 1:
        raise ValueError("Expected a scalar clock input")
    if not outputs or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", top) or top == "tb":
        raise ValueError("Invalid DUT name or missing outputs")
    return inputs, outputs, clock


def check_plan(plan, ids):
    tested = {i for case in plan.cases for i in case.ids}
    review = set(plan.review_only)
    if (tested | review) != ids:
        raise ValueError(
            f"Partition all IDs: missing={sorted(ids - tested - review)}, "
            f"unknown={sorted((tested | review) - ids)}"
        )

    # Models may also cite structural IDs in a case. Never count these as simulated.
    cases = []
    for case in plan.cases:
        observable = tuple(i for i in case.ids if i not in review)
        if observable:
            cases.append(Scenario(goal=case.goal, ids=observable))
    if not cases:
        raise ValueError("Plan needs observable output checks")
    return VerificationPlan(cases=tuple(cases), review_only=tuple(sorted(review)))


def literal(width, value):
    if not 0 <= value < 1 << width:
        raise ValueError(f"{value} does not fit unsigned {width}-bit pattern")
    return f"{width}'h{value:x}"


def render(top, spec, plan, vectors):
    inputs, outputs, clock = interface(spec, top)
    timing = spec.ir.timing
    ports = {**inputs, **outputs}
    if clock:
        ports[clock] = 1
    names = {name: f"s{i}" for i, name in enumerate(ports)}
    lines = ["module tb;"]
    for name, width in ports.items():
        kind = "wire" if name in outputs else "reg"
        lines.append(f"  {kind} [{width - 1}:0] {names[name]};")
    connections = ", ".join(f".{p}({s})" for p, s in names.items())
    lines.extend([f"  {top} dut({connections});", "  initial begin"])
    if clock:
        active = int(timing.edge.value == "posedge")
        lines.append(f"    {names[clock]} = {1 - active};")
    cases = {row.case for row in vectors.rows}
    required = set(range(1, len(plan.cases) + 1))
    if cases != required:
        raise ValueError(
            f"Use every case number {sorted(required)}. "
            f"Missing {sorted(required - cases)}, unexpected {sorted(cases - required)}"
        )
    if inputs and len({row.inputs for row in vectors.rows}) < 2:
        raise ValueError("Use distinct input stimuli")
    reset = timing.reset.value
    if clock and reset in inputs and timing.active_level.value:
        reset_index = list(inputs).index(reset)
        if not any(
            len(row.inputs) > reset_index
            and row.inputs[reset_index] == int(timing.active_level.value == "low")
            for row in vectors.rows
        ):
            raise ValueError("Release reset after initialization")
    known = {}
    for i, row in enumerate(vectors.rows, 1):
        if len(row.inputs) != len(inputs) or len(row.expected) != len(outputs):
            raise ValueError("Wrong number of input or expected values")
        if not clock and known.setdefault(row.inputs, row.expected) != row.expected:
            raise ValueError("Inconsistent combinational truth table")
        values = dict(zip(inputs, row.inputs))
        for name, value in values.items():
            lines.append(f"    {names[name]} = {literal(inputs[name], value)};")
        lines.append("    #1;")

        checks = []
        for name, value in zip(outputs, row.expected):
            expected = literal(outputs[name], value)
            stimulus = literal(next(iter(inputs.values())), row.inputs[0]) if inputs else "0"
            checks.append(
                f"    if ({names[name]} !== {expected}) "
                f'$fatal(1, "MISMATCH signal={name} cycle={i} input=%h expected=%h actual=%h case={row.case}", '
                f"{stimulus}, {expected}, {names[name]});"
            )

        if clock:
            if reset in values and timing.active_level.value:
                asserted = values[reset] == int(timing.active_level.value == "high")
                if i == 1 and not asserted:
                    raise ValueError("Assert reset on the first vector")
                if asserted and timing.reset_type.value == "asynchronous":
                    lines.extend(checks)
            lines.append(f"    {names[clock]} = {active}; #1;")
        lines.extend(checks)
        lines.append(f'    $display("VECTOR_PASS {i} {row.case}");')
        if clock:
            lines.append(f"    {names[clock]} = {1 - active}; #1;")
    lines.extend(['    $display("TEST_PASS");', "    $finish;", "  end", "endmodule"])
    return "\n".join(lines) + "\n"


def extension_reference(task, spec, vectors, inputs, outputs, emit):
    """Calculate pure widening with integer arithmetic before freezing the oracle."""
    if spec.timing != "combinational" or len(inputs) != 1 or len(outputs) != 1:
        return vectors
    if re.search(
        r"禁止|不得|不要|取反|移位|再将|异或|加法|减法|\b(no sign|without|not |invert|shift|xor|add|subtract|then)\b",
        task,
        re.IGNORECASE,
    ):
        return vectors
    src, dst = next(iter(inputs.values())), next(iter(outputs.values()))
    signed = re.search(
        r"(?<![a-z])sign(?:ed)?[ -]exten|preserve the signed two.s complement|(?<!无)符号扩展",
        task,
        re.IGNORECASE,
    )
    zero = re.search(r"zero[ -]exten|零扩展|无符号扩展", task, re.IGNORECASE)
    if src >= dst or bool(signed) == bool(zero):
        return vectors
    rows = []
    for row in vectors.rows:
        if len(row.inputs) != 1 or len(row.expected) != 1:
            raise ValueError("Widening requires one input and one output")
        value = row.inputs[0]
        if signed and value & (1 << (src - 1)):
            value -= 1 << src
        rows.append(row.model_copy(update={"expected": (value % (1 << dst),)}))
    emit(
        "reference",
        kind="sign_extension" if signed else "zero_extension",
        corrected=sum(a != b for a, b in zip(rows, vectors.rows)),
    )
    return Vectors(rows=tuple(rows))


def prepare(model, task, spec, top, emit):
    inputs, outputs, clock = interface(spec, top)
    doc = spec.requirements or {}
    requirements = [(item["id"], item["summary"]) for item in doc.get("requirements", [])]
    if not requirements:
        raise ValueError("Automatic tests require atomic requirement IDs")
    context = {
        "task": task,
        "requirements": requirements,
        "decisions": doc.get("decisions", {}),
        "inputs": list(inputs.items()),
        "outputs": list(outputs.items()),
        "clock": clock,
        "timing": spec.ir.timing.model_dump(),
    }
    feedback = ""
    for attempt in range(2):
        plan = model.ask(
            VerificationPlan,
            "Plan a compact black-box test suite independent of the RTL. Group related "
            "observable behaviors into cases with atomic IDs. Include reset, hold, normal "
            "and boundary cases when applicable. Assign testbench/verification goals to cases. "
            "Put structural constraints such as port declarations, module name and no clock/reset in "
            "review_only. Cover every supplied ID. Case numbers start at 1.",
            **context,
            feedback=feedback,
        )
        try:
            plan = check_plan(plan, {i for i, _ in requirements})
            break
        except ValueError as exc:
            if attempt:
                raise
            feedback = str(exc)
            emit("retry_plan", reason=feedback)
    emit("verification_plan", cases=len(plan.cases), review_only=plan.review_only)
    feedback = ""
    for attempt in range(2):
        vectors = model.ask(
            Vectors,
            "Derive self-checking vectors from the original specification. One continuous "
            "sequence, 2-128 rows. case is the 1-based index of a planned case. Exercise all cases. "
            "Each row has all inputs (excluding clock) and all expected outputs in listed order. "
            "Use unsigned decimal integers for bit patterns, including two's complement. "
            "Use distinct stimuli. For sequential logic assert reset first, then release it. "
            "One active edge per row, check outputs AFTER that edge. Never reset implicitly.",
            **context,
            cases=[{"case": i, **c.model_dump()} for i, c in enumerate(plan.cases, 1)],
            feedback=feedback,
        )
        try:
            vectors = extension_reference(task, spec, vectors, inputs, outputs, emit)
            bench = render(top, spec, plan, vectors)
            return plan, vectors, bench
        except ValueError as exc:
            if attempt:
                raise
            feedback = str(exc)
            emit("retry_vectors", reason=feedback)


def simulation_coverage(plan, vectors, log):
    passed = Counter(re.findall(r"^VECTOR_PASS (\d+) (\d+)$", log, re.MULTILINE))
    expected = Counter((str(i), str(row.case)) for i, row in enumerate(vectors.rows, 1))
    if passed != expected:
        raise ValueError("Missing or unexpected automatic vector results")
    return {
        i: [n for n, case in enumerate(plan.cases, 1) if i in case.ids]
        for i in set(plan.review_only).union(*(case.ids for case in plan.cases))
    }


def absence_check(item, spec, netlist, top):
    # Negative requirements have no implementing line. Check elaborated hardware instead.
    if spec.timing != "combinational":
        return None
    for path, pattern in (
        ("/clock_domains/has_clock", r"clk|clock"),
        ("/parameters/has_reset", r"rst|reset"),
    ):
        _, group, name = path.split("/")
        if (
            item.get("paths") != [path]
            or spec.requirements.get(group, {}).get(name, {}).get("value") is not False
        ):
            continue
        modules = netlist["modules"]
        ports = modules[top]["ports"]
        exact_ports = set(ports) == {p.name.value for p in spec.ir.ports}
        no_named_port = not any(re.search(pattern, p, re.IGNORECASE) for p in ports)
        storage = any(
            re.search(r"^\$.*(?:ff|latch|mem|sr)", cell["type"], re.IGNORECASE)
            for module in modules.values()
            for cell in module["cells"].values()
        )
        return exact_ports and no_named_port and not storage
    return None


def port_check(item, spec, netlist, top):
    paths = item.get("paths", [])
    if len(paths) != 1:
        return None
    match = re.fullmatch(r"/ports/(port_(.+)_(name|direction|width))", paths[0])
    if not match:
        return None
    key, name, attribute = match.groups()
    expected = spec.requirements.get("ports", {}).get(key, {}).get("value")
    port = netlist["modules"][top]["ports"].get(name)
    if not port:
        return False
    actual = {"name": name, "direction": port["direction"], "width": len(port["bits"])}
    return actual[attribute] == expected


def coverage(model, task, spec, source, cases, netlist, top):
    lines = source.splitlines()
    requirements = spec.requirements["requirements"]
    trace = model.ask(
        Trace,
        "Independently inspect numbered RTL against the requirements. For each ID cite exact "
        "1-based implementing line numbers. For omissions or contradictions return empty lines. "
        "Do not claim evidence from comments. Verification-only requirements need no RTL lines.",
        task=task,
        requirements=[(r["id"], r["summary"]) for r in requirements],
        rtl=list(enumerate(lines, 1)),
    )
    bindings = {}
    for binding in trace.bindings:
        if binding.id in bindings or binding.id not in cases:
            raise ValueError("Invalid RTL trace IDs")
        if any(
            not 1 <= n <= len(lines)
            or not lines[n - 1].strip()
            or lines[n - 1].lstrip().startswith("//")
            for n in binding.lines
        ):
            raise ValueError("Invalid RTL trace line")
        bindings[binding.id] = binding.lines
    rows = []
    for item in requirements:
        key = item["id"]
        verification = bool(item.get("paths")) and all(
            p.startswith("/verification/") for p in item["paths"]
        )
        # Every emitted vector checks every output. Successful log matching is
        # direct evidence for a self-checking bench, even without a dedicated case.
        if item.get("paths") == ["/verification/testbench_type"] and re.search(
            r"自检|self[- ]checking", item.get("evidence", ""), re.IGNORECASE
        ):
            cases[key] = sorted(set().union(*cases.values()))
        evidence = bindings.get(key, ())
        absence = absence_check(item, spec, netlist, top)
        covered = bool(cases[key]) if verification else bool(evidence)
        if absence is not None:
            covered = absence
        port = port_check(item, spec, netlist, top)
        if port is not None:
            covered = port
        rows.append(
            {
                "id": key,
                "summary": item["summary"],
                "rtl_lines": evidence,
                "passed_cases": cases[key],
                "verification_only": verification,
                "absence_check": absence,
                "port_check": port,
                "covered": covered,
            }
        )
    return {
        "total": len(rows),
        "simulated_ids": [r["id"] for r in rows if r["passed_cases"]],
        "review_only": [r["id"] for r in rows if not r["passed_cases"]],
        "missing": [r["id"] for r in rows if not r["covered"]],
        "requirements": rows,
    }
