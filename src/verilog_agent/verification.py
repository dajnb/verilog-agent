"""Plan black-box checks from the spec, then render a fixed, self-checking bench."""

import json
import re

from .cycle_model import Machine
from .eda import check_interface, simulate, verify
from .models import Diagnostic
from .prompts import render as prompt_for
from .reference_model import evaluate, observed, probes, select_reference
from .semantic_ir.schema import Record
from .verification_planner import (
    Scenario,
    Vector,
    Vectors,
    VerificationPlan,
    compact_plan,
    derive_vectors,
    plan_cycles,
    plan_tests,
    review_vectors,
)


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
        if not clock or not spec.timing_value("edge"):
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
        active = int(spec.timing_value("edge") == "posedge")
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
    if clock and reset in inputs and spec.timing_value("active_level"):
        reset_index = list(inputs).index(reset)
        if not any(
            len(row.inputs) > reset_index
            and row.inputs[reset_index] == int(spec.timing_value("active_level") == "low")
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
            if reset in values and spec.timing_value("active_level"):
                asserted = values[reset] == int(spec.timing_value("active_level") == "high")
                if i == 1 and not asserted:
                    raise ValueError("Assert reset on the first vector")
                if asserted and spec.timing_value("reset_type") == "asynchronous":
                    lines.extend(checks)
            lines.append(f"    {names[clock]} = {active}; #1;")
        lines.extend(checks)
        lines.append(f'    $display("VECTOR_PASS {i} {row.case}");')
        if clock:
            lines.append(f"    {names[clock]} = {1 - active}; #1;")
    lines.extend(['    $display("TEST_PASS");', "    $finish;", "  end", "endmodule"])
    return "\n".join(lines) + "\n"


def strengthen(kind, spec, inputs, outputs, plan, vectors, patterns):
    """Only append probes. Never change the state history of an existing vector."""
    if any(not 1 <= r.case <= len(plan.cases) for r in vectors.rows):
        raise ValueError("Unexpected case number in planned vectors")
    hits = observed(kind, spec, inputs, vectors)
    rows = list(vectors.rows)
    cases = list(plan.cases)
    added = []

    def append_probe(number, goal):
        if len(rows) + len(patterns[goal]) > 128 or len(cases) > 32:
            raise ValueError("Reserve space for missing boundary tests. Use a shorter plan")
        added.append({"case": number, "goal": goal, "first_step": len(rows) + 1})
        rows.extend(Vector(case=number, inputs=values, expected=()) for values in patterns[goal])

    def find(number, goal, sequence, tags):
        return next(
            (
                i
                for i, (r, events) in enumerate(zip(sequence, tags), 1)
                if r.case == number and goal in events
            ),
            None,
        )

    for number, case in enumerate(plan.cases, 1):
        if case.goal not in patterns:
            raise ValueError(f"Use exact goal names from {list(patterns)} instead of {case.goal}")
        if not find(number, case.goal, vectors.rows, hits):
            append_probe(number, case.goal)
    missing = patterns.keys() - set().union(*hits)
    planned = {case.goal for case in cases}
    for goal in sorted(missing - planned):
        # Boundary probes do not claim extra requirement IDs.
        cases.append(Scenario(goal=goal, ids=()))
        append_probe(len(cases), goal)
    plan = VerificationPlan(cases=tuple(cases), review_only=plan.review_only)
    vectors = evaluate(kind, spec, Vectors(rows=tuple(rows)), inputs, outputs)
    hits = observed(kind, spec, inputs, vectors)
    witnesses = {i: find(i, case.goal, vectors.rows, hits) for i, case in enumerate(cases, 1)}
    if not all(witnesses.values()) or patterns.keys() - set().union(*hits):
        raise ValueError("Incomplete functional coverage after adding probes")
    # A boundary verification requirement needs observed exact-limit AND crossing steps.
    # A planner may incorrectly mark it review-only or link it to a saturated hold.
    boundary_ids = {
        r["id"]
        for r in (spec.requirements or {}).get("requirements", [])
        if r.get("paths") == ["/verification/coverage_saturation_boundary"]
    }
    if kind == "saturating_accumulator" and boundary_ids and "exact_limit" in patterns:
        boundary_cases = {
            row.case
            for row, tags in zip(vectors.rows, hits)
            if tags.intersection({"exact_limit", "overflow"})
        }
        cases = [
            Scenario(
                goal=case.goal,
                ids=tuple(
                    sorted(
                        (set(case.ids) - boundary_ids)
                        | (boundary_ids if n in boundary_cases else set())
                    )
                ),
            )
            for n, case in enumerate(cases, 1)
        ]
        plan = VerificationPlan(
            cases=tuple(cases), review_only=tuple(sorted(set(plan.review_only) - boundary_ids))
        )
    return (
        plan,
        vectors,
        {
            "missing_before": sorted(missing),
            "added": added,
            "witnesses": witnesses,
            "conditions": {g: [i for i, t in enumerate(hits, 1) if g in t] for g in patterns},
        },
    )


def startup_checks(top, spec, inputs, outputs, machines):
    """Run each first edge in a fresh simulation, including the input polarities omitted by a plan."""
    timing = spec.ir.timing
    reset = timing.reset.value
    if reset is None:
        return []
    if reset not in inputs or inputs[reset] != 1 or not spec.timing_value("active_level"):
        raise ValueError("Reset needs a scalar port and known polarity")
    active = int(spec.timing_value("edge") == "posedge")
    asserted = int(spec.timing_value("active_level") == "high")
    probes = []
    for extreme in (0, 1):
        values = tuple(
            asserted if name == reset else extreme * ((1 << w) - 1) for name, w in inputs.items()
        )
        if probes and probes[0]["inputs"] == values:
            continue
        a, b = (next(machine.trace([values])) for machine in machines)
        if a != b:
            raise ValueError(f"Cycle models disagree at startup probe {extreme}")
        lines = ["module tb;", "  reg clk;"]
        ports = [f".{timing.clock.value}(clk)"]
        init = []
        for i, ((name, width), value) in enumerate(zip(inputs.items(), values)):
            lines.append(f"  reg [{width - 1}:0] i{i};")
            ports.append(f".{name}(i{i})")
            init.append(f"    i{i} = {literal(width, value)};")
        checks = []
        for i, ((name, width), value) in enumerate(zip(outputs.items(), a)):
            lines.append(f"  wire [{width - 1}:0] o{i};")
            ports.append(f".{name}(o{i})")
            checks.append(f"""    if (^o{i} === 1'bx) $fatal(1, "STARTUP_UNKNOWN {name}");""")
            if value is not None:
                checks.append(
                    f"""    if (o{i} !== {literal(width, value)}) $fatal(1, "STARTUP_MISMATCH {name} expected={value} actual=%h", o{i});"""
                )
        lines.extend(
            [
                f"  {top} dut({', '.join(ports)});",
                "  initial begin",
                f"    clk = {1 - active};",
                *init,
                f"    #1; clk = {active}; #1;",
                *checks,
                '    $display("TEST_PASS");',
                "    $finish;",
                "  end",
                "endmodule",
            ]
        )
        probes.append({"inputs": values, "expected": a, "bench": "\n".join(lines) + "\n"})
    return probes


class VerificationExecutor:
    """Keep the same benches and expectations across all repair rounds."""

    def __init__(self, directory, top, spec, tests, timeout, emit):
        self.top, self.spec = top, spec
        self.timeout, self.emit = timeout, emit
        self.benches = []
        self.startup = []
        self.model_based = False
        self.corroborated = False
        self.unavailable = None
        for index, test in enumerate(tests):
            filename = f"tb{index}.v"
            (directory / filename).write_bytes(test.read_bytes())
            self.benches.append(filename)
        self.directory = directory

    def _record_quality(self, quality):
        self.quality_file.write_text(json.dumps(quality, indent=2, ensure_ascii=False) + "\n")

    def prepare(self, model, task):
        if self.spec.lightweight and self.benches:
            # An explicit testbench is authoritative. Do not override it with a guess.
            self.emit("reference", kind="user_testbench")
            return
        inputs, outputs, clock = interface(self.spec, self.top)
        kind = select_reference(task, self.spec, inputs, outputs)
        self.model_based = kind == "model"
        patterns = probes(kind, self.spec, inputs)
        reference = kind
        if self.model_based:
            reference = (
                "single_rule"
                if self.spec.lightweight
                else ("cycle_models" if clock else "combinational_models")
            )
        feedback = ""
        quality = {
            "reference": reference,
            "on_mismatch": "stop_inconclusive" if self.model_based else "allow_rtl_repair",
            "rejections": [],
        }
        if reference == "single_rule" and hasattr(model, "review_rule"):
            quality["on_mismatch"] = "blind_review_once"
        self.quality_file = self.directory / "verification_quality.json"
        for attempt in range(2):
            try:
                if reference == "single_rule":
                    plan, vectors, rule = compact_plan(
                        model, task, self.spec, inputs, outputs, clock, feedback, quality
                    )
                    self.rule = rule
                    (self.directory / "reference_rule.json").write_text(
                        rule.model_dump_json(indent=2)
                    )
                    if "field_repair" in quality:
                        self.emit("field_repair", **quality["field_repair"])
                    if "initialization" in quality:
                        self.emit("initialization", **quality["initialization"])
                    deferred = []
                    checks = {"added": [], "witnesses": [], "confidence": "single_model_rule"}
                    bench = render(self.top, self.spec, plan, vectors)
                elif self.model_based and clock:
                    plan, vectors, deferred, checks, equations, machines = plan_cycles(
                        model, task, self.spec, inputs, outputs, feedback
                    )
                    startup = startup_checks(self.top, self.spec, inputs, outputs, machines)
                    bench = render(self.top, self.spec, plan, vectors)
                    (self.directory / "cycle_models.json").write_text(
                        json.dumps(equations, indent=2)
                    )
                    for n, probe in enumerate(startup):
                        filename = f"startup{n}.v"
                        (self.directory / filename).write_text(probe.pop("bench"))
                        self.startup.append(filename)
                    checks["startup"] = startup
                else:
                    plan, suite, deferred = plan_tests(
                        model,
                        task,
                        self.spec,
                        inputs,
                        outputs,
                        clock,
                        kind,
                        feedback,
                        list(patterns),
                    )
                    if self.model_based:
                        plan, vectors, checks, equations = review_vectors(
                            model, task, self.spec, plan, suite, inputs, outputs
                        )
                        (self.directory / "combinational_models.json").write_text(
                            json.dumps(equations, indent=2)
                        )
                    else:
                        vectors = evaluate(
                            kind, self.spec, Vectors(rows=suite.rows), inputs, outputs
                        )
                        plan, vectors, checks = strengthen(
                            kind, self.spec, inputs, outputs, plan, vectors, patterns
                        )
                    bench = render(self.top, self.spec, plan, vectors)
                if deferred:
                    quality["deferred_to_review"] = deferred
                    self.emit("structural_review", ids=deferred)
                quality.update(checks, status="ready", vectors=len(vectors.rows))
                self.quality = quality
                self._record_quality(quality)
                self.emit(
                    "verification_quality",
                    oracle=reference,
                    added=len(checks["added"]),
                    witnesses=len(checks["witnesses"]),
                )
                break
            except (ValueError, RuntimeError) as exc:
                if isinstance(exc, RuntimeError) and not (
                    reference == "single_rule"
                    and ("ValidationError" in str(exc) or "truncated" in str(exc))
                ):
                    raise
                quality["rejections"].append(str(exc))
                quality["status"] = "rejected"
                self._record_quality(quality)
                if attempt or "field_repair" in quality:
                    raise
                feedback = str(exc)
                self.emit("retry_plan", reason=feedback)
        self.plan, self.vectors = plan, vectors
        self.emit("verification_plan", cases=len(plan.cases), review_only=plan.review_only)
        self.emit("reference", kind=reference)
        self.stage = f"regression{len(self.benches)}" if self.benches else "smoke"
        self.benches.append("auto_tb.v")
        (self.directory / "auto_tb.v").write_text(bench)
        (self.directory / "verification_plan.json").write_text(plan.model_dump_json(indent=2))
        (self.directory / "vectors.json").write_text(vectors.model_dump_json(indent=2))
        self.emit("testbench", vectors=len(vectors.rows), file="auto_tb.v", stage=self.stage)

    def verify(self, folder):
        if self.spec.ir:
            error = check_interface(folder, self.top, self.spec.ir, self.timeout, self.emit)
            if error:
                return error
        for n, filename in enumerate(self.startup):
            issue = simulate(folder, filename, f"startup{n}", self.timeout, self.emit)
            if issue:
                if issue.stage.startswith("compile_"):
                    return issue
                if "STARTUP_UNKNOWN" in issue.message or "STARTUP_MISMATCH" in issue.message:
                    return self._conflict(folder, issue)
                return issue.model_copy(update={"stage": "testbench"})
        error = verify(folder, self.top, self.benches, self.timeout, self.emit)
        if error and error.stage == getattr(self, "stage", None):
            if error.expected is None:
                return error.model_copy(update={"stage": "testbench"})
            if self.model_based and not self.corroborated:
                return self._conflict(folder, error)
        return error

    def review_conflict(self, model, task, folder, error, supervised):
        """One blind re-derivation per task. No RTL, old equations, verdict or outputs cross over."""
        if (
            self.quality["reference"] != "single_rule"
            or "review" in self.quality
            or not hasattr(model, "review_rule")
        ):
            return error
        inputs, outputs, clock = interface(self.spec, self.top)
        rows = self.vectors.rows
        cycle = error.cycle
        if not cycle or not 1 <= cycle <= len(rows) or error.signal not in outputs:
            return error
        review = self.quality["review"] = {"cycle": cycle, "signal": error.signal}

        def record(outcome):
            review["outcome"] = outcome
            self._record_quality(self.quality)
            self.emit("conflict_review", **review)

        steps = [(r.case, r.inputs) for r in rows]
        try:
            rule = model.review_rule(
                clocked=bool(clock),
                task=task,
                decisions=self.spec.answers(),
                timing=self.spec.interface()["timing"],
                inputs=list(inputs.items()),
                outputs=list(outputs.items()),
                signal=error.signal,
                stimulus=[r.inputs for r in rows[:cycle]] if clock else [rows[cycle - 1].inputs],
            )
            alternate = derive_vectors(rule, inputs, outputs, steps, clock)
            bench = render(self.top, self.spec, self.plan, alternate)
        except (ValueError, RuntimeError) as exc:
            review["reason"] = str(exc)[:300]
            record("unavailable")
            return error

        (self.directory / "review_rule.json").write_text(rule.model_dump_json(indent=2))
        if alternate == self.vectors:
            first = Machine(self.rule, inputs, outputs).signature(error.signal)
            second = Machine(rule, inputs, outputs).signature(error.signal)
            if first == second:
                record("duplicate_rule")
                return error
            record("rules_agree")
            if supervised:
                self.corroborated = True
                return Diagnostic.model_validate(self.quality["conflict"])
            return error
        # A changed oracle cannot invalidate an already witnessed prefix.
        index = list(outputs).index(error.signal)
        expected = alternate.rows[cycle - 1].expected[index]
        if (
            alternate.rows[: cycle - 1] != rows[: cycle - 1]
            or not re.fullmatch("[0-9a-fA-F]+", error.actual or "")
            or int(error.actual, 16) != expected
        ):
            record("unresolved")
            return error

        # Replay every original input in order before promoting an alternative.
        (self.directory / "review_tb.v").write_text(bench)
        if simulate(folder, "review_tb.v", "review_sim", self.timeout, self.emit):
            record("regression_failed")
            return error
        simulation_coverage(self.plan, alternate, (folder / "review_sim.log").read_text())
        for name in ("reference_rule.json", "auto_tb.v", "vectors.json"):
            (self.directory / ("initial_" + name)).write_bytes((self.directory / name).read_bytes())
        (folder / "initial_smoke.log").write_bytes((folder / f"{self.stage}.log").read_bytes())
        self.vectors, self.rule = alternate, rule
        (self.directory / "reference_rule.json").write_text(rule.model_dump_json(indent=2))
        (self.directory / "vectors.json").write_text(alternate.model_dump_json(indent=2))
        (self.directory / "auto_tb.v").write_text(bench)
        self.quality.update(status="ready", confidence="reviewed_rule")
        record("alternate_replayed")
        self.emit("review_warning", reason="独立复核规则通过原始向量回归，仍需留意同源模型误判")
        return self.verify(folder)

    def review_failure(self, task, base):
        """Replay the fixed failing version in isolation. Never update the oracle."""
        folder = self.directory / f"review-{base.number}"
        folder.mkdir()
        (folder / "dut.v").write_text(base.source)
        replay = self.verify(folder)
        if replay != base.error:
            return "not_reproduced"
        if replay.stage == getattr(self, "stage", None):
            inputs, outputs, _ = interface(self.spec, self.top)
            kind = select_reference(task, self.spec, inputs, outputs)
            if kind == "model":
                return "reproduced" if self.corroborated else "untrusted_oracle"
            expected = evaluate(kind, self.spec, self.vectors, inputs, outputs)
            if expected != self.vectors:
                return "reference_conflict"
        return "reproduced"

    def _conflict(self, folder, error):
        # Agreement by models from the same provider cannot establish RTL fault.
        self.quality.update(status="inconclusive", round=folder.name, conflict=error.model_dump())
        self._record_quality(self.quality)
        return error.model_copy(
            update={
                "stage": "oracle",
                "kind": "conflict",
                "message": f"{error.stage}: {self.quality['reference']} vs RTL: {error.message}",
            }
        )

    def check_coverage(self, model, task, source, folder, alignment=None):
        cases = simulation_coverage(
            self.plan, self.vectors, (folder / f"{self.stage}.log").read_text()
        )
        self.quality.update(status="simulated", round=folder.name)
        self._record_quality(self.quality)
        netlist = json.loads((folder / "netlist.json").read_text())
        evidence = coverage(model, task, self.spec, source, cases, netlist, self.top, alignment)
        evidence["witness_steps"] = self.quality["witnesses"]
        for path in (folder, self.directory):
            (path / "coverage.json").write_text(
                json.dumps(evidence, indent=2, ensure_ascii=False) + "\n"
            )
        self.emit("coverage", total=evidence["total"], missing=evidence["missing"])
        if self.spec.lightweight:
            # Log unproved items without treating silence as a functional counterexample.
            if evidence["missing"]:
                self.emit("coverage_warning", ids=evidence["missing"])
            return not any(
                row["absence_check"] is False or row["port_check"] is False
                for row in evidence["requirements"]
            )
        return not evidence["missing"]


def simulation_coverage(plan, vectors, log):
    passed = re.findall(r"^VECTOR_PASS (\d+) (\d+)$", log, re.MULTILINE)
    expected = [(str(i), str(row.case)) for i, row in enumerate(vectors.rows, 1)]
    if passed != expected:
        raise ValueError("Missing or unexpected automatic vector results")
    return {
        i: [n for n, case in enumerate(plan.cases, 1) if i in case.ids]
        for i in set(plan.review_only).union(*(case.ids for case in plan.cases))
    }


def input_usage_check(item, spec, module):
    """Check explicit negative input constraints against elaborated bit IDs."""
    quote = item.get("evidence", "")
    ports = module.get("ports", {})
    # Only apply deterministic evidence when the clause identifies one input unambiguously.
    clauses = re.split(r"[;；。]", quote.strip().rstrip("。;；"))
    exclusive = None
    if len(clauses) == 2:
        exclusive = re.fullmatch(
            r"\s*only `?(\w+)`? (?:drives|controls) (?:the )?reset(?: behavior)?\.?\s*",
            clauses[1],
            re.IGNORECASE,
        )
    if len(clauses) > 1 and not exclusive:
        return None
    clause = clauses[0]
    names = [
        name
        for name, port in ports.items()
        if port["direction"] == "input"
        and re.search(rf"(?<![\w$]){re.escape(name)}(?![\w$])", clause)
    ]
    if len(names) != 1 or re.search(
        r"\b(?:if|when|unless|and|or)\b|如果|当|[.]\s+\S", clause, re.IGNORECASE
    ):
        return None
    name = names[0]
    port = ports[name]
    clock_only = name == spec.ir.timing.clock.value and re.search(
        r"(?:must not|never|do not|禁止|不得).*?(?:data (?:operand|input)|用作数据)",
        clause,
        re.IGNORECASE,
    )
    unused = re.search(
        r"\b(?:unused (?:port|input)|is unused|not used in any logic)\b|不参与任何逻辑|未使用",
        clause,
        re.IGNORECASE,
    )
    if not (clock_only or unused):
        return None
    bits = set(port["bits"])
    if any(bits.intersection(p["bits"]) for p in ports.values() if p["direction"] != "input"):
        return False
    cells = module["cells"].values()
    uses = [
        (cell["type"], pin)
        for cell in cells
        for pin, connected in cell["connections"].items()
        if bits.intersection(connected)
    ]
    if clock_only and not exclusive:
        return bool(uses) and all(
            pin == "CLK" and re.fullmatch(r"\$[as]?dff\w*", kind) for kind, pin in uses
        )
    if not unused:
        return None
    if uses:
        return False
    # If the same clause specifies an exclusive reset, prove the reset connection too.
    if exclusive:
        reset = exclusive[1]
        flops = [c for c in cells if c["type"].startswith("$adff")]
        return (
            bool(flops)
            and reset == spec.ir.timing.reset.value
            and reset in ports
            and all(c["connections"].get("ARST") == ports[reset]["bits"] for c in flops)
        )
    return True


def absence_check(item, spec, netlist, top):
    # Negative requirements have no implementing line. Check elaborated hardware instead.
    if item.get("evidence") and spec.ir and top in netlist.get("modules", {}):
        usage = input_usage_check(item, spec, netlist["modules"][top])
        if usage is not None:
            return usage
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


def trace_bindings(model, task, lines, requirements, retry=False):
    numbered = {
        n: line
        for n, line in enumerate(lines, 1)
        if not retry or re.search(r"(?:<=|(?<![=!<>])=(?!=)|\bif\s*\()", line.split("//")[0])
    }
    trace = model.ask(
        Trace,
        prompt_for("Trace", retry=retry),
        task=task,
        requirements=list(requirements.items()),
        rtl=list(numbered.items()),
    )
    bindings = {}
    for binding in trace.bindings:
        if binding.id in bindings or binding.id not in requirements:
            raise ValueError("Invalid RTL trace IDs")
        if retry and (len(binding.lines) > 6 or any(n not in numbered for n in binding.lines)):
            continue  # Malformed additional evidence cannot close an existing gap.
        if any(
            not 1 <= n <= len(lines)
            or not lines[n - 1].strip()
            or lines[n - 1].lstrip().startswith("//")
            for n in binding.lines
        ):
            raise ValueError("Invalid RTL trace line")
        bindings[binding.id] = binding.lines
    return bindings


def coverage(model, task, spec, source, cases, netlist, top, alignment=None):
    lines = source.splitlines()
    requirements = spec.requirements["requirements"]
    summaries = {r["id"]: r["summary"] for r in requirements}
    if alignment is None:
        bindings = trace_bindings(model, task, lines, summaries)
    else:
        # Reuse validated source citations. Imported summaries cannot grant coverage.
        bindings = {
            row["id"]: row["lines"]
            for row in alignment["checks"]
            if not row["advisory"] and row["status"] == "satisfied"
        }
    # Only recheck missing source evidence for exercised behavior. A failed
    # netlist check still overrides any cited line, including on the retry.
    missing = {
        r["id"]: r["summary"]
        for r in requirements
        if cases[r["id"]]
        and not bindings.get(r["id"])
        and any(p.startswith("/behavior/") for p in r.get("paths", []))
    }
    if missing and not spec.lightweight:
        bindings.update(trace_bindings(model, task, lines, missing, retry=True))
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
        "trace_rechecked": [] if spec.lightweight else sorted(missing),
        "simulated_ids": [r["id"] for r in rows if r["passed_cases"]],
        "review_only": [r["id"] for r in rows if not r["passed_cases"]],
        "missing": [r["id"] for r in rows if not r["covered"]],
        "requirements": rows,
    }
