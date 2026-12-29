"""One model request plans cases and stimulus, without seeing candidate RTL."""

import re
from itertools import accumulate
from random import Random

from pydantic import Field

from .cycle_model import Equations, ExpressionError, Logic, Machine
from .plan_repair import InvalidPlan, repair_fields
from .prompts import render as prompt_for
from .semantic_ir.schema import Record


class Scenario(Record):
    goal: str = Field(min_length=1)
    ids: tuple[int, ...]  # Empty only for executor-generated regression probes.


class VerificationPlan(Record):
    cases: tuple[Scenario, ...] = Field(min_length=1, max_length=32)
    review_only: tuple[int, ...]


class Vector(Record):
    case: int
    inputs: tuple[int, ...]
    expected: tuple[int, ...]


class Vectors(Record):
    rows: tuple[Vector, ...] = Field(min_length=2, max_length=128)


class Suite(VerificationPlan):
    rows: tuple[Vector, ...] = Field(min_length=2, max_length=128)


class LogicSuite(Suite):
    logic: Logic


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


def plan_tests(model, task, spec, inputs, outputs, clock, reference, feedback, goals):
    doc = spec.requirements or {}
    items = doc.get("requirements", [])
    requirements = [(item["id"], item["summary"]) for item in items]
    structural = {r["id"] for r in items if r.get("kind") == "structural"}
    if not requirements:
        raise ValueError("Automatic tests require atomic requirement IDs")
    suite = model.ask(
        LogicSuite if reference == "model" else Suite,
        prompt_for("Suite", reference=reference),
        task=task,
        goals=goals,
        requirements=requirements,
        structural_ids=sorted(structural),
        decisions=doc.get("decisions", {}),
        inputs=list(inputs.items()),
        outputs=list(outputs.items()),
        clock=clock,
        timing=spec.interface()["timing"] if spec.lightweight else spec.timing_context(),
        feedback=feedback,
    )
    plan, deferred = validated_plan(suite, structural, {i for i, _ in requirements})
    return plan, suite, deferred


def validated_plan(suite, structural, ids):
    assigned = set(suite.review_only).union(*(case.ids for case in suite.cases))
    deferred = sorted(structural - assigned)
    if deferred:
        suite = suite.model_copy(update={"review_only": (*suite.review_only, *deferred)})
    plan = check_plan(suite, ids)
    if len(plan.cases) != len(suite.cases):
        raise ValueError("Remove cases containing only review_only IDs and renumber rows")
    return plan, deferred


class Witness(Record):
    case: int
    step: int


class IndependentReview(Record):
    logic: Logic
    witnesses: tuple[Witness, ...]
    missing: tuple[str, ...]


def boundary_inputs(inputs):
    """Exhaust small truth tables, otherwise exercise extremes and individual ports."""
    widths = list(inputs.values())
    bits = sum(widths)
    masks = tuple((1 << w) - 1 for w in widths)
    if bits <= 6:
        for value in range(1 << bits):
            yield tuple(
                (value >> offset) & mask
                for offset, mask in zip(accumulate(widths, initial=0), masks)
            )
        return
    yield (0,) * len(widths)
    yield masks
    yield tuple(mask // 3 for mask in masks)
    yield tuple(mask ^ (mask // 3) for mask in masks)
    for i, width in enumerate(widths):
        for value in (1, 1 << (width - 1), masks[i]):
            yield (0,) * i + (value,) + (0,) * (len(widths) - i - 1)


def review_vectors(model, task, spec, plan, suite, inputs, outputs):
    """Recompute blindly. Do not reveal the proposed outputs or candidate RTL."""
    rows = list(suite.rows)
    if any(row.expected for row in rows):
        raise ValueError("Return expected=[] and express outputs using logic.outputs only")
    planner = Machine(suite.logic, inputs, outputs)
    sequence = [r.inputs for r in rows]
    if inputs and len(set(sequence)) < 2:
        raise ValueError("Use distinct input stimuli")
    if {r.case for r in rows} != set(range(1, len(plan.cases) + 1)):
        raise ValueError("Use each 1-based case number and no other case numbers")
    extra = [x for x in dict.fromkeys(boundary_inputs(inputs)) if x not in sequence][:64]
    if extra and (len(rows) + len(extra) > 128 or len(plan.cases) >= 32):
        raise ValueError("Reserve room for boundary probes: use <=64 rows and <=31 cases")
    expected = list(planner.trace(sequence + extra))
    doc = spec.requirements
    review = model.ask(
        IndependentReview,
        prompt_for("IndependentReview"),
        task=task,
        decisions=doc.get("decisions", {}),
        requirements=[(r["id"], r["summary"]) for r in doc["requirements"]],
        timing=spec.timing_context(),
        inputs=list(inputs.items()),
        output_ports=[{"name": name, "bits": width} for name, width in outputs.items()],
        cases=[(n, c.goal, c.ids) for n, c in enumerate(plan.cases, 1)],
        steps=[
            {"step": n, "case": r.case, "inputs": dict(zip(inputs, r.inputs))}
            for n, r in enumerate(rows, 1)
        ],
    )
    witnesses = checked_witnesses(plan, [r.case for r in rows], review)
    audit = Machine(review.logic, inputs, outputs)
    checks = {"witnesses": witnesses, "added": []}
    if extra:
        probe = Scenario(goal="combinational_boundaries", ids=())
        plan = VerificationPlan(cases=(*plan.cases, probe), review_only=plan.review_only)
        number = len(plan.cases)
        witnesses[number] = len(rows) + 1
        checks["added"].append({"goal": probe.goal, "case": number, "first_step": len(rows) + 1})
        rows.extend(Vector(case=number, inputs=x, expected=()) for x in extra)
    for n, other in enumerate(audit.trace(sequence + extra)):
        if expected[n] != other:
            raise ValueError(
                f"Combinational models disagree at step {n + 1}, inputs={rows[n].inputs}"
            )
        rows[n] = rows[n].model_copy(update={"expected": expected[n]})
    models = {"planner": suite.logic.model_dump(), "audit": review.logic.model_dump()}
    return plan, Vectors(rows=tuple(rows)), checks, models


def checked_witnesses(plan, case_numbers, review):
    hits = {}
    for witness in review.witnesses:
        n = witness.step
        if (
            not 1 <= n <= len(case_numbers)
            or case_numbers[n - 1] != witness.case
            or witness.case in hits
        ):
            raise ValueError("Invalid witness in independent verification review")
        hits[witness.case] = n
    missing = [case.goal for i, case in enumerate(plan.cases, 1) if i not in hits]
    if missing or review.missing:
        raise ValueError(
            f"Add tests for unrealized goals or gaps: {missing + list(review.missing)}"
        )
    return hits


class Segment(Record):
    inputs: tuple[int, ...]
    repeat: int = Field(ge=1, le=128)


class CycleCase(Scenario):
    segments: tuple[Segment, ...] = Field(min_length=1, max_length=12)


class CycleSuite(Record):
    equations: Equations
    cases: tuple[CycleCase, ...] = Field(min_length=1, max_length=32)
    review_only: tuple[int, ...]


class CycleAudit(Record):
    equations: Equations
    witnesses: tuple[Witness, ...]
    missing: tuple[str, ...]


def bus_probes(inputs, sequence, case_count):
    # A constant bus can hide a disconnected input even if the nominal scenarios pass.
    # Preserve the original prefix and controls; add a separate varying-data pass.
    if len(set(sequence)) < 2:
        raise ValueError("Use distinct input stimuli")
    if any(len(row) != len(inputs) for row in sequence):
        raise ValueError("Wrong input count")
    constant = [
        n
        for n, width in enumerate(inputs.values())
        if width > 1 and len({row[n] for row in sequence}) == 1
    ]
    extra = []
    if constant:
        if 2 * len(sequence) > 128 or case_count >= 32:
            raise ValueError("Vary the constant multi-bit inputs or reserve room for probes")
        widths = list(inputs.values())
        for k, row in enumerate(sequence):
            extra.append(
                tuple(
                    value ^ (((1 << widths[i]) - 1) if k % 2 else (1 << (widths[i] - 1)))
                    if i in constant
                    else value
                    for i, value in enumerate(row)
                )
            )
    return extra


def initialize(task, timing, inputs, steps, cases, quality):
    """Prefix a real control transaction. Never set internal register values or drop stimuli."""
    if any(len(row) != len(inputs) for _, row in steps):
        raise ValueError("Wrong input count")
    quality.pop("initialization", None)
    control = timing.get("reset")
    level = timing.get("active_level")
    if control is None:
        # Only a declared scalar parallel load is a candidate, never a generic enable.
        loads = [
            name
            for name, width in inputs.items()
            if width == 1 and re.fullmatch(r"(?:i_)?(?:load|ld|pload)(?:_?n)?", name, re.IGNORECASE)
        ]
        prose = re.sub(r"\bmodule\s+\w+\s*\([^;]*?\)\s*;", "", task, flags=re.DOTALL)
        if len(loads) != 1 or not re.search(r"\bload(?:s|ing)?\b|加载|装载", prose, re.IGNORECASE):
            return
        control = loads[0]
        low = bool(re.search(r"active[ -]?low|低有效", prose, re.IGNORECASE))
        high = bool(re.search(r"active[ -]?high|高有效", prose, re.IGNORECASE))
        if high and low:
            return
        level = "low" if low or (not high and control.lower().endswith("n")) else "high"
    if control not in inputs or level not in ("high", "low"):
        return
    pos = list(inputs).index(control)
    active = int(level == "high")
    added = steps[0][1][pos] != active
    if all(row[pos] == active for _, row in steps):
        raise ValueError(f"Include at least one cycle releasing {control}")
    if added:
        row = [0] * len(inputs)
        row[pos] = active
        cases.insert(0, Scenario(goal=f"initialize via {control}", ids=()))
        steps[:] = [(1, tuple(row))] + [(n + 1, row) for n, row in steps]
    quality["initialization"] = {"control": control, "active": active, "added": int(added)}


def derive_vectors(equations, inputs, outputs, steps, clock):
    machine = Machine(equations, inputs, outputs)
    rows = []
    for (number, stimulus), values in zip(steps, machine.trace(v for _, v in steps), strict=True):
        if None in values:
            raise ValueError("Initialize state before observation via reset or load")
        rows.append(Vector(case=number, inputs=stimulus, expected=values))
    if clock and len({r.expected for r in rows}) == 1:
        raise ValueError("Exercise a visible output transition after initialization")
    return Vectors(rows=tuple(rows))


def compact_plan(model, task, spec, inputs, outputs, clock, feedback, quality):
    """Spend the one retry on a local correction when a precise path is known."""
    doc = spec.requirements
    items = doc["requirements"]
    ids = {r["id"] for r in items}
    core = {r["id"] for r in items if r["kind"] == "core"}
    context = {
        "task": task,
        "inputs": list(inputs.items()),
        "outputs": list(outputs.items()),
        "timing": spec.interface()["timing"],
        "decisions": spec.answers(),
        "feedback": feedback,
    }
    schema = CycleSuite if clock else Logic
    prompt = prompt_for(schema.__name__, compact=True)
    if clock:
        context.update(
            requirements=[(r["id"], r["summary"]) for r in items],
            structural_ids=sorted(ids - core),
            required_ids=sorted(ids),
        )

    try:
        suite = model.ask(schema, prompt, **context)
    except InvalidPlan as exc:
        if feedback:
            raise
        suite = repair_fields(model, schema, exc, context, quality)
    if clock:
        equations = suite.equations
        cases = [
            Scenario(goal=c.goal, ids=tuple(i for i in c.ids if i in core)) for c in suite.cases
        ]
        steps = [
            (n, s.inputs)
            for n, c in enumerate(suite.cases, 1)
            for s in c.segments
            for _ in range(s.repeat)
        ]
        initialize(task, context["timing"], inputs, steps, cases, quality)
        if not 4 <= len(steps) <= 128:
            raise ValueError("Use 4 to 128 clock cycles including repeats")
        extra = bus_probes(inputs, [row for _, row in steps], len(cases)) if inputs else []
        if extra:
            cases.append(Scenario(goal="vary_constant_buses", ids=()))
            steps.extend((len(cases), v) for v in extra)
    else:
        equations = suite
        cases = [Scenario(goal="truth_table_or_boundary_probes", ids=())]
        probes = list(boundary_inputs(inputs))
        if sum(inputs.values()) > 6:
            rng = Random(0)
            probes.extend(tuple(rng.getrandbits(w) for w in inputs.values()) for _ in range(12))
        steps = [(1, v) for v in dict.fromkeys(probes)]
        if len(steps) == 1:
            steps *= 2
        if len(steps) > 128:
            raise ValueError("Too many independent ports for the automatic test budget")
    # Coverage mapping is descriptive. Never equate missing IDs with a failed simulation.
    reviewed = ids.difference(*(c.ids for c in cases))
    plan = VerificationPlan(cases=tuple(cases), review_only=tuple(sorted(reviewed)))
    try:
        vectors = derive_vectors(equations, inputs, outputs, steps, clock)
    except ExpressionError as exc:
        if feedback or "field_repair" in quality:
            raise
        path = ("equations/" if clock else "") + exc.path
        problem = InvalidPlan(suite.model_dump(mode="json"), {path: str(exc)})
        fixed = repair_fields(model, schema, problem, context, quality)
        equations = fixed.equations if clock else fixed
        vectors = derive_vectors(equations, inputs, outputs, steps, clock)
    return plan, vectors, equations


def plan_cycles(model, task, spec, inputs, outputs, feedback):
    """Two blind derivations. Only stimuli and case descriptions cross the boundary."""
    doc = spec.requirements or {}
    items = doc.get("requirements", [])
    if not items:
        raise ValueError("Automatic tests require atomic requirement IDs")
    context = {
        "task": task,
        "timing": spec.timing_context(),
        "inputs": list(inputs.items()),
        "outputs": list(outputs.items()),
        "requirements": [(r["id"], r["summary"]) for r in items],
        "decisions": doc.get("decisions", {}),
    }
    structural = {r["id"] for r in items if r.get("kind") == "structural"}
    suite = model.ask(
        CycleSuite,
        prompt_for("CycleSuite"),
        **context,
        structural_ids=sorted(structural),
        required_ids=[r["id"] for r in items],
        feedback=feedback,
    )
    plan, deferred = validated_plan(suite, structural, {r["id"] for r in items})
    segments = [s for case in suite.cases for s in case.segments]
    segment_cases = [n for n, case in enumerate(suite.cases, 1) for _ in case.segments]
    if not 2 <= len(segments) <= 32:
        raise ValueError("Use 2-32 segments; compress identical inputs using repeat")
    if sum(s.repeat for s in segments) > 128:
        raise ValueError("Use at most 128 total cycles including repeats")
    sequence = [s.inputs for s in segments for _ in range(s.repeat)]
    first = Machine(suite.equations, inputs, outputs)
    extra = bus_probes(inputs, sequence, len(plan.cases))
    expected = list(first.trace(sequence + extra))
    audit = model.ask(
        CycleAudit,
        prompt_for("CycleAudit"),
        **context,
        cases=[(n, c.goal, c.ids) for n, c in enumerate(plan.cases, 1)],
        segments=[
            dict(step=n, case=c, **s.model_dump())
            for n, (c, s) in enumerate(zip(segment_cases, segments), 1)
        ],
    )
    second = Machine(audit.equations, inputs, outputs)
    witness = checked_witnesses(plan, segment_cases, audit)
    # A witness denotes the end of a repeated segment in the expanded trace.
    ends = list(accumulate(s.repeat for s in segments))
    checks = {"witnesses": {case: ends[n - 1] for case, n in witness.items()}, "added": []}
    rows = []
    cases = [c for c, s in zip(segment_cases, segments) for _ in range(s.repeat)]
    if extra:
        probe = Scenario(goal="vary_constant_buses", ids=())
        plan = VerificationPlan(cases=(*plan.cases, probe), review_only=plan.review_only)
        number = len(plan.cases)
        checks["added"].append(
            {"goal": probe.goal, "case": number, "first_step": len(sequence) + 1}
        )
        checks["witnesses"][number] = len(sequence) + 1
        cases.extend([number] * len(extra))
        sequence.extend(extra)
    for n, (values, other) in enumerate(zip(expected, second.trace(sequence))):
        if values != other or None in values:
            raise ValueError(f"Cycle models disagree or are uninitialized at step {n + 1}")
        rows.append(Vector(case=cases[n], inputs=sequence[n], expected=values))
    equations = {
        "planner": suite.equations.model_dump(),
        "audit": audit.equations.model_dump(),
        "segments": [dict(case=c, **s.model_dump()) for c, s in zip(segment_cases, segments)],
    }
    return plan, Vectors(rows=tuple(rows)), deferred, checks, equations, (first, second)
