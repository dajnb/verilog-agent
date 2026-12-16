"""One model request plans cases and stimulus, without seeing candidate RTL."""

from itertools import accumulate

from pydantic import Field

from .cycle_model import Equations, Machine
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
        Suite,
        prompt_for("Suite", reference=reference),
        task=task,
        goals=goals,
        requirements=requirements,
        structural_ids=sorted(structural),
        decisions=doc.get("decisions", {}),
        inputs=list(inputs.items()),
        outputs=list(outputs.items()),
        clock=clock,
        timing=spec.ir.timing.model_dump(),
        feedback=feedback,
    )
    plan, deferred = validated_plan(suite, structural, {i for i, _ in requirements})
    return plan, Vectors(rows=suite.rows), deferred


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
    expected: tuple[tuple[int, ...], ...]
    witnesses: tuple[Witness, ...]
    missing: tuple[str, ...]


def review_vectors(model, task, spec, plan, vectors, inputs, outputs):
    """Recompute blindly. Do not reveal the proposed outputs or candidate RTL."""
    doc = spec.requirements
    review = model.ask(
        IndependentReview,
        prompt_for("IndependentReview"),
        task=task,
        decisions=doc.get("decisions", {}),
        requirements=[(r["id"], r["summary"]) for r in doc["requirements"]],
        timing=spec.ir.timing.model_dump(),
        inputs=list(inputs.items()),
        output_ports=[{"name": name, "bits": width} for name, width in outputs.items()],
        cases=[(n, c.goal, c.ids) for n, c in enumerate(plan.cases, 1)],
        steps=[
            {"step": n, "case": r.case, "inputs": dict(zip(inputs, r.inputs))}
            for n, r in enumerate(vectors.rows, 1)
        ],
    )
    if len(review.expected) != len(vectors.rows):
        raise ValueError("Independent review needs one result per step")
    for n, (row, expected) in enumerate(zip(vectors.rows, review.expected), 1):
        if row.expected != expected:
            raise ValueError(
                f"Independent expected values disagree at step {n}. Recompute from the spec"
            )
    return checked_witnesses(plan, [r.case for r in vectors.rows], review)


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


def plan_cycles(model, task, spec, inputs, outputs, feedback):
    """Two blind derivations. Only stimuli and case descriptions cross the boundary."""
    doc = spec.requirements or {}
    items = doc.get("requirements", [])
    if not items:
        raise ValueError("Automatic tests require atomic requirement IDs")
    context = {
        "task": task,
        "timing": spec.ir.timing.model_dump(),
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
