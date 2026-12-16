"""One model request plans cases and stimulus, without seeing candidate RTL."""

from pydantic import Field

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
    oracle = (
        "Python calculates all expected values. Return expected=[] in every row. "
        "Use ONLY the supplied goal names verbatim in case.goal. Choose the relevant subset. "
        "recovery means reset after saturation then accumulate again. overflow means crossing "
        "from below the limit. Use nonzero data when testing hold."
        if reference != "model"
        else "Include expected output bit patterns in listed order for each row. "
        "Describe stimulus conditions in goal, without revealing the expected output."
    )
    suite = model.ask(
        Suite,
        "Plan a compact black-box test suite and its stimulus together. Put structural "
        "requirements in review_only, observable goals in cases. Cover every supplied ID. "
        "Use the structural_ids as a guide. Group related IDs under one case when applicable. "
        "Include reset, hold, boundaries and overflow when applicable. Return 2-32 distinct "
        "test steps in one continuous sequence. Each row.case is the 1-based INDEX into "
        "cases, never a requirement ID. Exercise every case. Use all inputs except the clock "
        "in listed order. Use unsigned decimal bit patterns. For sequential designs assert "
        "reset first if present, then release it. One active edge per row. Sample after it. "
        + oracle,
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
    assigned = set(suite.review_only).union(*(case.ids for case in suite.cases))
    deferred = sorted(structural - assigned)
    if deferred:
        suite = suite.model_copy(update={"review_only": (*suite.review_only, *deferred)})
    plan = check_plan(suite, {i for i, _ in requirements})
    if len(plan.cases) != len(suite.cases):
        raise ValueError("Remove cases containing only review_only IDs and renumber rows")
    return plan, Vectors(rows=suite.rows), deferred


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
        "Independently compute every output for each numbered input in the continuous sequence. "
        "expected must contain ONLY unsigned decimal output values, in port order. "
        "For one output, each inner array is [value], never include a width, step or case number. "
        "Sample after each active edge. A witness must be a step "
        "assigned to that case that actually triggers its goal, considering previous state. "
        "Return one witness per realized case, omit unrealized cases. List missing observable "
        "requirements, mislabeled cases, missing boundary or reset tests in missing. "
        "Do not request simulation of structural requirements. Empty missing if complete.",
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
    hits = {}
    for witness in review.witnesses:
        n = witness.step
        if (
            not 1 <= n <= len(vectors.rows)
            or vectors.rows[n - 1].case != witness.case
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
