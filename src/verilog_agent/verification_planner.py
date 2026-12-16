"""One model request plans cases and stimulus, without seeing candidate RTL."""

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


def plan_tests(model, task, spec, inputs, outputs, clock, reference, feedback):
    doc = spec.requirements or {}
    requirements = [(item["id"], item["summary"]) for item in doc.get("requirements", [])]
    if not requirements:
        raise ValueError("Automatic tests require atomic requirement IDs")
    oracle = (
        "Python calculates all expected values. Return expected=[] in every row."
        if reference != "model"
        else "Include expected output bit patterns in listed order for each row."
    )
    suite = model.ask(
        Suite,
        "Plan a compact black-box test suite and its stimulus together. Put structural "
        "requirements in review_only, observable goals in cases. Cover every supplied ID. "
        "Include reset, hold, boundaries and overflow when applicable. Return 2-32 distinct "
        "test steps in one continuous sequence. Each row.case is the 1-based INDEX into "
        "cases, never a requirement ID. Exercise every case. Use all inputs except the clock "
        "in listed order. Use unsigned decimal bit patterns. For sequential designs assert "
        "reset first if present, then release it. One active edge per row. Sample after it. "
        + oracle,
        task=task,
        requirements=requirements,
        decisions=doc.get("decisions", {}),
        inputs=list(inputs.items()),
        outputs=list(outputs.items()),
        clock=clock,
        timing=spec.ir.timing.model_dump(),
        feedback=feedback,
    )
    plan = check_plan(suite, {i for i, _ in requirements})
    if len(plan.cases) != len(suite.cases):
        raise ValueError("Remove cases containing only review_only IDs and renumber rows")
    return plan, Vectors(rows=suite.rows)
