import json

from pydantic import ValidationError

from ..prompts import render as prompt_for
from .schema import Corrections, SemanticIR, source_quote
from .validator import facts, validate


class Clarification(ValueError):
    pass


def apply_edits(ir, issues, response):
    allowed = {issue.path for issue in issues if issue.severity == "error"}
    data = ir.model_dump(mode="json")
    for edit in response.edits:
        # A provider may address the evidence leaf while returning a whole Fact.
        path = edit.path.removesuffix("/evidence")
        if path not in allowed:
            raise ValueError(f"Unexpected or duplicate repair path {edit.path}")
        allowed.remove(path)
        target = data
        *parents, field = path.strip("/").split("/")
        for key in parents:
            target = target[int(key)] if isinstance(target, list) else target[key]
        updated = edit.replacement.model_dump()
        if path != edit.path:
            target[field]["evidence"] = updated["evidence"]
        else:
            target[field] = updated
    return SemanticIR.model_validate_json(json.dumps(data))


def restore_quotes(ir, task):
    data = ir.model_dump(mode="json")
    for path, fact in facts(ir):
        if not fact.evidence or fact.evidence in task:
            continue
        node = data
        for key in path.strip("/").split("/"):
            node = node[int(key)] if isinstance(node, list) else node[key]
        node["evidence"] = source_quote(task, fact.evidence)
    return SemanticIR.model_validate_json(json.dumps(data))


def extract(task, ask, emit):
    ir = None
    issues = []
    feedback = []
    for attempt in range(3):
        try:
            if ir is None:
                ir = ask(SemanticIR, prompt_for("SemanticIR"), task=task, feedback=feedback)
            else:
                response = ask(
                    Corrections,
                    prompt_for("Corrections"),
                    task=task,
                    current=ir.model_dump(),
                    errors=feedback,
                )
                ir = apply_edits(ir, issues, response)
                emit("ir_patch", attempt=attempt, **response.model_dump())
        except ValidationError as exc:
            feedback = [{"path": list(e["loc"]), "reason": e["msg"]} for e in exc.errors()[:8]]
            emit("ir_schema_error", attempt=attempt, errors=feedback)
            if ir is not None:
                feedback.extend(issue.model_dump() for issue in issues if issue.severity == "error")
            continue
        ir = restore_quotes(ir, task)
        issues = validate(ir, task)
        emit("ir_validation", attempt=attempt, issues=[i.model_dump() for i in issues])
        feedback = [i.model_dump() for i in issues if i.severity == "error"]
        if feedback:
            continue
        blockers = [i for i in issues if i.severity == "clarify"]
        if blockers:
            raise Clarification(", ".join(i.path for i in blockers))
        return ir
    raise ValueError("Semantic IR validation failed after two retries")
