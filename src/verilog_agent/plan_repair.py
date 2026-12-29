"""Scoped corrections for declarative test plans. Only Python selects editable fields."""

import json
import re
from copy import deepcopy

from pydantic import Field, ValidationError

from .prompts import render
from .semantic_ir.schema import Record


class Replacement(Record):
    path: str
    value_json: str = Field(min_length=1, max_length=4096)


class PlanFix(Record):
    edits: tuple[Replacement, ...] = Field(min_length=1, max_length=8)


class InvalidPlan(ValueError):
    def __init__(self, raw, issues):
        self.raw, self.issues = raw, issues
        super().__init__("; ".join(f"{path}: {msg}" for path, msg in issues.items())[:600])


def _target(raw, path):
    parts = path.split("/")
    obj = raw
    for i, name in enumerate(parts):
        key = int(name) if isinstance(obj, list) else name
        if i == len(parts) - 1:
            return obj, key
        obj = obj[key]


def validate_plan(schema, text):
    # Only unwrap a complete fence. Never extract a substring from unexplained text.
    fence = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, re.IGNORECASE | re.DOTALL)
    text = (fence[1] if fence else text).strip()
    raw, end = json.JSONDecoder().raw_decode(text)
    # Some JSON-mode replies echo the schema before the answer. Only ignore a
    # recognizable schema, never select between competing plan instances.
    if (
        text[end:].strip()
        and isinstance(raw, dict)
        and raw.get("type") == "object"
        and (
            "properties" in raw
            and set(raw["properties"]) == set(schema.model_fields)
            and not (set(raw) & set(schema.model_fields))
        )
    ):
        raw = json.loads(text[end:])
    elif text[end:].strip():
        raise ValueError("Expected a single JSON plan, received extra data")
    if type(raw) is not dict or not raw:
        raise ValueError("Expected one plan object")
    for attempt in range(2):
        try:
            return schema.model_validate_json(json.dumps(raw))
        except ValidationError as exc:
            issues = {}
            changed = False
            for error in exc.errors(include_url=False, include_input=False):
                loc = error["loc"]
                if not loc or any("/" in str(k) for k in loc):
                    raise ValueError("Invalid plan structure") from None
                path = "/".join(map(str, loc))
                obj, key = _target(raw, path)
                if error["type"] == "extra_forbidden":
                    del obj[key]
                    changed = True
                elif (
                    error["type"] == "int_type"
                    and isinstance(obj[key], str)
                    and re.fullmatch(
                        r"-?(?:0|[1-9][0-9]{0,79}|0[xX][0-9a-fA-F]{1,64}|0[bB][01]{1,256})",
                        obj[key],
                    )
                ):
                    obj[key] = int(obj[key], 0)
                    changed = True
                else:
                    issues[path] = error["msg"]
            if not changed or attempt:
                # Pydantic can also flag the enclosing tuple as too short after
                # rejecting a child. Never authorize a parent rewrite for a leaf error.
                leaves = {
                    p: msg
                    for p, msg in issues.items()
                    if not any(child.startswith(p + "/") for child in issues)
                }
                raise InvalidPlan(raw, leaves) from None


def repair_fields(model, schema, problem, context, quality):
    allowed = problem.issues
    if not 1 <= len(allowed) <= 8:
        raise ValueError("Too many invalid fields for local repair")
    raw = deepcopy(problem.raw)
    quality["field_repair"] = {"issues": allowed, "status": "requested"}
    fix = model.ask(
        PlanFix,
        render("PlanFix"),
        task=context["task"],
        inputs=context["inputs"],
        outputs=context["outputs"],
        timing=context["timing"],
        decisions=context["decisions"],
        plan=raw,
        errors=allowed,
    )
    if len(fix.edits) != len(allowed) or {e.path for e in fix.edits} != set(allowed):
        raise ValueError("Plan repair must replace exactly the diagnosed fields once")
    for edit in fix.edits:
        obj, key = _target(raw, edit.path)
        obj[key] = json.loads(edit.value_json)
    try:
        result = schema.model_validate_json(json.dumps(raw))
    except ValidationError as exc:
        raise ValueError("Local repair failed schema revalidation") from exc
    quality["field_repair"]["status"] = "schema_valid"
    return result
