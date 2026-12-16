import re
from typing import Literal

from ..prompts import render as prompt_for
from .schema import Record, source_quote

HEADER = re.compile(r"(?ms)^\s*module\s+\w+\s*(?:#\s*\(.*?\)\s*)?\(.*?\)\s*;")
DECLARATION = re.compile(
    r"(?:(?:input|output|inout|reg|wire|logic|signed|unsigned)\s+)+"
    r"(?:\[[^\]]+\]\s*)?([a-zA-Z_]\w*)\s*;?"
)


class Finding(Record):
    action: Literal["add", "replace", "remove", "conflict"]
    path: str
    value: str | int | bool | None
    evidence: str
    reason: str


class Review(Record):
    findings: tuple[Finding, ...]


def remove_field(mapping, items, group, name, change):
    path = change["path"]
    fields = mapping[group]
    owners = [item["paths"] for item in items.values() if path in item.get("paths", [])]
    target = change["value"]
    # Only merge explicit duplicates. A model suggestion alone cannot retarget a constraint.
    aliases = [
        f"/{group}/{key}"
        for key, fact in fields.items()
        if key != name
        and type(fact["value"]) is type(fields[name]["value"])
        and fact["value"] == fields[name]["value"]
        and fact["evidence"] == fields[name]["evidence"]
    ]
    if target not in aliases and any(len(paths) == 1 for paths in owners):
        change["warning"] = "retained_last_mapping"
        return
    for paths in owners:
        paths.remove(path)
        if target in aliases and target not in paths:
            paths.append(target)
    del fields[name]
    change["applied"] = True


def same_value(old, new):
    if type(old) is not type(new):
        return False
    if not isinstance(old, str):
        return old == new

    # A reviewer may repeat an existing assignment with just its right-hand side.
    def expression(text):
        return re.sub(r"^\s*[a-zA-Z_]\w*\s*=(?!=)\s*", "", text, count=1).strip()

    return old == new or expression(old) == new.strip() or expression(new) == old.strip()


def audit(task, mapping, items, ask, emit):
    headers = HEADER.findall(task)
    history = []
    unresolved = {}
    recheck = []
    for attempt in range(2):
        compact = {
            group: {name: fact["value"] for name, fact in fields.items()}
            for group, fields in mapping.items()
        }
        prompt = prompt_for("Review", retry=bool(recheck))
        if recheck:
            result = ask(Review, prompt, task=task, ir=compact, disputed=recheck)
        else:
            result = ask(Review, prompt, task=task, ir=compact)
        changes = []
        for f in result.findings:
            f = f.model_copy(update={"evidence": source_quote(task, f.evidence)})
            change = {**f.model_dump(), "applied": False}
            changes.append(change)
            if f.action == "conflict":
                if not attempt and (not f.evidence.strip() or f.evidence not in task):
                    change["warning"] = "unverified_conflict_recheck"
                    recheck.append(f.path)
                continue
            if not re.fullmatch(
                r"/(module|parameters|clock_domains|features|cdc|verification|ports|behavior)/[a-zA-Z_]\w*",
                f.path,
            ):
                continue
            _, group, name = f.path.split("/")
            if group == "ports" and f.action in {"add", "replace"} and len(headers) == 1:
                declaration = DECLARATION.fullmatch(str(f.value).strip())
                if declaration and not re.search(rf"\b{declaration[1]}\b", headers[0]):
                    change["warning"] = "outside_declared_interface"
                    continue
            old = mapping.get(group, {}).get(name)
            if (old is None) != (f.action == "add"):
                if (old is None and f.action == "remove") or (
                    old and same_value(old["value"], f.value)
                ):
                    change["warning"] = "already_satisfied"
                continue
            if f.action == "remove":
                remove_field(mapping, items, group, name, change)
                continue
            if (
                not f.evidence.strip()
                or f.evidence not in task
                or f.value is None
                or not str(f.value).strip()
            ):
                # Unsubstantiated suggestions never overwrite the original facts.
                if not old or old["value"] == f.value or group == "behavior":
                    change["warning"] = "rejected_suggestion"
                continue
            if old:
                index = old["requirement"]
            else:
                index = next(
                    (
                        i
                        for i, r in items.items()
                        if not r.get("paths") and r["evidence"] == f.evidence
                    ),
                    len(items) + 1,
                )
                items.setdefault(index, {"summary": f"{name} = {f.value}", "evidence": f.evidence})
                items[index]["paths"] = [f.path]
            mapping.setdefault(group, {})[name] = {
                "value": f.value,
                "source": "review",
                "evidence": f.evidence,
                "requirement": index,
            }
            change["applied"] = True
        history.append(changes)
        for change in changes:
            path = change["path"]
            if unresolved.get(path, {}).get("action") == "conflict":
                continue
            if change["applied"]:
                unresolved.pop(path, None)
            elif "warning" not in change:
                unresolved[path] = change
        emit("source_review", attempt=attempt, changes=changes)
        if any(c["action"] == "conflict" for c in unresolved.values()):
            break
        if not recheck and not any(c["applied"] for c in changes):
            break
    return {
        "rounds": history,
        "warnings": [c for changes in history for c in changes if c.get("warning")],
        "unresolved": list(unresolved.values()),
    }
