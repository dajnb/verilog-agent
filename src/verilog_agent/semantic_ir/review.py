import re
from typing import Literal

from .schema import Record, source_quote


class Finding(Record):
    action: Literal["add", "replace", "remove", "conflict"]
    path: str
    value: str | int | bool | None
    evidence: str
    reason: str


class Review(Record):
    findings: tuple[Finding, ...]


PROMPT = """独立审核原始硬件需求和当前字段。逐句检查模块名称、端口、位宽、符号、
时钟复位、优先级、条件、边界和验证。即使字段已存在也要检查语义完整性。
仅输出差异。遗漏 add，错误 replace，无依据 remove，原文冲突 conflict。
path 为 /类别/字段名，类别限 module, parameters, clock_domains, features, cdc,
verification, ports, behavior。新增字段名使用英文 snake_case。修改或删除沿用已有路径。
value 为修正后的标量。删除重复字段时 value 填写语义相同的保留字段路径，其他删除或冲突用 null。
evidence 为逐字连续短引文，包含原始标点和空白，禁止省略号拼接。删除可为空。
仅在原文同时明确要求互斥行为时报告 conflict，注意区分时序、条件和不同信号。
明确的时序说明优先于术语或常规做法。不能凭设计惯例推断冲突。已存在的字段不得重复 add。
禁止补充未要求的实现细节、重复同义项或仅变更格式。无问题返回空 findings。"""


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
    history = []
    unresolved = {}
    recheck = []
    for attempt in range(2):
        compact = {
            group: {name: fact["value"] for name, fact in fields.items()}
            for group, fields in mapping.items()
        }
        prompt = PROMPT
        if recheck:
            prompt += (
                "\n重新逐字核实争议字段，比较相同条件、相同时刻下的值。不能证实的推断不报冲突。"
            )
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
