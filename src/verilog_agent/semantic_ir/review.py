import re
from typing import Literal

from .schema import Record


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
value 为修正后的标量，删除或冲突用 null。evidence 为逐字连续原文引文，删除可为空。
禁止补充未要求的实现细节、重复同义项或仅变更格式。无问题返回空 findings。"""


def audit(task, mapping, items, ask, emit):
    history = []
    for attempt in range(2):
        compact = {
            group: {name: fact["value"] for name, fact in fields.items()}
            for group, fields in mapping.items()
        }
        result = ask(Review, PROMPT, task=task, ir=compact)
        changes = []
        for f in result.findings:
            change = {**f.model_dump(), "applied": False}
            changes.append(change)
            if f.action == "conflict" or not re.fullmatch(
                r"/(module|parameters|clock_domains|features|cdc|verification|ports|behavior)/[a-zA-Z_]\w*",
                f.path,
            ):
                continue
            _, group, name = f.path.split("/")
            old = mapping.get(group, {}).get(name)
            if (old is None) != (f.action == "add"):
                continue
            if f.action == "remove":
                items[old["requirement"]]["paths"].remove(f.path)
                del mapping[group][name]
            else:
                if (
                    not f.evidence.strip()
                    or f.evidence not in task
                    or f.value is None
                    or not str(f.value).strip()
                ):
                    continue
                if old:
                    index = old["requirement"]
                else:
                    index = len(items) + 1
                    items[index] = {"summary": f.reason, "evidence": f.evidence, "paths": [f.path]}
                mapping.setdefault(group, {})[name] = {
                    "value": f.value,
                    "source": "review",
                    "evidence": f.evidence,
                    "requirement": index,
                }
            change["applied"] = True
        history.append(changes)
        emit("source_review", attempt=attempt, changes=changes)
        if not changes or any(c["action"] == "conflict" for c in changes):
            break
    return {"rounds": history, "unresolved": [c for c in history[-1] if not c["applied"]]}
