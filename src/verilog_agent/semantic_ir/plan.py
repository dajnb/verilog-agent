"""Requirement inventory, evidence-backed projection and clarification defaults."""

import re
from typing import Literal

from pydantic import Field

from .review import audit
from .schema import Record


class Requirement(Record):
    summary: str = Field(min_length=1)
    evidence: str = Field(min_length=1)


class Inventory(Record):
    items: tuple[Requirement, ...]


class Constraint(Record):
    requirement: int
    category: Literal[
        "module",
        "parameters",
        "clock_domains",
        "features",
        "cdc",
        "verification",
        "ports",
        "behavior",
    ]
    name: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z_0-9]*$")
    value: str | int | bool
    evidence: str = Field(min_length=1)


class Question(Record):
    key: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z_0-9]*$")
    question: str = Field(min_length=1)
    default: str | int | bool


class Projection(Record):
    constraints: tuple[Constraint, ...]
    questions: tuple[Question, ...]


DECOMPOSE = """把硬件需求分解成独立的原子要求。每项 summary 用中文，evidence 逐字引用原文。
覆盖每个子句，分别列出参数化、时钟数量和关系、各功能、验证要求。并列、斜杠项目分别拆开。
仅提取实际存在的要求。保留否定和数值。每个子句至少对应一项。"""
PROJECT = """将每个编号需求映射为结构化硬件约束。requirement 使用给定编号。
每项必须有独立且具体的英文 snake_case name，value 保留实际约束（可使用参数表达式），
evidence 必须从该编号的引文逐字摘录。多时钟信息放在 clock_domains，参数放在 parameters。
仅输出原文明确指定的值，禁止虚构接口名、协议、验证方法、同步策略。没有具体值时用布尔值 true。questions 仅列出尚需澄清的设计选择，每项附中文问题和可用默认值。
FIFO 数据位宽、深度、反压协议、复位、统计位宽、几乎满和几乎空阈值、同步级数分别使用
data_width, depth, protocol, reset, counter_width, almost_full_threshold,
almost_empty_threshold, sync_stages。阈值按已用条目数表示。"""


def inventory(task, ask):
    clauses = [s.strip() for s in re.split(r"[，。；、,;\n]+", task) if s.strip()]
    if not clauses:
        raise ValueError("请输入硬件需求")
    result = ask(Inventory, DECOMPOSE, task=task)
    items = [item for item in result.items if item.evidence in task and item.evidence.strip()]
    for clause in clauses:
        if not any(clause in item.evidence or item.evidence in clause for item in items):
            items.append(Requirement(summary=clause, evidence=clause))
    return {i: item.model_dump() for i, item in enumerate(items, 1)}


def plan(task, ask, emit):
    emit("original_task", task=task)
    items = inventory(task, ask)
    # Canonicalize clauses entirely described by independent evidence checks.
    checks = list(anchors(task))

    def redundant(item):
        rest = item["evidence"]
        for _, _, _, quote in checks:
            rest = rest.replace(quote, "")
        return rest != item["evidence"] and not re.sub(r"支持|功能|统计|阈值|[、/\s]", "", rest)

    items = {i: item for i, item in enumerate((x for x in items.values() if not redundant(x)), 1)}
    fixed = {}
    for key, category, value, quote in checks:
        index = len(items) + 1
        items[index] = {"summary": key, "evidence": quote}
        fixed[index] = (key, category, value)
    emit("decompose", requirements=items)
    pending = dict(items)
    mapping = {}
    questions = {}
    used = set()
    for attempt in range(3):
        requested = {i: item for i, item in pending.items() if i not in fixed}
        result = ask(Projection, PROJECT, task=task, requirements=requested)
        if attempt == 0:
            for i, (key, category, value) in fixed.items():
                mapping.setdefault(category, {})[key] = {
                    "value": value,
                    "source": "user",
                    "evidence": items[i]["evidence"],
                    "requirement": i,
                }
                items[i]["paths"] = [f"/{category}/{key}"]
                used.add(key)
            questions = {q.key: q.model_dump() for q in result.questions}
        for c in result.constraints:
            if c.requirement not in requested or c.name in used:
                continue
            quote = pending[c.requirement]["evidence"]
            if not c.evidence.strip() or c.evidence not in quote or not str(c.value).strip():
                continue
            mapping.setdefault(c.category, {})[c.name] = {
                "value": c.value,
                "evidence": c.evidence,
                "source": "user" if str(c.value) in c.evidence else "inferred",
                "requirement": c.requirement,
            }
            used.add(c.name)
            items[c.requirement].setdefault("paths", []).append(f"/{c.category}/{c.name}")
        pending = {i: item for i, item in pending.items() if "paths" not in item}
        emit("coverage", attempt=attempt, total=len(items), missing=list(pending))
        if not pending:
            break
    review = audit(task, mapping, items, ask, emit)
    pending = {i: item for i, item in items.items() if not item.get("paths")}
    used = {name for fields in mapping.values() for name in fields}
    if "async_fifo" in used:
        questions.pop("clock_domains", None)
        for key, (question, default) in FIFO.items():
            if key.startswith("almost_") and key.removesuffix("_threshold") not in used:
                continue
            if key == "protocol" and "backpressure" not in used:
                continue
            if key == "counter_width" and not used.intersection(
                {"overflow_statistics", "underflow_statistics"}
            ):
                continue
            questions[key] = {"key": key, "question": question, "default": default}
    for key in used:
        questions.pop(key, None)
    for index, item in items.items():
        item["id"] = index
    return {
        "schema_version": "3.0",
        "review": review,
        "task": task,
        "requirements": list(items.values()),
        "coverage": {
            "total": len(items),
            "mapped": len(items) - len(pending),
            "missing": list(pending),
        },
        **mapping,
        "questions": list(questions.values()),
    }


# Independent lexical checks catch omissions in the model's own inventory.
ANCHORS = {
    "parameterized": (r"参数化|parameteri[sz]ed", "parameters", True),
    "clock_count": (r"双时钟|dual[- ]clock", "clock_domains", 2),
    "async_fifo": (r"异步\s*FIFO|async(?:hronous)?\s+fifo", "module", True),
    "backpressure": (r"反压流控|backpressure", "features", True),
    "almost_full": (r"几乎满|almost[_ ]full", "features", True),
    "almost_empty": (r"几乎空|almost[_ ]empty", "features", True),
    "programmable": (r"可编程|programmable", "features", True),
    "overflow_statistics": (r"溢出(?=统计|/下溢统计)|overflow statistics", "features", True),
    "underflow_statistics": (r"下溢(?=统计)|underflow statistics", "features", True),
    "safe_sync": (r"跨时钟域安全同步|CDC synchronization", "cdc", True),
    "verify": (r"验证|verify", "verification", True),
}


def anchors(task):
    for key, label in (
        ("depth", "深度"),
        ("data_width", "数据位宽"),
        ("counter_width", "计数器位宽"),
    ):
        match = re.search(label + r"\s*(?:为|是|=|：|:)?\s*(\d+)", task)
        if match:
            yield key, "parameters", int(match[1]), match[0]
    for key, (pattern, category, value) in ANCHORS.items():
        match = re.search(pattern, task, re.IGNORECASE)
        if match and not re.search(
            r"(?:不|无需|禁止|无|no |without )(?:需要|支持|进行)?$",
            task[: match.start()],
            re.IGNORECASE,
        ):
            yield key, category, value, match[0]


FIFO = {
    "data_width": ("数据位宽是多少？", 32),
    "depth": ("FIFO 深度是多少？", 16),
    "protocol": ("反压握手协议是什么？", "ready/valid"),
    "reset": ("复位极性和释放方式是什么？", "低有效，异步复位，各域同步释放"),
    "counter_width": ("统计计数器位宽是多少？", 32),
    "sync_stages": ("跨域同步级数是多少？", 2),
    "almost_full_threshold": ("几乎满时至少占用多少项？", 14),
    "almost_empty_threshold": ("几乎空时最多占用多少项？", 2),
    "write_clock": ("写时钟及边沿？", "wr_clk posedge"),
    "read_clock": ("读时钟及边沿？", "rd_clk posedge"),
}


def resolve(document, answers):
    if document.get("schema_version") not in ("2.0", "3.0"):
        raise ValueError("需要 V2 或 V3 需求文件")
    questions = {q["key"]: q for q in document["questions"]}
    unknown = answers.keys() - questions.keys()
    if unknown:
        raise ValueError(f"未知问题编号 {sorted(unknown)}")
    choices = {}
    for key, q in questions.items():
        value = answers.get(key, q["default"])
        if type(value) is not type(q["default"]) or not str(value).strip():
            raise ValueError(f"{key} 类型必须与默认值一致且不能为空")
        choices[key] = {"value": value, "source": "answer" if key in answers else "default"}
    if "async_fifo" in document.get("module", {}):
        values = {k: v["value"] for k, v in choices.items()}
        for category in (
            "parameters",
            "features",
            "cdc",
            "clock_domains",
            "ports",
            "behavior",
            "module",
            "verification",
        ):
            values.update({k: v["value"] for k, v in document.get(category, {}).items()})
        if "depth" not in values:
            raise ValueError("缺少深度")
        # Symbolic parameter expressions are retained until elaboration.
        if not str(values["depth"]).isdigit():
            if isinstance(values["depth"], int):
                raise ValueError("深度必须为正数")
            depth = None
        else:
            depth = int(values["depth"])
        if depth is not None and (depth < 4 or depth & (depth - 1)):
            raise ValueError("当前异步 FIFO 模板要求深度为至少 4 的二次幂")
        for key in ("data_width", "counter_width", "sync_stages"):
            if (
                key in values
                and str(values[key]).lstrip("-").isdigit()
                and int(values[key]) < (2 if key == "sync_stages" else 1)
            ):
                raise ValueError(f"{key} 超出范围")
        full, empty = "almost_full_threshold", "almost_empty_threshold"
        defaults = {full: "DEPTH - 2", empty: 2}
        if depth is not None:
            margin = max(1, depth // 8)
            defaults = {full: depth - margin, empty: margin}
        for key, default in defaults.items():
            if key in choices and key not in answers:
                choices[key]["value"] = values[key] = default
        if depth is not None:
            for key in (full, empty):
                if isinstance(values.get(key), int) and not 0 <= values[key] <= depth:
                    raise ValueError("阈值超出深度范围")
        if (
            all(isinstance(values.get(k), int) for k in (full, empty))
            and values[empty] >= values[full]
        ):
            raise ValueError("几乎空阈值应小于几乎满阈值")
    remaining = [q["key"] for q in document["questions"] if q["key"] not in answers]
    return {
        **document,
        "decisions": choices,
        "unanswered": remaining,
        "status": "incomplete"
        if document["coverage"]["missing"] or document.get("review", {}).get("unresolved")
        else "with_defaults"
        if remaining
        else "resolved",
    }
