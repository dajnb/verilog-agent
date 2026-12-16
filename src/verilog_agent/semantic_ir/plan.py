"""Requirement inventory, evidence-backed projection and clarification defaults."""

import re
from typing import Literal

from pydantic import Field

from .review import audit
from .schema import Record, source_quote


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


DECOMPOSE = """把硬件需求分解成不重复、可检查的约束。summary 用中文，evidence 逐字连续引用原文。
覆盖接口、参数化、时钟关系、功能和验证要求。保留否定、条件、优先级和数值。
条件和结果应在同一项。相同含义只提取一次。忽略标题、背景、行文引导和代码围栏。
接口声明按完整端口或相关端口组提取，不单独提取模块声明片段、孤立信号名或标点。"""
PROJECT = """将每个编号需求映射为结构化硬件约束。requirement 使用给定编号。
每项必须有独立且具体的英文 snake_case name，value 保留实际约束（可使用参数表达式），
evidence 必须从该编号的引文逐字摘录。多时钟信息放在 clock_domains，参数放在 parameters。
ports 仅用于端口声明，parameters 仅用于参数定义。条件、输出值、状态转移和优先级归入 behavior。
仅输出原文明确指定的值，禁止虚构接口名、协议、验证方法、同步策略。没有具体值时用布尔值 true。questions 仅列出尚需澄清的设计选择，每项附中文问题和可用默认值。
FIFO 数据位宽、深度、反压协议、复位、统计位宽、几乎满和几乎空阈值、同步级数分别使用
data_width, depth, protocol, reset, counter_width, almost_full_threshold,
almost_empty_threshold, sync_stages。阈值按已用条目数表示。"""


HEADER = re.compile(r"(?ms)^\s*module\s+\w+\s*(?:#\s*\(.*?\)\s*)?\(.*?\)\s*;")
LABEL = re.compile(
    r"module interface|behavioral clarifications|primary function|key control flow|"
    r"control flow(?: / decision points)?|(?:important )?data processing(?: (?:and|/) signal interactions)?|"
    r"(?:sample )?verilog code|instruction(?: to generate verilog code)?|"
    r"模块接口|功能要求|验证要求|设计要求|行为说明|功能说明|概述|背景|overview|description",
    re.IGNORECASE,
)


def auxiliary(text):
    label = re.sub(r"^[#\s*\d.\-]+", "", text).rstrip("*:： ").strip()
    if LABEL.fullmatch(label) or re.fullmatch(r"```\w*|\d+[.)]", text):
        return True
    if re.search(
        r"\d|`|\b(must|shall|never|not|reset|when|if|always|clock)\b|必须|禁止|不得|复位|时钟|输入|输出",
        text,
        re.IGNORECASE,
    ):
        return False
    return bool(
        re.match(
            r"背景[：:]|background:|use this (?:sample as a reference|detailed description to generate)|"
            r"(?:this|the) module (?:should perform|has) the following|"
            r"by following these functional|(?:this|the) module .*?useful in applications\b",
            text,
            re.IGNORECASE,
        )
    )


def source_units(task):
    # Keep module headers and wrapped English sentences intact, including original whitespace.
    def prose(block):
        for part in re.split(
            r"[，。；、]+|(?<=[.!?])\s+|\n\s*\n|\n(?=\s*(?:[-*#]|```|\d+[.)]|[一-鿿]))"
            r"|(?<=:)\n|(?<=```)\w*\n",
            block,
        ):
            if part.strip():
                yield part.strip()

    start = 0
    for header in HEADER.finditer(task):
        yield from prose(task[start : header.start()])
        yield header.group().strip()
        start = header.end()
    yield from prose(task[start:])


def inventory(task, ask):
    if not task.strip():
        raise ValueError("请输入硬件需求")
    result = ask(Inventory, DECOMPOSE, task=task)
    clauses = list(source_units(task))
    notes = [s for s in clauses if auxiliary(s)]
    items = []
    for item in result.items:
        quote = source_quote(task, item.evidence.strip())
        item = item.model_copy(update={"evidence": quote})
        if not quote or quote not in task or item in items:
            continue
        if auxiliary(quote) or re.fullmatch(r"module\s+\w+\s*\(?", quote):
            continue
        if any(quote in note for note in notes) and not any(
            quote in s for s in clauses if s not in notes
        ):
            continue
        items.append(item)
    for clause in clauses:
        if clause not in notes and not any(
            clause in item.evidence or item.evidence in clause for item in items
        ):
            items.append(Requirement(summary=clause, evidence=clause))
    if not items:
        raise ValueError("未找到可检查的硬件需求")
    return {i: item.model_dump() for i, item in enumerate(items, 1)}, notes


def structural_path(path, value=None):
    # A model can put output behavior under /ports or state updates under /parameters.
    if (
        path.startswith("/ports/")
        and isinstance(value, str)
        and re.fullmatch(
            r"(?:input|output|inout)\s+(?:(?:wire|reg|logic|signed|unsigned)\s+)*"
            r"(?:\[[\w\s:+*-]+\]\s*)?" + re.escape(path.split("/")[-1]),
            value.strip(),
        )
    ):
        return True
    return bool(
        re.fullmatch(
            r"/module/(?:module_)?name|/ports/(?:port_list|module_ports|module_interface_(?:declaration|definition)"
            r"|\w+_(?:direction|width|signedness))|/parameters/(?:\w+_)?(?:width|depth)(?:_default|_param|_name)?",
            path,
        )
    )


def plan(task, ask, emit):
    emit("original_task", task=task)
    items, notes = inventory(task, ask)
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
            evidence = source_quote(quote, c.evidence)
            if not evidence.strip() or evidence not in quote or not str(c.value).strip():
                continue
            mapping.setdefault(c.category, {})[c.name] = {
                "value": c.value,
                "evidence": evidence,
                "source": "user" if str(c.value) in evidence else "inferred",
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
    structural_fields = {
        f"/{group}/{key}"
        for group, fields in mapping.items()
        for key, fact in fields.items()
        if structural_path(f"/{group}/{key}", fact["value"])
    }
    for index, item in items.items():
        item["id"] = index
        paths = item.get("paths", [])
        structural = paths and structural_fields.issuperset(paths)
        item["kind"] = "structural" if structural else "core"
    return {
        "schema_version": "3.0",
        "review": review,
        "task": task,
        "auxiliary": notes,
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
    review = document.get("review", {})
    blockers = []
    if missing := document["coverage"]["missing"]:
        blockers.append(f"Unmapped requirements: {missing}")
    if unresolved := review.get("unresolved"):
        blockers.append(f"Unresolved review: {[c['path'] for c in unresolved]}")
    return {
        **document,
        "blockers": blockers,
        "warnings": review.get("warnings", []),
        "decisions": choices,
        "unanswered": remaining,
        "status": "incomplete"
        if blockers
        else "with_defaults"
        if remaining
        else "resolved",
    }
