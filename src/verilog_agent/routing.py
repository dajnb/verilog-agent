"""Evidence-backed complexity scoring for the RTL generation graph."""

import re
from typing import Literal

from .models import Spec
from .semantic_ir.schema import Record

# Keep numerical features independent of the model's judgment.
WEIGHTS = {
    "sequential": 1,
    "fsm": 2,
    "memory": 2,
    "datapath": 2,
    "protocol": 2,
    "dependencies": 3,
    "cdc": 4,
    "parameterized": 1,
}
PATTERNS = {
    "fsm": r"状态机|(?<![a-z])fsm(?![a-z])|state[ _-]machine",
    "memory": r"存储器|寄存器堆|环形缓冲|(?<![a-z])(?:fifo|[bs]?ram|rom|memory)(?![a-z])",
    "datapath": r"流水线|多级运算|多阶段运算|pipelined?|multi.stage datapath",
    "protocol": r"(?<![a-z])(?:uart|spi|i2c|axi\d*|apb|ahb)(?![a-z])",
    "dependencies": r"多模块|子模块|(?:多个|[二两三四五六七八2-8]个)模块|sub[ _-]?modules?|multi[ _-]?module",
    "cdc": r"多时钟|双时钟|跨时钟域|异步\s*fifo|(?:multi|dual)[ _-]?clock|"
    r"clock domain crossing|async(?:hronous)?[ _-]fifo|(?<![a-z])cdc(?![a-z])",
    "parameterized": r"参数化|parameteri[sz]ed|parameter\s+\w+",
}
NEGATION = re.compile(
    r"(?:不|无需|禁止|不得|不要|无|未|非)(?:需要|支持|使用|采用|包含|引入|允许|拆分为|使用任何)?\s*$"
    r"|\b(?:no|without|not|avoid)(?: using| use| a| any)*\s+$",
    re.IGNORECASE,
)


class Judgment(Record):
    feature: Literal["fsm", "memory", "datapath", "protocol", "parameterized", "sequential"]
    present: bool
    evidence: str


class RouteReview(Record):
    judgments: tuple[Judgment, ...]


class Decision(Record):
    features: dict[str, int | bool]
    score_breakdown: dict[str, int]
    initial_score: int
    score: int
    complexity: str
    mode: str
    overrides: tuple[str, ...]
    triggers: tuple[str, ...]
    review_status: str
    fallback_reason: str | None
    corrections: tuple[Judgment, ...]


def matches(pattern, text):
    for match in re.finditer(pattern, text, re.IGNORECASE):
        if not NEGATION.search(text[: match.start()]):
            return True
    return False


def extract_features(task, spec):
    doc = spec.requirements or {}
    facts = {}
    conflicts = []
    for category in (
        "module",
        "features",
        "behavior",
        "parameters",
        "clock_domains",
        "cdc",
        "decisions",
    ):
        for key, field in doc.get(category, {}).items():
            facts[key] = field["value"]
    ports = (
        len(spec.ir.ports)
        if spec.ir
        else sum(
            name not in ("input", "output", "inout", "wire", "reg") for name in spec.ports.split()
        )
    )
    features = {
        "requirement_count": len(doc.get("requirements", [])),
        "port_count": ports,
        "sequential": spec.timing == "sequential",
    }
    for name, pattern in PATTERNS.items():
        explicit = matches(pattern, task)
        inferred = any(
            (key == name and value is True) or matches(pattern, f"{key} {value}")
            for key, value in facts.items()
            if value not in (False, "false", "no") and not key.startswith(("no_", "disable_"))
        )
        if explicit and facts.get(name) is False:
            conflicts.append(name)
        # Avoid reintroducing an explicitly negated feature via inferred field names.
        features[name] = explicit or (inferred and not re.search(pattern, task, re.IGNORECASE))
    clocks = facts.get("clock_count", facts.get("clock_domains"))
    if str(clocks).isdigit() and int(clocks) > 1:
        features["cdc"] = True
    if facts.get("safe_sync") is True or facts.get("async_fifo") is True:
        features["cdc"] = True
    stages = facts.get("pipeline_stages")
    if str(stages).isdigit() and not re.search(PATTERNS["datapath"], task, re.IGNORECASE):
        features["datapath"] = int(stages) > 1
    if spec.ir and (spec.ir.timing.latency_cycles.value or 0) > 1:
        # Latency alone does not imply a multi-stage arithmetic datapath.
        features["sequential"] = True
    return features, conflicts


def breakdown(features):
    count = features["requirement_count"]
    return {
        "requirements": int(count >= 10) + int(count >= 20),
        "interface": int(features["port_count"] > 6),
        **{key: weight * int(features[key]) for key, weight in WEIGHTS.items()},
    }


def level(score):
    if score >= 9:
        return "advanced"
    if score >= 5:
        return "complex"
    return "medium" if score >= 2 else "simple"


REVIEW = """根据 task 原文独立检查 RTL 结构，再与 features 的初判逐项比对。初判可能漏掉隐含特征。
- fsm 包括多个命名控制状态之间的条件转移，即使没有出现“状态机”一词也应判 true。仅有时钟不算。
- memory 包括存储阵列或多项队列。datapath 指多级运算。protocol 指通信协议。
- parameterized 指可配置位宽或结构。sequential 指时序逻辑。
排除测试台特征、否定项和没有依据的实现猜测。只返回需要更正的特征，每项一次，
present 为修正后的布尔值，evidence 必须是 task 原文中的连续非空片段。初判全部正确才返回空列表。"""


def decide(task: str, spec: Spec, ask=None) -> Decision:
    features, conflicts = extract_features(task, spec)
    initial = sum(breakdown(features).values())
    single = matches(
        r"(?<!简)单模块|单个模块|single[ -]module|(?:禁止|不得|不要)(?:使用|拆分为)?子模块"
        r"|(?:no|without) submodules?",
        task,
    )
    if single and features["dependencies"]:
        conflicts.append("dependencies")
    triggers = []
    if initial in (1, 2, 4, 5, 8, 9):
        triggers.append("threshold")
    if spec.timing not in ("sequential", "combinational") or not features["port_count"]:
        triggers.append("missing_info")
    if conflicts:
        triggers.append("conflict")

    fallback_reason = None
    corrections = []
    status = "not_needed"
    if triggers and ask is not None:
        try:
            result = RouteReview.model_validate(
                ask(RouteReview, REVIEW, task=task, features=features.copy(), conflicts=conflicts)
            )
            seen = set()
            for item in result.judgments:
                quote = item.evidence.strip()
                if not quote or quote not in task or item.feature in seen:
                    raise ValueError("Ungrounded or repeated routing judgment")
                seen.add(item.feature)
                if item.feature == "sequential" and spec.timing in ("sequential", "combinational"):
                    continue
                if features[item.feature] != item.present:
                    corrections.append(item)
            features.update({item.feature: item.present for item in corrections})
            status = "reviewed"
        except (RuntimeError, ValueError, TimeoutError) as exc:
            fallback_reason = type(exc).__name__
            corrections.clear()
            status = "fallback"
    elif triggers:
        status = "rules_only"

    points = breakdown(features)
    score = sum(points.values())
    complexity = level(score)
    overrides = []
    if features["cdc"]:
        complexity = "advanced"
        overrides.append("cdc")
    if features["dependencies"] and not single:
        if complexity in ("simple", "medium"):
            complexity = "complex"
        overrides.append("explicit_modules")
    mode = {"simple": "direct", "medium": "planned"}.get(complexity, "hierarchical")
    if complexity == "complex" and not features["dependencies"]:
        mode = "adaptive"
    if single:
        overrides.append("single_module")
        if mode in ("hierarchical", "adaptive"):
            mode = "planned"
    return Decision(
        features=features,
        score_breakdown=points,
        initial_score=initial,
        score=score,
        complexity=complexity,
        mode=mode,
        overrides=tuple(overrides),
        triggers=tuple(triggers),
        review_status=status,
        fallback_reason=fallback_reason,
        corrections=tuple(corrections),
    )
