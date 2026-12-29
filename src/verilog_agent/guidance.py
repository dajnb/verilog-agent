"""Read-only, deterministic explanations for delivery reports and CLI events."""

import re


def plan_issue(reason):
    match = re.search(r"cases/(\d+)/segments: .*?at most (\d+) items.*?not (\d+)", reason)
    if match:
        index, limit, count = map(int, match.groups())
        return (
            f"第 {index + 1} 个测试场景包含 {count} 个输入片段，单个场景最多允许 {limit} 个。"
            "若有相邻且输入相同的片段，可在保持总时长不变的前提下合并。"
        )
    for pattern, explanation in (
        (
            "visible output transition",
            "初始化后，测试计划给出的预期输出始终相同。请补充能让输出发生变化的输入。",
        ),
        (
            "Initialize state|cycle releasing",
            "测试未能建立可用的初始状态。请检查复位或装载信号是否正确生效并释放。",
        ),
        ("multiple clocks", "自动测试无法处理多个时钟。请提供能分别驱动各时钟的测试台。"),
        (
            "active edge|sequential interface|scalar clock",
            "无法确定何时采样。请确认电路类型、时钟和有效边沿。",
        ),
        ("input count|declared width", "输入数量或取值范围与接口不符，请核对端口和位宽。"),
        (
            "expression|unknown signal|every output",
            "无法计算预期输出，请核对参考规则使用的信号和表达式。",
        ),
        (
            "truncated|validation|cases/|invalid plan|json",
            "测试计划的内容或格式不完整，无法生成可执行的测试。",
        ),
        ("timeout|timed out", "准备自动测试时超时，请稍后重试。"),
    ):
        if re.search(pattern, reason, re.IGNORECASE):
            return explanation
    return "未能准备好自动测试，具体原因可在运行记录中查看。"


def diagnosis(d):
    if d.get("stage") == "unsupported":
        return "代码包含当前验证流程不支持的结构，无法继续自动检查。"
    origin = d.get("origin")
    if origin == "rtl_behavior" and all(d.get(k) is not None for k in ("expected", "actual")):
        return f"仿真输出与预期不符（expected={d['expected']} actual={d['actual']}）。"
    return {
        "rtl_behavior": "仿真中有功能检查未通过，请从首个失败的输入开始复现。",
        "rtl_structure": "代码未通过结构检查、编译或综合，请先检查语法和信号驱动。",
        "interface": "模块接口与要求不一致，请核对模块名、端口名、方向和位宽。",
        "oracle": "预期结果尚不可靠，暂时无法据此判断代码对错。",
        "alignment": "代码与原始需求的对应关系尚未确认。",
        "testbench": "测试程序未能正常完成，无法据此判断代码功能。",
        "coverage": "现有测试未能提供足够的需求验证证据。",
        "review": "源码审查发现疑点，需要结合输入和实测输出复核。",
        "tool": "验证工具未正常执行，尚未得到完整结果。",
        "model": "生成过程未能正常完成。",
    }.get(origin, "本次检查未能完成，详情见运行记录。")


def explain(data, rejections):
    """Do not present rejected plans as RTL failures, or old retries as current issues."""
    warnings = data.get("verification", {}).get("warnings", [])
    notes = []
    if data["reason"] == "functional_test_unavailable":
        basic = {"static": "静态检查", "compile_only": "编译", "synthesis": "综合"}
        passed = [name for stage, name in basic.items() if data["checks"].get(stage) == "pass"]
        if passed:
            notes.append("已通过" + "、".join(passed) + "。")
        notes.append("自动功能仿真未能开始，代码的功能是否正确尚未确认。")
        errors = list(rejections)
        for w in warnings:
            if w["stage"] == "verification_unavailable" and w["reason"] not in errors:
                errors.append(w["reason"])
        notes.extend(f"第 {i} 次测试规划 · {plan_issue(e)}" for i, e in enumerate(errors, 1))
    elif data["status"] == "need_clarification":
        notes.append(
            {
                "duplicate port": "接口中出现重名端口，请确认每个端口的名称和方向。",
                "invalid reset input": "复位信号未对应到输入端口，请核对复位信号名称。",
                "inconsistent clock or reset": "时钟或复位与接口声明不一致，请核对时序和端口。",
            }.get(data["reason"], "部分需求存在歧义，请核对原始接口和时序描述。")
        )
    elif data["attribution"].get("kind") == "verification":
        notes.append(plan_issue(data["attribution"]["message"]))
    elif data["attribution"]:
        notes.append(diagnosis(data["attribution"]))
    stop = {
        "invalid_patch": "最近的修改无法应用，已保留之前的候选代码。",
        "repeated_candidate": "最近的修改与已有版本重复，已保留之前的候选代码。",
        "supervisor_stop": "修复决策已主动停止，请先人工核对现有证据。",
        "supervisor_limit": "已用完本轮允许的修复决策次数。",
        "no_safe_action": "当前没有可继续执行的安全修复操作。",
    }.get(data["reason"])
    if stop:
        notes.append(stop)
    for warning in warnings:
        stage = warning["stage"]
        if stage == "alignment_warning":
            ids = "、".join(f"R{i}" for i in warning.get("ids", []))
            notes.append(f"请对照原文复核 {ids}。" if ids else "本次未能完成原文对照。")
        elif stage in ("coverage_warning", "review_warning"):
            notes.append(
                "部分需求的覆盖情况仍需确认。"
                if stage == "coverage_warning"
                else "源码审查有疑点，请结合仿真记录复核。"
            )
    return list(dict.fromkeys(notes))


# Prioritize the actual failing scenario, then explicit constraints and boundary cases.
_START = r"start bit|起始位"
_STOP = r"stop bit|停止位"
_WAIT = r"wait until|before attempting|recover|等待.*直到|直到.*才|恢复后|等待.*恢复"
_CHECKS = (
    (
        rf"(?:{_START}).*(?:{_STOP})",
        "从起始位开始逐拍标出{count}和停止位，核对首个数据位是否漏计，计数是否多一拍或少一拍。",
    ),
    (_STOP, "在停止位前一拍、采样当拍和后一拍观察{output}，核对输出变化是否提前或延迟。"),
    (
        _WAIT,
        "让{condition}暂时不成立，再恢复正常。检查等待期间是否过早处理新输入，恢复后能否继续工作。",
    ),
    (
        r"overflow|underflow|saturat|溢出|饱和",
        "分别测试刚好到达边界和越过边界的输入，核对结果和溢出处理是否符合原文。",
    ),
    (
        r"\b(?:fifo|handshake|backpressure)\b|\bready\b.*\bvalid\b|\bvalid\b.*\bready\b|满时|空时|反压|握手",
        "在允许和拒绝传输的边界连续提交数据，检查是否丢失、重复或覆盖已接收的数据。",
    ),
    (
        r"\b(?:cycles?|latency|delay|pulses?)\b|延迟|周期|脉冲",
        "标出输入生效的时刻，对比约定时刻前后{output}的变化，检查延迟和持续时间。",
    ),
    (
        r"\b(?:enable|load|hold)\b|使能|装载|保持",
        "切换控制信号并同时改变输入，核对何时应更新、何时应保持。",
    ),
    (
        r"\b(?:signed|extend|width)\b|符号|位宽",
        "选取全零、全一和仅最高位为 1 的输入，逐位核对{output}的结果。",
    ),
    (
        r"\breset\b|复位",
        "在运行中触发复位，再解除复位，核对复位生效时刻、初始值和恢复后的首次输出。",
    ),
)


def focus_checks(data, executor):
    if data["verified"] or not data["candidate"] or not executor:
        return []
    spec = executor.spec
    pending = set(data["unconfirmed_ids"])
    clauses = {}
    for item in (spec.requirements or {}).get("requirements", []):
        text = " ".join((item.get("evidence") or item["summary"]).split())
        if item["id"] in pending and not re.match(r"^module\s+\w+\s*[#(]", text):
            clauses[item["id"]] = text
    if not clauses:
        return []

    case = data["vectors"].get("case")
    failed = set(executor.plan.cases[case - 1].ids) if case else set()
    outputs = (
        [p.name.value for p in spec.ir.ports if p.direction.value == "output"] if spec.ir else []
    )
    signal = data["attribution"].get("signal")
    output = signal if signal in outputs else outputs[0] if len(outputs) == 1 else None
    checks = []
    for pattern, advice in _CHECKS:
        hits = [i for i, text in clauses.items() if re.search(pattern, text, re.IGNORECASE)]
        if not hits:
            continue
        hits.sort(key=lambda i: (i not in failed, not re.search(r"\d", clauses[i])))
        ids = sorted(hits[:2])
        text = " ".join(clauses[i] for i in ids)
        sizes = set(re.findall(r"(\d+)\s*(?:data bits?\b|位数据|个数据位)", text, re.IGNORECASE))
        suggestion = advice.format(
            count=f" {next(iter(sizes))} 个数据位" if len(sizes) == 1 else "数据位",
            condition="停止位条件"
            if re.search(_STOP, text, re.IGNORECASE)
            else "原文要求的恢复条件",
            output=f" `{output}`" if output else "输出",
        )
        checks.append({"ids": ids, "text": suggestion})
    if not checks:
        key = next((i for i in clauses if i in failed), next(iter(clauses)))
        text = clauses[key][:100]
        checks.append(
            {
                "ids": [key],
                "text": f"针对「{text}」选取一个典型输入和一个边界输入，分别核对预期与实际输出。",
            }
        )
    checks.sort(key=lambda item: failed.isdisjoint(item["ids"]))
    return checks[:3]
