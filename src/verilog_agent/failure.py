"""Build all deliveries from one candidate's evidence, without invoking models or tools."""

import json
import re
from pathlib import Path

from .guidance import explain, focus_checks
from .repair import vector_prefix
from .verification import interface, literal


def _read(path):
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def _checks(folder):
    # Review replays and discarded patches also emit tool events, under different paths.
    log = folder.parent / "events.jsonl"
    checks = {}
    if log.is_file():
        for line in log.read_text().splitlines():
            event = json.loads(line)
            if event["event"] == "tool" and event.get("log", "").startswith(folder.name + "/"):
                checks[event["stage"]] = event["status"]
    return checks


def _signals(ports, values):
    return {
        name: f"{width}'b{value:0{width}b}" if width < 4 else literal(width, value)
        for (name, width), value in zip(ports.items(), values, strict=True)
    }


def _display(values):
    return "，".join(f"{key}={value}" for key, value in values.items())


def _vectors(executor, folder, diagnostic, checks, evidence):
    stage = getattr(executor, "stage", None)
    if not stage or stage not in checks:
        return {}, set(), set()
    rows = executor.vectors.rows
    count = vector_prefix(folder, executor, stage)
    progress = {"passed_prefix": count, "total": len(rows)}
    passed, incomplete = set(), set()
    for number, case in enumerate(executor.plan.cases, 1):
        steps = [i for i, v in enumerate(rows, 1) if v.case == number]
        if steps and steps[-1] <= count:
            evidence.append(f"场景 {number} 通过全部 {len(steps)} 条向量 · {case.goal}")
            passed.update(case.ids)
        else:
            incomplete.update(case.ids)

    # The simulator's input= field only contains the first pin. Recover the entire vector.
    cycle = diagnostic.get("cycle")
    if (
        checks[stage] == "fail"
        and cycle == count + 1
        and cycle <= len(rows)
        and diagnostic.get("stage") in (stage, "oracle")
    ):
        row = rows[cycle - 1]
        inputs, outputs, clock = interface(executor.spec, executor.top)
        progress.update(
            case=row.case, inputs=_signals(inputs, row.inputs), unit="拍" if clock else "条向量"
        )
        if count:
            previous = rows[count - 1]
            evidence.append(
                f"第 {count} {progress['unit']}匹配 · {_display(_signals(inputs, previous.inputs))}"
                f" → {_display(_signals(outputs, previous.expected))}"
            )
    return progress, passed, incomplete


def _evidence(executor, folder, diagnostic):
    checks = _checks(folder)
    evidence, manual = [], []
    if (
        checks.get("static") == "pass"
        and diagnostic.get("stage") != "static"
        and (folder / "netlist.json").is_file()
    ):
        evidence.append("已核对明确声明的端口属性")
    for index, bench in enumerate(executor.benches if executor else []):
        stage = "smoke" if index == 0 else f"regression{index}"
        if checks.get(stage) != "pass":
            continue
        text = (folder / f"{stage}.log").read_text(errors="replace")
        if "TEST_PASS" in text.splitlines():
            evidence.append(f"{stage}（{bench}）通过")
            for detail in re.findall(r"^CHECK_PASS (.+)$", text, re.MULTILINE):
                manual.append({"id": None, "text": detail, "test": bench})

    progress, passed, incomplete = _vectors(executor, folder, diagnostic, checks, evidence)
    items = (executor.spec.requirements or {}).get("requirements", []) if executor else []
    alignment = {
        r["id"]: r
        for r in _read(folder / "requirement_alignment.json").get("checks", [])
        if not r.get("advisory")
    }
    coverage = {r["id"]: r for r in _read(folder / "coverage.json").get("requirements", [])}
    requirements, supported, unconfirmed = [], [], []
    for item in items:
        key = item["id"]
        review = alignment.get(key, {})
        structural = coverage.get(key, {})
        row = {"id": key, "text": item["summary"]}
        netlist = structural.get("port_check")
        if netlist is None:
            netlist = structural.get("absence_check")
        simulated = key in passed
        if simulated:
            supported.append(row)
        if (
            not simulated
            or key in incomplete
            or netlist is False
            or review.get("status") in ("missing", "contradicted")
        ):
            unconfirmed.append(key)
        simulation = "passed" if simulated else "unmapped"
        if key in incomplete:
            simulation = "partial" if simulated else "incomplete"
        requirements.append(
            {
                **row,
                "review": review.get("status"),
                "lines": review.get("lines", []),
                "simulation": simulation,
                "netlist": netlist,
            }
        )
    return {
        "checks": checks,
        "vectors": progress,
        "requirements": requirements,
        "partial_requirements": supported + manual,
        "evidence": evidence,
        "unconfirmed_ids": unconfirmed,
    }


def _verdict(status, reason, diagnostic, exhausted):
    if status == "passed":
        return "A", "已通过 Agent 自验", "可使用已验证版本。测试范围以本次执行记录为准。"
    if status == "need_clarification":
        return "C", "需求待澄清", "请先确认冲突的接口或时序约束，再重新运行。"
    if status == "tool_error":
        return "C", "验证工具执行中断", "检查工具安装、运行日志和超时设置，再复跑相同版本。"
    if status == "error":
        return "C", "任务中断", "请检查停止原因和运行日志，排除异常后重试。"
    if status == "partial" or diagnostic.get("kind") == "verification":
        return "C", "功能验证不完整", "请调整测试计划后重跑，或用 `--tb` 提供独立的自检测试程序。"
    if status == "inconclusive" or diagnostic.get("origin") == "oracle":
        if reason == "verification_dispute":
            return "B", "验证结果待复核", "复测未能确认原诊断，请检查复现条件和测试台。"
        if diagnostic.get("stage") == "alignment" or reason == "requirement_dispute":
            return "B", "需求对照待复核", "按原文核对争议条目和源码行，确认后再修改 RTL。"
        return (
            "B",
            "验证结果待复核",
            "参考规则与仿真结果存在分歧。请用独立测试台复核，暂不据此修改 RTL。",
        )
    if diagnostic.get("origin") in ("coverage", "testbench"):
        return "C", "验证证据不足", "请核对测试台、覆盖记录和网表检查结果，再执行回归。"
    if diagnostic.get("origin") == "rtl_behavior":
        advice = "用保留版本重现首个不匹配，检查对应输出逻辑。修正后重跑全部测试。"
    else:
        advice = "请核对保留版本的诊断和源码，修正后重新运行完整验证。"
    return "D", "修复次数已用尽" if exhausted else "验证未通过", advice


def finalize(result, limit, repairs=None, executor=None, source=None):
    """Use the retained version after rollback, or the current source on early exits."""
    root = Path(result["directory"])
    status, attempts = result["status"], result["repairs"]
    history = repairs.history if repairs else []
    best = repairs.best if repairs else None
    candidate = None
    if status == "passed":
        candidate = "verified.v"
    elif best and status != "partial":
        candidate, source = "best_candidate.v", best.source
    elif source:
        candidate = "candidate.v"
    number = result["best_round"] if result["best_round"] is not None else attempts
    if candidate:
        (root / candidate).write_text(source)
    entry = next((h for h in history if h["round"] == number), {})
    diagnostic = {
        k: v for k, v in entry.get("diagnostic", {}).items() if k != "history" and v is not None
    }
    if diagnostic:
        diagnostic["origin"] = entry.get("origin")
    exhausted = bool(attempts and attempts >= limit)
    grade, title, advice = _verdict(status, result["reason"], diagnostic, exhausted)
    result.update(
        grade=grade,
        candidate=candidate,
        candidate_round=number if candidate else None,
        delivery_report="delivery.md",
        delivery_json="delivery.json",
    )
    names = ["delivery"]
    if status != "passed" and best and exhausted:
        result["failure_report"] = "failure.md"
        names.append("failure")
    data = {
        **result,
        "title": title,
        "advice": advice,
        "limit": limit,
        "verified": status == "passed",
        "attribution": diagnostic,
        **_evidence(executor, root / f"round-{number}", diagnostic),
        "history": [{k: h[k] for k in ("round", "method", "outcome")} for h in history],
    }
    rejections = []
    if result["reason"] == "functional_test_unavailable":
        rejections = _read(root / "verification_quality.json").get("rejections", [])
    data["explanations"] = explain(data, rejections)
    data["focus_checks"] = focus_checks(data, executor)
    markdown = _render(data, source)
    serialized = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    for name in names:
        (root / f"{name}.json").write_text(serialized)
        (root / f"{name}.md").write_text(markdown)


def _render(data, source):
    d, checks, vectors = data["attribution"], data["checks"], data["vectors"]
    lines = [
        f"# {data['grade']} · {data['title']}",
        f"代码修复 {data['repairs']}/{data['limit']} 次",
        "",
        *[f"- {note}" for note in data["explanations"]],
    ]
    if all(k in d for k in ("cycle", "signal", "expected", "actual")):
        where = (
            f"第 {d['cycle']} {vectors['unit']}" if vectors.get("unit") else f"测试点 {d['cycle']}"
        )
        lines += [
            "",
            f"**{where} · {d['signal']} 不匹配**（十六进制）",
            f"期望 `{d['expected']}`，实测 `{d['actual']}`。",
        ]
        if vectors.get("inputs"):
            lines.append(f"输入 · `{_display(vectors['inputs'])}`")
        elif d.get("input_value"):
            lines.append(f"测试台记录的输入 · `{d['input_value']}`")
    lines += ["", data["advice"], ""]
    if data["focus_checks"]:
        lines += ["## 建议优先检查（依据原始需求，尚待验证）", ""]
        for n, check in enumerate(data["focus_checks"], 1):
            refs = "、".join(f"R{i}" for i in check["ids"])
            lines.append(f"{n}. **{refs}** · {check['text']}")
        lines.append("")
    if source:
        label = "已验证" if data["verified"] else "未通过完整自验"
        lines += [
            f"交付 `{data['candidate']}` · 第 {data['candidate_round']} 轮（{label}）",
            "",
            "## 交付代码",
            "```verilog",
            source.rstrip(),
            "```",
        ]
    else:
        lines.append("当前没有可交付的代码。")
    lines += ["", "## 验证记录"]
    if checks:
        states = {"pass": "通过", "fail": "未通过"}
        tools = {
            "static": "Yosys 静态检查",
            "synthesis": "Yosys 综合",
            "compile_only": "Icarus 编译",
            "smoke": "冒烟仿真",
            "compile_smoke": "测试台编译",
        }
        for stage, status in checks.items():
            name = tools.get(
                stage,
                stage.replace("compile_regression", "回归编译 #").replace(
                    "regression", "回归仿真 #"
                ),
            )
            lines.append(f"- {name} · {states.get(status, status)}")
        if "synthesis" not in checks:
            lines.append("- Yosys 综合 · 本轮未取得结果")
    else:
        lines.append("没有已完成的工具检查记录。")
    if vectors:
        lines.append(f"- 连续通过 {vectors['passed_prefix']}/{vectors['total']} 条测试向量。")
    lines += [f"- {s}" for s in data["evidence"]]
    lines += ["", "## 需求证据"]
    rows = [f"- {r['test']} · {r['text']}" for r in data["partial_requirements"] if r["id"] is None]
    unmapped = 0
    for r in data["requirements"]:
        if r["simulation"] == "unmapped" and not r["review"] and r["netlist"] is None:
            unmapped += 1
            continue
        proof = [
            {
                "passed": "关联场景通过",
                "incomplete": "关联场景未完成",
                "partial": "部分场景通过",
                "unmapped": "无独立场景",
            }[r["simulation"]]
        ]
        if r["review"]:
            location = "、".join(str(n) for n in r["lines"])
            review = {
                "satisfied": "符合",
                "missing": "未找到实现",
                "contradicted": "与原文有冲突",
                "ambiguous": "有歧义",
            }
            proof.append(
                f"源码审查{review.get(r['review'], '待确认')}"
                + (f"（第 {location} 行）" if location else "")
            )
        if r["netlist"] is not None:
            proof.append("网表检查通过" if r["netlist"] else "网表不符")
        text = " ".join(r["text"].split())
        rows.append(f"- R{r['id']} · {'，'.join(proof)} · {text}")
    if unmapped:
        rows.append(f"- {unmapped} 条原文未关联独立测试场景，不能据此判断功能缺失。")
    lines += rows or ["暂无逐条需求证据。"]
    if data.get("timing_defaults"):
        defaults = {
            "posedge": "上升沿采样",
            "negedge": "下降沿采样",
            "synchronous": "同步复位",
            "asynchronous": "异步复位",
            "low": "低电平有效",
            "high": "高电平有效",
        }
        lines.append(
            "- 默认时序假设 · "
            + "，".join(defaults.get(v, v) for v in data["timing_defaults"].values())
        )
    if not data["verified"] or unmapped or data["explanations"]:
        lines += [
            "",
            "原始需求、逐项证据和详细诊断见 `delivery.json`，完整执行日志见 `events.jsonl`。",
        ]
    if data["history"]:
        lines += ["", "## 执行记录"]
        actions = {
            "seed": "载入初稿",
            "generate": "生成",
            "patch": "局部修复",
            "replan": "重新规划",
        }
        outcomes = {
            "baseline": "记录初始错误",
            "improved": "验证进度提升",
            "rollback": "回滚",
            "stop": "暂停",
            "passed": "通过",
            "basic_only": "仅通过基础检查",
        }
        for h in data["history"]:
            method, outcome = h["method"], h["outcome"]
            lines.append(
                f"- 第 {h['round']} 轮 · {actions.get(method, method)} · {outcomes.get(outcome, outcome)}"
            )
    return "\n".join(lines) + "\n"
