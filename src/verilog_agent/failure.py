"""Render the selected candidate's evidence, never the rejected last attempt."""

import json
import re


def write_failure(repairs, executor, status, reason, attempts, limit):
    best = repairs.best
    root = repairs.directory
    folder = root / f"round-{best.number}"
    origin = next(h["origin"] for h in repairs.history if h["round"] == best.number)
    error = best.error
    evidence = []
    manual = []
    if (
        executor.spec.ir
        and error.stage not in ("static", "unsupported")
        and (folder / "netlist.json").exists()
    ):
        evidence.append("接口检查通过，已核对规格中明确的端口属性")
    partial_ids = set()
    incomplete = set()
    for index, bench in enumerate(executor.benches):
        stage = "smoke" if index == 0 else f"regression{index}"
        log = folder / f"{stage}.log"
        if not log.exists():
            continue
        text = log.read_text(errors="replace")
        if "TEST_PASS" in text.splitlines() and error.stage != stage:
            evidence.append(f"{stage}（{bench}）通过")
            for detail in re.findall(r"^CHECK_PASS (.+)$", text, re.MULTILINE):
                manual.append({"id": None, "text": detail, "test": bench})
        if stage != getattr(executor, "stage", None):
            continue
        # Only count vector markers that match the fixed plan in order.
        markers = re.findall(r"^VECTOR_PASS (\d+) (\d+)$", text, re.MULTILINE)
        passed = set()
        for n, (mark, vec) in enumerate(zip(markers, executor.vectors.rows), 1):
            if mark != (str(n), str(vec.case)):
                break
            passed.add(n)
        for number, case in enumerate(executor.plan.cases, 1):
            required = {
                i for i, v in enumerate(executor.vectors.rows, 1) if v.case == number
            }
            if required and required <= passed:
                evidence.append(
                    f"场景 {number} 通过全部 {len(required)} 条向量：{case.goal}"
                )
                partial_ids.update(case.ids)
            else:
                incomplete.update(case.ids)
    items = (executor.spec.requirements or {}).get("requirements", [])
    supported = [
        {"id": r["id"], "text": r["summary"]} for r in items if r["id"] in partial_ids
    ]
    result = {
        "status": status,
        "reason": reason,
        "repairs": attempts,
        "limit": limit,
        "best_round": best.number,
        "candidate": "best_candidate.v",
        "verified": False,
        "attribution": {
            "origin": origin,
            **error.model_dump(exclude={"history"}, exclude_none=True),
        },
        "partial_requirements": supported + manual,
        "evidence": evidence,
        "unconfirmed_ids": [
            r["id"]
            for r in items
            if r["id"] not in partial_ids or r["id"] in incomplete
        ],
        "history": [
            {k: item[k] for k in ("round", "method", "outcome")}
            for item in repairs.history
        ],
    }
    (root / "failure.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    title = "修复次数已用尽" if attempts >= limit and limit else "任务停止"
    lines = [
        f"# {title} · 未通过验证（{attempts}/{limit}）",
        f"停止原因 `{reason}` · 原始版本记为第 0 轮",
        f"## 1. 最佳候选代码（第 {best.number} 轮，未验证通过）",
        "```verilog",
        best.source.rstrip(),
        "```",
        "## 2. 错误归因",
        f"来源 `{origin}` · 阶段 `{error.stage}` · 类别 `{error.kind}`",
        "```text",
        error.message.strip(),
        "```",
        "## 3. 已实现的部分需求（仅限已有证据）",
    ]
    lines += [f"- {row['test']} · {row['text']}" for row in manual]
    lines += [f"- {s}" for s in evidence] or ["- 暂无可确认的通过项。"]
    lines += [f"- 需求 {r['id']} 有已通过的测试场景 · {r['text']}" for r in supported]
    lines += [
        "未覆盖的行为仍需复核。通过单个场景不代表整条需求均已满足。",
        "## 修复记录",
    ]
    lines += [
        f"- 第 {h['round']} 轮 · {h['method']} · {h['outcome']}"
        for h in repairs.history
    ]
    (root / "failure.md").write_text("\n\n".join(lines) + "\n")
