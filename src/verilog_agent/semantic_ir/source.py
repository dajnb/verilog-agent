"""Keep source clauses authoritative. Imported decompositions are audit data only."""

import re
from typing import Literal

from pydantic import Field

from ..prompts import render
from .plan import anchors, auxiliary, source_units
from .review import HEADER
from .schema import Record, source_quote


def confirmed_answers(task, saved):
    if saved is None:
        return {}
    if not isinstance(saved, dict) or saved.get("schema_version") not in ("2.0", "3.0", "4.0"):
        raise ValueError("需要 V2、V3 或 V4 需求文件")
    if not isinstance(saved.get("task"), str) or saved["task"].strip() != task.strip():
        raise ValueError("任务与需求文件不匹配")
    try:
        if not isinstance(saved.get("requirements", []), list):
            raise TypeError("需求列表格式无效")
        questions = {q["key"]: q["default"] for q in saved.get("questions", [])}
        choices = saved.get("decisions", {})
        if not isinstance(choices, dict) or not all(isinstance(c, dict) for c in choices.values()):
            raise ValueError("无效的澄清记录")
    except (KeyError, TypeError) as exc:
        raise ValueError("无效的需求文件或澄清问题") from exc
    answers = {}
    for key, choice in choices.items():
        if choice.get("source") != "answer":
            continue
        value = choice.get("value")
        if (
            type(value) not in (str, int, bool)
            or key not in questions
            or type(value) is not type(questions[key])
            or not str(value).strip()
        ):
            raise ValueError(f"无效的用户补充字段 {key}")
        answers[key] = {"value": value, "source": "answer"}
    return answers


def source_document(task, saved=None):
    """Assign stable IDs to full clauses, without generating inferred behavior."""
    answers = confirmed_answers(task, saved)
    items, notes, seen = [], [], set()
    constraints = {}
    if any(key == "clock_count" for key, *_ in anchors(task)):
        constraints["clock_domains"] = {"clock_count": {"value": 2}}
    elif "clock_count" in answers:
        constraints["clock_domains"] = {"clock_count": answers["clock_count"]}
    for quote in source_units(task, compact=True):
        normalized = " ".join(quote.split())
        if auxiliary(quote) or not re.search(r"\w", quote):
            notes.append(quote)
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        number = len(items) + 1
        path = f"/behavior/source_{number}"
        if HEADER.fullmatch(quote) or re.fullmatch(
            r"(?:Implement )?module\s+\w+\s*\(.*\)\.?", quote, re.IGNORECASE | re.DOTALL
        ):
            path = "/module/module_interface_declaration"
        elif re.match(
            r"(?:用|使用|编写|提供|请编写)?自检测试台|(?:write |use )?a self[- ]checking testbench",
            quote,
            re.IGNORECASE,
        ):
            path = (
                "/verification/coverage_saturation_boundary"
                if re.search(r"饱和边界|saturation boundar", quote, re.IGNORECASE)
                else "/verification/testbench_type"
            )
        elif re.fullmatch(
            r"(?:no|without) (?:a )?clock(?: or reset)?[.]?|(?:无|无需)时钟", quote, re.IGNORECASE
        ):
            path = "/clock_domains/has_clock"
            constraints.setdefault("clock_domains", {})["has_clock"] = {"value": False}
        elif re.fullmatch(r"(?:no|without) (?:a )?reset[.]?|(?:无|无需)复位", quote, re.IGNORECASE):
            path = "/parameters/has_reset"
            constraints["parameters"] = {"has_reset": {"value": False}}
        items.append(
            {
                "id": number,
                "summary": quote,
                "evidence": quote,
                "kind": "core" if path.startswith("/behavior/") else "structural",
                "paths": [path],
            }
        )
    if not items:
        raise ValueError("未找到可检查的硬件需求")
    return {
        **constraints,
        "schema_version": "4.0",
        "task": task,
        "requirements": items,
        "auxiliary": notes,
        "decisions": answers,
        "questions": [q for q in (saved or {}).get("questions", []) if q["key"] in answers],
    }


class Match(Record):
    id: int
    status: Literal[
        "satisfied",
        "missing",
        "contradicted",
        "ambiguous",
        "unsupported",
        "duplicate",
        "review_only",
    ]
    lines: tuple[int, ...]
    reason: str = Field(min_length=1)


class Alignment(Record):
    matches: tuple[Match, ...]


def imported_atoms(task, saved, offset):
    atoms, ignored, seen = [], [], set()
    # External summaries must have a quote and are scored separately, even when
    # their evidence overlaps a real requirement. A quote alone proves no entailment.
    for item in saved.get("requirements", []):
        if not isinstance(item, dict):
            ignored.append({"status": "unsupported"})
            continue
        quote = source_quote(task, str(item.get("evidence") or "").strip())
        summary = str(item.get("summary") or "").strip()
        key = (quote, summary)
        if not quote or quote not in task or not summary or key in seen:
            ignored.append(
                {
                    "original_id": item.get("id"),
                    "summary": summary,
                    "status": "duplicate" if key in seen else "unsupported",
                }
            )
            continue
        seen.add(key)
        atoms.append(
            {
                "id": offset + len(atoms) + 1,
                "original_id": item.get("id"),
                "summary": summary,
                "evidence": quote,
                "kind": "imported",
            }
        )

    return atoms, ignored


def check_rows(ask, task, answers, source, atoms):
    lines = source.splitlines()
    result = ask(
        Alignment,
        render("Alignment"),
        task=task,
        answers=answers,
        requirements=atoms,
        rtl=list(enumerate(lines, 1)),
    )
    matches = {m.id: m for m in result.matches}
    if len(matches) != len(result.matches) or set(matches) != {a["id"] for a in atoms}:
        raise ValueError("Requirement alignment returned missing, duplicate or unknown IDs")
    rows, uncertain = [], []
    for atom in atoms:
        match = matches[atom["id"]]
        if any(
            n < 1
            or n > len(lines)
            or not lines[n - 1].strip()
            or lines[n - 1].lstrip().startswith("//")
            for n in match.lines
        ):
            raise ValueError("Invalid requirement evidence line")
        if match.status == "satisfied" and not match.lines:
            raise ValueError("Satisfied requirement has no RTL evidence")
        imported = atom["kind"] == "imported"
        verification = any(path.startswith("/verification/") for path in atom.get("paths", []))
        if (
            not imported
            and match.status != "satisfied"
            and not (verification and match.status == "review_only")
        ):
            uncertain.append(match.id)
        rows.append({**atom, **match.model_dump(), "advisory": imported})
    return rows, uncertain


def compare(ask, task, document, source, saved=None):
    """The primary check never sees imported interpretations or generated plans."""
    answers = document["decisions"]
    rows, uncertain = check_rows(ask, task, answers, source, document["requirements"])
    report = {"checks": rows, "ignored": [], "needs_review": uncertain}
    if saved and saved.get("schema_version") != "4.0":
        imported, report["ignored"] = imported_atoms(task, saved, len(rows))
        if imported:
            try:
                advisory, _ = check_rows(ask, task, answers, source, imported)
                rows.extend(advisory)
            except (ValueError, RuntimeError) as exc:
                report["advisory_error"] = str(exc)
    return report
