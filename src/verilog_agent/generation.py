"""LangGraph workflow for the first RTL candidate."""

import json
import os
import re
from graphlib import TopologicalSorter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import Field

from .models import Spec
from .prompts import render as prompt_for
from .routing import Decision, decide
from .rtl_rag import search
from .semantic_ir.schema import Record


class Block(Record):
    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    interface: str
    responsibility: str
    dependencies: tuple[str, ...]


class DesignPlan(Record):
    blocks: tuple[Block, ...]
    signals: tuple[str, ...]
    datapath: str
    control_and_timing: str
    verification_goals: tuple[str, ...]


class Generated(Record):
    rtl: str = Field(min_length=1)
    implemented_ids: tuple[int, ...]
    assumptions: tuple[str, ...]
    unresolved: tuple[str, ...]


class CodeReview(Record):
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


class AgentState(TypedDict, total=False):
    task: str
    top: str
    spec: Spec
    hints: list[str]
    mode: str
    routing: Decision
    repair_feedback: dict
    plan: DesignPlan
    context: dict
    files: dict[str, str]
    review: CodeReview


def route(task, spec):
    return decide(task, spec).complexity


def ordered(plan, top, hierarchical):
    blocks = {b.name: b for b in plan.blocks}
    if len(blocks) != len(plan.blocks) or top not in blocks or len(blocks) > 8:
        raise ValueError("Expected unique blocks including top, at most eight")
    graph = {name: b.dependencies for name, b in blocks.items()}
    if any(dep not in blocks for deps in graph.values() for dep in deps):
        raise ValueError("Undefined module dependency")
    order = list(TopologicalSorter(graph).static_order())
    reachable = {top}
    for name in reversed(order):
        if name in reachable:
            reachable.update(graph[name])
    if reachable != set(blocks) or hierarchical != (len(blocks) > 1):
        raise ValueError("Plan must match routing mode and connect every block to top")
    return [blocks[name] for name in order]


def context(state, budget=24000):
    spec = state["spec"]
    doc = spec.requirements or {}
    data = {
        "task": state["task"],
        "top": state["top"],
        "mode": state["mode"],
        "interface": spec.ir.model_dump() if spec.ir else spec.model_dump(exclude={"requirements"}),
        "requirements": [(r["id"], r["summary"]) for r in doc.get("requirements", [])],
        "decisions": doc.get("decisions", {}),
        "design": state["plan"].model_dump(),
        "hints": [],
    }

    # Conservative UTF-8 byte ceiling on the variable context. Never truncate constraints.
    def size():
        return len(json.dumps(data, ensure_ascii=False).encode())

    if size() > budget:
        raise ValueError("Required design context exceeds byte budget")
    for hint in dict.fromkeys(state["hints"]):
        data["hints"].append(hint)
        if size() > budget:
            data["hints"].pop()
    return data


def with_references(state, block, budget=24000):
    """Keep retrieved examples local to the generation call for this module."""
    data = state["context"].copy()
    if os.getenv("VERILOG_AGENT_RAG", "1") == "0":
        return data
    spec = state["spec"]
    if len(state["plan"].blocks) == 1:
        pieces = [
            state["task"], spec.function, block.responsibility,
            state["plan"].datapath, state["plan"].control_and_timing,
            *(summary for _, summary in data["requirements"]),
        ]
    else:
        pieces = [block.name, block.responsibility, block.interface]
    query = "\n".join(dict.fromkeys(pieces))
    refs = []
    for hit in search(query, spec):
        trial = {**data, "rtl_references": [*refs, hit]}
        if len(json.dumps(trial, ensure_ascii=False).encode()) <= budget:
            refs.append(hit)
    if refs:
        data["rtl_references"] = refs
    return data


def audit_code(model, context_data, files, emit):
    data = {k: v for k, v in context_data.items() if k != "hints"}
    result = model.ask(
        CodeReview,
        prompt_for("CodeReview"),
        requirements=data,
        rtl=files,
    )
    emit("code_review", **result.model_dump())
    return result


def workflow(model, emit):
    def router(state):
        if state.get("repair_feedback"):
            emit("replan", mode="planned", base_round=state["repair_feedback"]["base_round"])
            return {"mode": "planned"}
        decision = decide(state["task"], state["spec"], model.ask)
        emit("route", **decision.model_dump(mode="json"))
        return {"mode": decision.mode, "routing": decision}

    def direct(state):
        block = Block(
            name=state["top"],
            interface=state["spec"].ports,
            responsibility=state["task"],
            dependencies=(),
        )
        return {
            "plan": DesignPlan(
                blocks=(block,),
                signals=(),
                datapath="",
                control_and_timing="",
                verification_goals=(),
            )
        }

    def planner(state):
        top = state["top"]
        mode = state["mode"]
        plan = model.ask(
            DesignPlan,
            prompt_for("DesignPlan", mode=mode),
            task=state["task"],
            top=top,
            interface=state["spec"].ir.model_dump() if state["spec"].ir else None,
            decisions=(state["spec"].requirements or {}).get("decisions", {}),
            repair_feedback=state.get("repair_feedback"),
        )
        if mode == "adaptive":
            mode = "hierarchical" if len(plan.blocks) > 1 else "planned"
        blocks = ordered(plan, top, mode == "hierarchical")
        emit("design_plan", mode=mode, order=[b.name for b in blocks])
        return {"mode": mode, "plan": plan.model_copy(update={"blocks": tuple(blocks)})}

    def build(state):
        data = context(state)
        emit(
            "context",
            hints=len(data["hints"]),
            bytes=len(json.dumps(data, ensure_ascii=False).encode()),
        )
        return {"context": data}

    def generate(state):
        files = {}
        headers = {}
        for block in state["plan"].blocks:
            inputs = with_references(state, block)
            emit(
                "rtl_rag",
                module=block.name,
                backend=inputs["rtl_references"][0]["backend"] if "rtl_references" in inputs else None,
                selected=[(r["id"], r["score"]) for r in inputs.get("rtl_references", [])],
            )
            for attempt in range(2):
                result = model.ask(
                    Generated,
                    prompt_for("Generated", target=block.name, retry=bool(attempt)),
                    context=inputs,
                    target=block.name,
                    repair_feedback=state.get("repair_feedback"),
                    dependency_interfaces={dep: headers[dep] for dep in block.dependencies},
                )
                clean = re.sub(r"//[^\n]*|/\*.*?\*/", "", result.rtl, flags=re.DOTALL)
                if re.findall(r"\bmodule\s+(\w+)", clean) == [block.name]:
                    break
                emit("retry_module", module=block.name, attempt=attempt)
            else:
                raise ValueError(f"Expected exactly one module named {block.name}")
            if result.unresolved:
                raise ValueError(f"Unresolved constraints for {block.name}: {result.unresolved}")
            headers[block.name] = clean.partition(";")[0] + ";"
            files[block.name] = result.rtl
            emit(
                "generate",
                module=block.name,
                ids=result.implemented_ids,
                assumptions=result.assumptions,
                unresolved=result.unresolved,
            )
        return {"files": files}

    def review(state):
        return {"review": audit_code(model, state["context"], state["files"], emit)}

    graph = StateGraph(AgentState)
    for name, node in [
        ("route", router),
        ("design", planner),
        ("build", build),
        ("generate", generate),
        ("review_code", review),
    ]:
        graph.add_node(name, node)
    graph.add_node("direct", direct)
    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        lambda state: state["mode"],
        {"direct": "direct", "planned": "design", "adaptive": "design", "hierarchical": "design"},
    )
    graph.add_edge("direct", "build")
    graph.add_edge("design", "build")
    graph.add_edge("build", "generate")
    graph.add_edge("generate", "review_code")
    graph.add_edge("review_code", END)
    return graph.compile()
