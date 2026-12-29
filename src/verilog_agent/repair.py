"""Bounded repair decisions for one run. No persistent memory across tasks."""

import difflib
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .generation import workflow
from .models import Diagnostic
from .reference_model import select_reference, widen


def check_expectation(task, spec, error):
    """Cross-check a manual hex mismatch when a pure widening oracle is available."""
    if not spec.ir or spec.timing != "combinational" or not error.input_value:
        return error
    ports = spec.ir.ports
    if len(ports) != 2 or not all(p.width.value and 0 < p.width.value <= 256 for p in ports):
        return error
    inputs = {p.name.value: p.width.value for p in ports if p.direction.value == "input"}
    outputs = {p.name.value: p.width.value for p in ports if p.direction.value == "output"}
    if error.signal not in outputs or not error.expected:
        return error
    kind = select_reference(task, spec, inputs, outputs)
    if kind not in ("sign_extension", "zero_extension"):
        return error
    try:
        value, expected = int(error.input_value, 16), int(error.expected, 16)
    except ValueError:
        return error
    width = next(iter(inputs.values()))
    if value >= 1 << width:
        return error
    reference = widen(kind, value, width, outputs[error.signal])
    if reference != expected:
        return error.model_copy(
            update={"stage": "oracle", "message": f"{error.message} reference={reference:x}"}
        )
    return error


def attribute(error: Diagnostic):
    """Only propose RTL edits when the failure gives implementation evidence."""
    stage, message = error.stage, error.message
    if stage in ("tool", "oracle", "coverage", "testbench", "model", "alignment"):
        return stage
    if stage == "code_review":
        return "review"
    if stage.startswith("compile_"):
        first_file = re.search(r"(dut|auto_tb|tb\d+|startup\d+)\.v:\d+", message)
        if first_file and first_file[1] != "dut":
            return "testbench"
        if re.search(r"Unknown module type|not a port|port .* expects", message, re.IGNORECASE):
            return "interface"
        if "root module" in message.lower():
            return "testbench"
    if stage == "smoke" or stage.startswith("regression"):
        if error.expected is not None or re.search(r"MISMATCH|TEST_FAIL|FATAL:|ERROR:", message):
            return "rtl_behavior"
        return "testbench"
    return "interface" if error.kind == "interface" else "rtl_structure"


def progress(error, folder, executor):
    """Compare only fixed verification gates and consecutive witnessed automatic steps."""
    stage = error.stage
    if stage == "unsupported":
        return (-1, 0)
    if stage == "static":
        return (0, int((folder / "netlist.json").exists()))
    if stage in ("synthesis", "code_review", "coverage"):
        return (
            1 + 2 * len(executor.benches) + ("synthesis", "code_review", "coverage").index(stage),
            0,
        )
    match = re.fullmatch(r"(compile_)?(smoke|regression(\d+))", stage)
    if not match:
        return (-1, 0)
    gate = 1 + 2 * int(match[3] or 0) + int(not match[1])
    return gate, vector_prefix(folder, executor, stage)


def vector_prefix(folder, executor, stage):
    """Number of consecutive, ordered vector checks witnessed for this candidate."""
    prefix = 0
    if stage == getattr(executor, "stage", None):
        with (folder / f"{stage}.log").open(errors="replace") as log:
            for line in log:
                if not line.startswith("VECTOR_PASS "):
                    continue
                if (
                    prefix >= len(executor.vectors.rows)
                    or line.strip()
                    != f"VECTOR_PASS {prefix + 1} {executor.vectors.rows[prefix].case}"
                ):
                    break
                prefix += 1
    return prefix


def one_module(source, top):
    clean = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.findall(r"\bmodule\s+(\w+)", clean) == [top]


@dataclass
class Candidate:
    number: int
    source: str
    state: dict | None
    error: Diagnostic
    progress: tuple[int, int]


class Repairs:
    def __init__(self, directory: Path, emit):
        self.directory = directory
        self.emit = emit
        self.best = None
        self.history = []
        self.decisions = []
        self.seen = set()
        self.replanned = False
        self.pending_change = ""

    def save(self, status, reason):
        best_round = self.best.number if self.best else None
        if status in ("passed", "partial"):
            best_round = self.history[-1]["round"]
        data = {
            "status": status,
            "reason": reason,
            "best_round": best_round,
            "history": self.history,
            "supervisor": self.decisions,
        }
        (self.directory / "repair_history.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        )

        return best_round

    def record(self, number, method, source, error, outcome):
        entry = {
            "round": number,
            "method": method,
            "base_round": self.best.number if self.best else None,
            "sha256": hashlib.sha256(source.encode()).hexdigest() if source else None,
            "outcome": outcome,
        }
        if self.pending_change:
            entry["change"] = self.pending_change
            self.pending_change = ""
        if error:
            location = re.search(r"(?:dut|auto_tb|tb\d+)\.v:\d+", error.message)
            entry.update(
                origin=attribute(error),
                diagnostic=error.model_dump(),
                location=location[0] if location else None,
            )
        self.history.append(entry)
        return entry

    def evaluate(self, number, method, source, state, error, folder, executor):
        score = progress(error, folder, executor)
        improved = self.best is None or score > self.best.progress
        outcome = "baseline" if not self.best else "improved" if improved else "rollback"
        entry = self.record(number, method, source, error, outcome)
        entry["progress"] = score
        if improved:
            self.best = Candidate(number, source, state, error, score)
        else:
            self.emit(
                "rollback",
                to_round=self.best.number,
                reason="regression" if score < self.best.progress else "no_progress",
            )
        return improved

    def choose(self, model, top, improved):
        if (
            not improved
            and not self.replanned
            and hasattr(model, "ask")
            and one_module(self.best.source, top)
        ):
            self.replanned = True
            return "replan"
        return "patch"

    def feedback(self):
        # Supply the model with recent evidence, never the whole run log.
        recent = []
        for item in self.history[-3:]:
            diag = item.get("diagnostic", {})
            recent.append(
                {
                    "method": item["method"],
                    "outcome": item["outcome"],
                    "failure": diag.get("message", "")[:400],
                    "change": item.get("change", "")[:400],
                }
            )
        return {
            "base_round": self.best.number,
            "diagnostic": self.best.error.model_dump(),
            "attempts": recent,
        }

    def propose(self, model, task, top, spec, hints, method, current, folder, feedback):
        base = self.best
        rejection = None
        if method == "replan":
            if self.decisions:
                feedback["focus"] = self.decisions[-1]["focus"]
            state = workflow(model, self.emit).invoke(
                {
                    "task": task,
                    "top": top,
                    "spec": spec,
                    "hints": hints,
                    "repair_feedback": feedback,
                    "skip_rag": bool(self.decisions),
                }
            )
            source = state["files"][top]
        else:
            state = base.state
            diagnostic = base.error.model_copy(update={"history": feedback["attempts"]})
            patch = model.repair(task, spec, hints, base.source, diagnostic)
            self.emit("patch", **patch.model_dump())
            try:
                source = patch.apply(base.source)
            except ValueError:
                source = None
                rejection = "invalid_patch"
        if source in self.seen:
            rejection = "repeated_candidate"
        if not rejection:
            diff = difflib.unified_diff(
                base.source.splitlines(True),
                source.splitlines(True),
                fromfile=f"round-{base.number}/dut.v",
                tofile=f"round-{current}/dut.v",
            )
            change = "".join(diff)
            (folder / "patch.diff").write_text(change)
            self.pending_change = change[:1200]
            return source, state, None
        if method == "patch":
            self.pending_change = f"{patch.old[:200]} -> {patch.new[:200]}"
        self.record(current, method, source, None, rejection)
        return None, None, rejection
