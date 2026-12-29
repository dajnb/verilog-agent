"""A bounded decision loop over the existing best candidate and frozen tests."""

import json
import os

from .models import Recovery
from .repair import attribute, one_module
from .rtl_rag import search

MAX_DECISIONS = 5
MAX_RETRIEVALS = 2
MAX_INPUT_BYTES = 2000  # Variable JSON only. Fixed system prompt and schema are separate.


def repeated(history):
    """Compare the failure site, ignoring changed actual values and line numbers."""
    if len(history) < 2:
        return False
    previous, latest = history[-2:]
    if latest["outcome"] in ("invalid_patch", "repeated_candidate"):
        return True
    a, b = previous.get("diagnostic"), latest.get("diagnostic")
    if not a or not b or latest["outcome"] != "rollback":
        return False
    return all(
        a[k] == b[k] for k in ("stage", "kind", "signal", "cycle", "input_value", "expected")
    )


def clipped(value, size):
    return str(value).encode()[:size].decode(errors="ignore")


class Supervisor:
    def __init__(self, task, spec, executor, repairs, dynamic):
        self.task, self.spec = task, spec
        self.executor, self.repairs = executor, repairs
        self.dynamic = (
            dynamic
            and spec.timing != "combinational"
            and os.getenv("VERILOG_AGENT_RAG", "1") != "0"
        )
        self.steps = repairs.decisions
        self.emit = repairs.emit

    def snapshot(self, allowed, remaining, stalled):
        base = self.repairs.best
        error = base.error
        data = {
            "allowed": allowed,
            "base_round": base.number,
            "remaining_edits": remaining,
            "decisions_left": MAX_DECISIONS - len(self.steps),
            "repeated_failure": stalled,
            "stage": error.stage,
            "kind": error.kind,
            "cycle": error.cycle,
            "signal": clipped(error.signal or "", 64),
            "history": [
                [r["round"], r["method"], r["outcome"], r.get("origin")]
                for r in self.repairs.history[-3:]
            ],
            "actions": [[s["action"], s.get("result")] for s in self.steps],
        }
        # Always keep action constraints, budgets and outcome history intact.
        if self.executor.corroborated:
            data["reference_evidence"] = (
                "Two blind rules agree on all vectors; same provider, not proof"
            )
        for key, value, size in (
            ("failure", error.message, 280),
            ("task_excerpt", self.task, 420),
            ("function", self.spec.function, 120),
            ("answers", self.spec.answers(), 150),
            ("last_change", self.repairs.history[-1].get("change", ""), 180),
            (
                "latest_failure",
                self.repairs.history[-1].get("diagnostic", {}).get("message", ""),
                150,
            ),
            ("previous_focus", self.steps[-1]["focus"] if self.steps else "", 100),
        ):
            if value:
                data[key] = clipped(value, size)
                if len(json.dumps(data, ensure_ascii=False).encode()) > MAX_INPUT_BYTES:
                    del data[key]
        return data

    def choose(self, model, remaining, hints):
        """Read-only actions return to the supervisor. Only edits consume a repair round."""
        base = self.repairs.best
        stalled = repeated(self.repairs.history)
        retrieved = None
        while len(self.steps) < MAX_DECISIONS:
            allowed = []
            if not stalled or retrieved:
                allowed.append("patch")
            if (
                hasattr(model, "ask")
                and not self.repairs.replanned
                and one_module(base.source, self.executor.top)
            ):
                allowed.append("replan")
            actions = [s["action"] for s in self.steps]
            if len(self.steps) + 1 < MAX_DECISIONS:
                if (
                    self.dynamic
                    and actions.count("retrieve") < MAX_RETRIEVALS
                    and retrieved is None
                ):
                    allowed.append("retrieve")
                if attribute(base.error) == "rtl_behavior" and "review_test" not in actions:
                    allowed.append("review_test")
            if not allowed:
                return "no_safe_action"
            allowed.append("stop")
            snapshot = self.snapshot(allowed, remaining, stalled)
            fallback = None
            try:
                choice = Recovery.model_validate(model.supervise(**snapshot))
                if choice.action not in allowed or not choice.reason.strip():
                    raise ValueError("disallowed decision")
            except (RuntimeError, ValueError) as exc:
                fallback = type(exc).__name__
                safe = next((a for a in allowed if a in ("patch", "replan")), "stop")
                if self.executor.corroborated:
                    safe = "stop"
                choice = Recovery(action=safe, reason="invalid_decision_fallback", focus="")
            step = {
                "index": len(self.steps) + 1,
                "base_round": base.number,
                "remaining_edits": remaining,
                "input_bytes": len(json.dumps(snapshot, ensure_ascii=False).encode()),
                "allowed": allowed,
                "repeated_failure": stalled,
                "fallback": fallback,
                **choice.model_dump(),
            }
            self.steps.append(step)
            self.emit("supervisor_decision", **step)
            if choice.action == "stop":
                return "supervisor_stop"
            if choice.action == "retrieve":
                retrieved = self.retrieve(base.error, choice.focus)
                hints.extend(retrieved.values())
                step["result"] = list(retrieved)
            elif choice.action == "review_test":
                result = self.executor.review_failure(self.task, base)
                step["result"] = result
                self.emit("review_test", base_round=base.number, result=result)
                if result != "reproduced":
                    return "verification_dispute"
            else:
                if choice.action == "replan":
                    self.repairs.replanned = True
                if choice.focus:
                    hints.append(f"Repair focus: {choice.focus}")
                return choice.action
        return "supervisor_limit"

    def retrieve(self, error, focus):
        query = f"{self.task}\n{error.kind} {error.signal or ''} {focus}"
        if self.spec.answers():
            query += "\n" + json.dumps(self.spec.answers(), ensure_ascii=False)
        hits = search(query, self.spec, limit=2)
        refs = {}
        for hit in hits:
            reference = f"{hit['id']} (example only)\n{hit['rtl']}"
            if len(reference.encode()) <= 3000:
                refs[hit["id"]] = reference
        self.emit(
            "repair_rag",
            query=query,
            backend=hits[0]["backend"] if hits else None,
            selected=[(h["id"], h["score"]) for h in hits],
            injected=len(refs),
        )
        return refs
