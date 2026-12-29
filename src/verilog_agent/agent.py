import json
import os
import re
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from .eda import ToolError
from .failure import write_failure
from .generation import audit_code, workflow
from .models import Diagnostic, Patch, Spec
from .repair import Repairs, attribute, check_expectation
from .retrieval import rank
from .semantic_ir import Clarification
from .supervisor import Supervisor
from .verification import VerificationExecutor

EXAMPLES = Path(__file__).parent / "examples"


class Model(Protocol):
    def parse(self, task: str, emit) -> Spec: ...
    def generate(self, task: str, spec: Spec, hints: list[str]) -> str: ...
    def repair(
        self, task: str, spec: Spec, hints: list[str], source: str, diagnostic: Diagnostic
    ) -> Patch: ...


class Demo:
    """Deterministic stand-in for the model, restricted to the packaged example."""

    def parse(self, task, emit=None):
        return Spec(
            function="8 to 16 bit extension",
            ports="input x output y",
            widths="8 16",
            signedness="signed",
            timing="combinational",
            boundaries="preserve negative values",
        )

    def generate(self, task, spec, hints):
        return (EXAMPLES / "broken.v").read_text()

    def repair(self, task, spec, hints, source, diagnostic):
        if diagnostic.kind != "sign_extension":
            raise ValueError("demo only handles the packaged sign-extension failure")
        replacement = hints[0].split("Example: ")[-1] if hints else "$signed(x)"
        return Patch(old="{8'b0, x}", new=replacement)


def save(path: Path, data: dict):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def run(
    model: Model,
    task: str,
    top: str,
    tests: list[Path],
    root: Path,
    *,
    max_repairs=3,
    timeout=15.0,
    dynamic=True,
    seed: str | None = None,
    display=print,
    auto_tb=False,
):
    directory = root / uuid4().hex[:12]
    directory.mkdir(parents=True)
    current = 0
    timing_defaults = {}
    warnings = []
    executor = None

    def emit(event: str, **fields):
        if event == "timing_defaults":
            timing_defaults.update(fields["values"])
        if event in (
            "coverage_warning",
            "review_warning",
            "alignment_warning",
            "verification_unavailable",
        ):
            warnings.append({"stage": event, **fields})
        if event in ("timing_defaults", "clarification"):
            save(directory / f"{event}.json", fields)
        if event == "route":
            save(directory / "routing.json", fields)
            fields = {key: fields[key] for key in ("complexity", "score", "mode", "review_status")}
            fields["file"] = "routing.json"
        if event == "requirements":
            save(directory / "requirements.json", fields.pop("document"))
            fields["file"] = "requirements.json"
        record = {"round": current, "event": event, **fields}
        with (directory / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        display(record)

    repairs = Repairs(directory, emit)
    supervisor = None
    supervised = hasattr(model, "supervise") and os.getenv("VERILOG_AGENT_SUPERVISOR", "1") != "0"
    method = "seed" if seed is not None else "generate"
    source = None

    def finish(status: str, reason: str):
        best_round = repairs.save(status, reason)
        result = {
            "status": status,
            "reason": reason,
            "repairs": current,
            "directory": str(directory),
            "best_round": best_round,
        }
        if executor and executor.spec.lightweight:
            result["verification"] = {
                "level": (
                    "functional"
                    if status == "passed"
                    else "basic"
                    if status == "partial"
                    else "unverified"
                ),
                "reference": getattr(executor, "quality", {}).get(
                    "reference", "user_testbench" if executor.benches else None
                ),
                "warnings": warnings,
            }
        if status != "passed" and repairs.best and current >= max_repairs and current:
            write_failure(repairs, executor, status, reason, current, max_repairs)
            result["failure_report"] = "failure.md"
        if repairs.decisions:
            result["supervisor_decisions"] = len(repairs.decisions)
        if timing_defaults:
            result["timing_defaults"] = timing_defaults
        save(directory / "report.json", result)
        emit("finish", **result)
        return result

    def retrieve(error=None):
        if error and not dynamic:
            emit("diagnostic_only")
            return []
        result = rank(task, spec, error)
        selected = result["ranked"][:1] if error else result["ranked"][:2]
        emit("retrieve", selected=[entry["name"] for entry in selected], **result)
        return [entry["hint"] for entry in selected]

    def stage_source(source):
        folder = directory / f"round-{current}"
        folder.mkdir()
        (folder / "dut.v").write_text(source)
        return folder

    emit(
        "start",
        model=getattr(model, "model", type(model).__name__),
        top=top,
        dynamic=dynamic,
        max_repairs=max_repairs,
        timeout=timeout,
        seeded=seed is not None,
    )
    try:
        if not tests and not auto_tb:
            raise ValueError("a self-checking testbench is required")
        (directory / "spec.txt").write_text(task)
        spec = model.parse(task, emit)
        if spec.ir:
            save(directory / "semantic_ir.json", spec.artifact(task))
        emit("spec", **spec.model_dump(exclude={"ir", "requirements"}))
        executor = VerificationExecutor(directory, top, spec, tests, timeout, emit)
        hints = retrieve()
        state = None
        if seed is not None:
            source = seed
        elif hasattr(model, "ask"):
            state = workflow(model, emit).invoke(
                {"task": task, "top": top, "spec": spec, "hints": hints}
            )
            save(directory / "design_plan.json", state["plan"].model_dump())
            save(directory / "code_review.json", state["review"].model_dump())
            files = state["files"]
            generated = directory / "generated"
            generated.mkdir()
            for name, rtl in files.items():
                (generated / f"{name}.v").write_text(rtl)
            source = "\n".join(files.values())
        else:
            source = model.generate(task, spec, hints)
        if auto_tb:
            try:
                executor.prepare(model, task)
            except (ValueError, RuntimeError) as exc:
                if spec.lightweight:
                    executor.unavailable = str(exc)
                    emit("verification_unavailable", reason=str(exc))
                elif isinstance(exc, RuntimeError):
                    raise
                else:
                    failure = Diagnostic(stage="oracle", kind="verification", message=str(exc))
                    emit("diagnosis", origin=attribute(failure), **failure.model_dump())
                    repairs.record(current, "prepare_tests", source, failure, "stop")
                    if executor.model_based:
                        return finish("inconclusive", str(exc))
                    return finish("error", str(exc))
        while True:
            folder = stage_source(source)
            if method == "replan":
                save(folder / "design_plan.json", state["plan"].model_dump())
            repairs.seen.add(source)
            # Limit candidates to synthesizable RTL. Testbench output belongs to tb.
            if re.search(
                r"`|\$(?!(signed|unsigned|clog2|bits)\b)|\b(?:initial|final|bind|force)\b", source
            ):
                error = Diagnostic(
                    stage="unsupported", kind="unsupported", message="unsupported_rtl"
                )
                if not repairs.best:
                    repairs.record(current, method, source, error, "stop")
                    return finish("failed", "unsupported_rtl")
            else:
                error = executor.verify(folder)
            if not error and executor.unavailable:
                repairs.record(current, method, source, None, "basic_only")
                (directory / "candidate.v").write_text(source)
                return finish("partial", "functional_test_unavailable")
            review_warning = False
            if not error and (state or hasattr(model, "align")):
                review_input = {"task": task, "top": top, "decisions": spec.answers()}
                report = (
                    state["review"]
                    if state and method != "patch"
                    else audit_code(model, review_input, {"candidate": source}, emit)
                )
                save(folder / "code_review.json", report.model_dump())
                if report.errors and executor.model_based:
                    # A review alone cannot override passing simulations. Check coverage next.
                    review_warning = True
                    emit("review_warning", errors=report.errors, action="check_coverage")
                elif report.errors:
                    error = Diagnostic(
                        stage="code_review", kind="logic", message=" ".join(report.errors)
                    )
            # Only audit viable candidates. An interpretation dispute must never trigger a patch.
            alignment = None
            if not error and hasattr(model, "align"):
                try:
                    alignment = model.align(task, spec, source)
                except (ValueError, RuntimeError) as exc:
                    alignment = {"error": str(exc), "needs_review": []}
                for path in (folder, directory):
                    save(path / "requirement_alignment.json", alignment)
                emit(
                    "requirement_alignment",
                    needs_review=alignment["needs_review"],
                    error=alignment.get("error"),
                    advisory_error=alignment.get("advisory_error"),
                    file="requirement_alignment.json",
                )
                if spec.lightweight:
                    alignment = alignment.copy()
                    if "error" in alignment or alignment["needs_review"]:
                        emit(
                            "alignment_warning",
                            ids=alignment["needs_review"],
                            reason=alignment.get("error"),
                        )
                    alignment.setdefault("checks", [])
                    alignment["needs_review"] = [
                        row["id"]
                        for row in alignment["checks"]
                        if not row["advisory"] and row["status"] in ("missing", "contradicted")
                    ]
                if (not spec.lightweight and "error" in alignment) or alignment["needs_review"]:
                    reason = alignment.get("error", "requirement_dispute")
                    issue = Diagnostic(stage="alignment", kind="evidence", message=reason)
                    repairs.record(current, method, source, issue, "stop")
                    return finish("inconclusive", reason)
            if (
                not error
                and auto_tb
                and hasattr(executor, "plan")
                and not executor.check_coverage(model, task, source, folder, alignment)
            ):
                error = Diagnostic(stage="coverage", kind="evidence", message="coverage_gap")
            if not error:
                repairs.record(current, method, source, None, "passed")
                (directory / "verified.v").write_text(source)
                reason = (
                    "passed_with_review_warning"
                    if review_warning or warnings
                    else "all_checks_passed"
                )
                return finish("passed", reason)

            if error.stage != getattr(executor, "stage", None):
                error = check_expectation(task, spec, error)
            origin = attribute(error)
            emit("diagnosis", origin=origin, **error.model_dump())
            if origin == "oracle" and error.kind == "conflict":
                repairs.record(current, method, source, error, "stop")
                return finish("inconclusive", error.message)
            if origin in ("testbench", "coverage", "oracle"):
                repairs.record(current, method, source, error, "stop")
                return finish(
                    "failed", "coverage_gap" if origin == "coverage" else f"{origin}_error"
                )
            improved = repairs.evaluate(current, method, source, state, error, folder, executor)
            if current >= max_repairs:
                return finish("failed", "repair_limit")

            base = repairs.best
            base_hints = retrieve(base.error)
            while True:
                hints = base_hints.copy()
                if supervised:
                    if supervisor is None:
                        supervisor = Supervisor(task, spec, executor, repairs, dynamic)
                    method = supervisor.choose(model, max_repairs - current, hints)
                    if method == "verification_dispute":
                        return finish("inconclusive", method)
                    if method not in ("patch", "replan"):
                        return finish("failed", method)
                else:
                    method = repairs.choose(model, top, improved)
                feedback = repairs.feedback()
                emit(
                    "repair_decision",
                    action=method,
                    base_round=base.number,
                    remaining=max_repairs - current,
                )
                repairs.save("running", method)
                current += 1
                source, state, rejection = repairs.propose(
                    model, task, top, spec, hints, method, current, folder, feedback
                )
                if not rejection:
                    break
                emit("rollback", to_round=base.number, reason=rejection)
                if current >= max_repairs or not hasattr(model, "ask"):
                    return finish("failed", rejection)
                improved = False
    except Clarification as exc:
        return finish("need_clarification", str(exc))
    except ToolError as exc:
        failure = Diagnostic(stage="tool", kind="tool", message=str(exc))
        repairs.record(current, method, source, failure, "stop")
        return finish("tool_error", str(exc))
    except (ValueError, OSError, RuntimeError) as exc:
        if current and repairs.history and repairs.history[-1]["round"] < current:
            failure = Diagnostic(stage="model", kind="proposal", message=str(exc))
            repairs.record(current, method, None, failure, "stop")
        return finish("error", str(exc))
