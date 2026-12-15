import difflib
import json
import re
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from . import verification
from .eda import ToolError, check_interface, verify
from .generation import audit_code, workflow
from .models import Diagnostic, Patch, Spec
from .retrieval import rank
from .semantic_ir import Clarification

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

    def emit(event: str, **fields):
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

    def finish(status: str, reason: str):
        result = {
            "status": status,
            "reason": reason,
            "repairs": current,
            "directory": str(directory),
        }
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
        benches = []
        for index, test in enumerate(tests):
            filename = f"tb{index}.v"
            (directory / filename).write_bytes(test.read_bytes())
            benches.append(filename)
        spec = model.parse(task, emit)
        if spec.ir:
            save(directory / "semantic_ir.json", {"schema_version": "1.0", **spec.ir.model_dump()})
        emit("spec", **spec.model_dump(exclude={"ir", "requirements"}))
        if auto_tb:
            plan, vectors, bench = verification.prepare(model, task, spec, top, emit)
            save(directory / "verification_plan.json", plan.model_dump())
            save(directory / "vectors.json", vectors.model_dump())
            (directory / "auto_tb.v").write_text(bench)
            benches.append("auto_tb.v")
            stage = "smoke" if not tests else f"regression{len(tests)}"
            emit("testbench", vectors=len(vectors.rows), file="auto_tb.v", stage=stage)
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
        seen = set()
        while True:
            folder = stage_source(source)
            if source in seen:
                return finish("failed", "repeated_candidate")
            seen.add(source)
            # Limit candidates to synthesizable RTL. Testbench output belongs to tb.
            if re.search(
                r"`|\$(?!(signed|unsigned|clog2|bits)\b)|\b(?:initial|final|bind|force)\b", source
            ):
                return finish("failed", "unsupported_rtl")
            error = check_interface(folder, top, spec.ir, timeout, emit) if spec.ir else None
            if not error:
                error = verify(folder, top, benches, timeout, emit)
            if not error and state:
                report = (
                    state["review"]
                    if current == 0
                    else audit_code(model, state["context"], {"candidate": source}, emit)
                )
                save(folder / "code_review.json", report.model_dump())
                if report.errors:
                    error = Diagnostic(
                        stage="code_review", kind="logic", message=" ".join(report.errors)
                    )
            if not error and auto_tb:
                cases = verification.simulation_coverage(
                    plan, vectors, (folder / f"{stage}.log").read_text()
                )
                netlist = json.loads((folder / "netlist.json").read_text())
                evidence = verification.coverage(model, task, spec, source, cases, netlist, top)
                save(folder / "coverage.json", evidence)
                save(directory / "coverage.json", evidence)
                emit("coverage", total=evidence["total"], missing=evidence["missing"])
                if evidence["missing"]:
                    return finish("failed", "coverage_gap")
            if not error:
                (directory / "verified.v").write_text(source)
                return finish("passed", "all_checks_passed")
            emit("diagnosis", **error.model_dump())
            if current >= max_repairs:
                return finish("failed", "repair_limit")
            hints = retrieve(error)
            patch = model.repair(task, spec, hints, source, error)
            emit("patch", **patch.model_dump())
            try:
                revised = patch.apply(source)
            except ValueError:
                return finish("failed", "invalid_patch")
            diff = difflib.unified_diff(
                source.splitlines(True),
                revised.splitlines(True),
                fromfile="before.v",
                tofile="after.v",
            )
            (folder / "patch.diff").write_text("".join(diff))
            current += 1
            source = revised
    except Clarification as exc:
        return finish("need_clarification", str(exc))
    except ToolError as exc:
        return finish("tool_error", str(exc))
    except (ValueError, OSError, RuntimeError) as exc:
        return finish("error", str(exc))
