from collections import Counter
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError, field_validator

from .agent import run, save
from .failure import finalize


class Task(BaseModel, extra="forbid"):
    index: int = Field(strict=True, ge=0)
    top: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    spec: str

    @field_validator("spec")
    @classmethod
    def nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("empty spec")
        return value


def load_tasks(path: Path) -> list[Task]:
    tasks = []
    seen = set()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            task = Task.model_validate_json(line)
        except ValidationError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        if task.index in seen:
            raise ValueError(f"{path}:{number}: duplicate index {task.index}")
        seen.add(task.index)
        tasks.append(task)
    if not tasks:
        raise ValueError("empty batch")
    return tasks


def run_batch(tasks, model, out: Path, *, max_repairs, timeout, echo=print):
    root = out / f"batch-{uuid4().hex[:12]}"
    root.mkdir(parents=True)
    summary = root / "summary.json"
    echo(str(summary))
    results = []
    counts = Counter()
    for position, task in enumerate(tasks, 1):
        echo(f"[{position}/{len(tasks)}] #{task.index} {task.top}")
        try:
            result = run(
                model,
                task.spec,
                task.top,
                [],
                root,
                auto_tb=True,
                max_repairs=max_repairs,
                timeout=timeout,
                display=lambda event: None,
            )
        except Exception as exc:  # noqa: BLE001 - isolate per-task failures, allow Ctrl-C
            folder = root / f"error-{task.index}"
            folder.mkdir()
            result = {
                "status": "error",
                "reason": type(exc).__name__,
                "directory": str(folder),
                "repairs": 0,
                "best_round": None,
            }
            finalize(result, max_repairs)
            save(folder / "report.json", result)
        if result.get("delivery_report"):
            echo(f"  {result['grade']} · {result['directory']}/{result['delivery_report']}")
        results.append({"index": task.index, "top": task.top, **result})
        counts[result["status"]] += 1
        save(summary, {"total": len(tasks), "counts": counts, "results": results})
        echo(f"  {result['status']}  {result.get('directory', result.get('reason'))}")
    return counts
