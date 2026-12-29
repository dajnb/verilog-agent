import json
from pathlib import Path
from typing import Annotated

import typer

from .agent import EXAMPLES, Demo, run
from .guidance import diagnosis, plan_issue
from .llm import LanguageModel

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)


def display(record):
    event = record["event"]
    if event == "retrieve":
        order = " > ".join(f"{r['name']}({r['score']})" for r in record["ranked"][:3])
        details = f"{order} weights={record['weights']}"
    elif event == "tool":
        details = f"{record['stage']} {record['status']}  {record['elapsed_ms']}ms"
    elif event == "patch":
        details = f"{record['old']!r} -> {record['new']!r}"
    elif event == "diagnosis":
        details = diagnosis(record)
    elif event in ("retry_plan", "verification_unavailable"):
        details = plan_issue(record["reason"])
    elif event == "finish":
        details = f"{record['status']}  {record['directory']}"
    else:
        details = " ".join(f"{k}={v}" for k, v in record.items() if k not in ("round", "event"))
    typer.echo(f"[{record['round']}] {event:16} {details}")


def launch(model, spec, top, tests, out, max_repairs, timeout, diagnostic_only, seed=None, auto_tb=False):
    result = run(
        model,
        spec.read_text(),
        top,
        tests,
        out,
        max_repairs=max_repairs,
        timeout=timeout,
        dynamic=not diagnostic_only,
        seed=seed,
        auto_tb=auto_tb,
        display=display,
    )
    typer.echo((Path(result["directory"]) / result["delivery_report"]).read_text())
    if result["status"] != "passed":
        raise typer.Exit(1)


@app.command()
def rag_init(offline: bool = False):
    """Verify or download BGE-M3 and initialize the local Qdrant collection."""
    from .dense_rag import initialize
    from .rtl_rag import index

    try:
        result = initialize(index()[0], offline=offline)
    except (RuntimeError, OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command()
def rag(
    query: str,
    limit: int = typer.Option(3, min=1, max=8),
    mode: str = typer.Option(
        "auto", envvar="VERILOG_AGENT_RAG_MODE", help="auto, sparse, dense, hybrid"
    ),
):
    """Preview offline retrieval without calling a generation API."""
    from .rtl_rag import search

    try:
        hits = search(query, limit=limit, mode=mode)
    except (RuntimeError, OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(hits, indent=2, ensure_ascii=False))


@app.command()
def demo(
    out: Path = Path("runs"),
    max_repairs: int = typer.Option(3, min=0),
    timeout: float = typer.Option(15.0, min=0.01),
    diagnostic_only: bool = False,
):
    """Reproduce a sign-extension bug with a deterministic model and real EDA."""
    launch(
        Demo(),
        EXAMPLES / "spec.txt",
        "extend8",
        [EXAMPLES / "smoke.v", EXAMPLES / "regression.v"],
        out,
        max_repairs,
        timeout,
        diagnostic_only,
    )


@app.command("run")
def live(
    timing_defaults: bool = typer.Option(True, "--timing-defaults/--strict-timing"),
    spec: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = EXAMPLES / "spec.txt",
    top: str = "extend8",
    requirements: Path | None = None,
    auto_tb: bool = typer.Option(False, "--auto-tb", help="Plan and generate self-checking tests."),
    tb: Annotated[list[Path] | None, typer.Option(exists=True, dir_okay=False)] = None,
    seed: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    out: Path = Path("runs"),
    max_repairs: int = typer.Option(3, min=0),
    timeout: float = typer.Option(15.0, min=0.01),
    diagnostic_only: bool = False,
):
    """Run a live LLM. Repeat --tb for regression suites. --seed starts with existing RTL."""
    if not auto_tb and not tb and (spec != EXAMPLES / "spec.txt" or top != "extend8"):
        raise typer.BadParameter("provide --tb or --auto-tb for a custom task")
    try:
        model = LanguageModel(
            json.loads(requirements.read_text()) if requirements else None,
            timing_defaults=timing_defaults,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"LLM: {model.model}")
    tests = tb or ([] if auto_tb else [EXAMPLES / "smoke.v", EXAMPLES / "regression.v"])
    launch(
        model,
        spec,
        top,
        tests,
        out,
        max_repairs,
        timeout,
        diagnostic_only,
        seed.read_text() if seed else None,
        auto_tb,
    )


@app.command()
def batch(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Validate and list tasks offline."
    ),
    timing_defaults: bool = typer.Option(True, "--timing-defaults/--strict-timing"),
    limit: int | None = typer.Option(None, min=1, help="Run only the first N tasks."),
    out: Path = Path("runs"),
    max_repairs: int = typer.Option(3, min=0),
    timeout: float = typer.Option(15.0, min=0.01),
):
    """Run JSONL tasks sequentially with automatic testbenches."""
    from .batch import load_tasks, run_batch

    try:
        tasks = load_tasks(path)[:limit]
        if dry_run:
            for task in tasks:
                typer.echo(f"#{task.index} {task.top}")
            typer.echo(f"{len(tasks)} tasks ready (offline)")
            return
        model = LanguageModel(timing_defaults=timing_defaults)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    counts = run_batch(
        tasks, model, out, max_repairs=max_repairs, timeout=timeout, echo=typer.echo
    )
    typer.echo(json.dumps(counts))
    if counts["passed"] != len(tasks):
        raise typer.Exit(1)


@app.command()
def replay(directory: Annotated[Path, typer.Argument()] = Path("runs")):
    """Read a single run directory or the latest completed run under a root."""
    path = directory / "events.jsonl"
    if not path.exists():
        reports = list(directory.glob("*/report.json"))
        if not reports:
            raise typer.BadParameter(f"no runs found in {directory}")
        path = max(reports, key=lambda p: p.stat().st_mtime_ns).with_name("events.jsonl")
    for line in path.read_text().splitlines():
        display(json.loads(line))
    delivery = path.with_name("delivery.md")
    if delivery.is_file():
        typer.echo(delivery.read_text())


@app.command()
def extract(
    task: Annotated[str | None, typer.Argument()] = None,
    source_only: bool = typer.Option(
        False, "--source-only", help="Preview run's V4 clauses offline."
    ),
    detailed: bool = typer.Option(False, "--detailed", help="Use legacy V3 decomposition."),
    resume: Path | None = None,
    answers: Path | None = None,
    out: Path = Path("runs"),
):
    """Extract compact Semantic IR, preview source clauses, or resume a detailed plan."""
    from uuid import uuid4

    from .agent import save
    from .semantic_ir.plan import plan, resolve

    if source_only and (resume or answers):
        raise typer.BadParameter("--source-only requires plain task text")
    if bool(task) == bool(resume):
        raise typer.BadParameter("Provide task text or --resume semantic_ir.json")
    directory = out / uuid4().hex[:12]
    directory.mkdir(parents=True)

    def emit(event, **data):
        record = {"event": event, "round": 0, **data}
        with (directory / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        if event in ("coverage", "source_review"):
            display(record)

    try:
        if source_only:
            from .semantic_ir.source import source_document

            path = directory / "requirements.json"
            save(path, source_document(task))
            typer.echo(str(path))
            return
        if not (detailed or resume or answers):
            from .models import Spec
            from .semantic_ir.compact import compact

            def ask(*args, **kwargs):
                return LanguageModel().ask(*args, **kwargs)

            ir, defaults = compact(task, ask, emit)
            spec = Spec.from_ir(ir).model_copy(
                update={"timing_defaults": defaults, "lightweight": True}
            )
            path = directory / "semantic_ir.json"
            save(path, spec.artifact(task))
            typer.echo(str(path))
            return
        if resume:
            document = json.loads(resume.read_text())
        else:
            document = plan(task, LanguageModel().ask, emit)
        values = {
            k: v["value"]
            for k, v in document.get("decisions", {}).items()
            if v["source"] == "answer"
        }
        if answers:
            supplied = json.loads(answers.read_text())
            if not isinstance(supplied, dict):
                raise ValueError("answers must be a JSON object")
            values.update(supplied)
        result = resolve(document, values)
        for message in result["blockers"]:
            typer.echo(message)
        for warning in result["warnings"]:
            typer.echo(f"warning {warning['path']} {warning['warning']}")
        for q in result["questions"]:
            key = q["key"]
            if key not in values:
                typer.echo(f"{key}  {q['question']} 默认 {result['decisions'][key]['value']}")
        path = directory / "semantic_ir.json"
        save(path, result)
        emit("resolved", decisions=result["decisions"])
        typer.echo(str(path))
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command()
def prompt(
    stage: Annotated[str | None, typer.Argument()] = None,
    mode: str = "planned",
    reference: str = "model",
    retry: bool = False,
):
    """List prompt stages or preview one system prompt without calling a model."""
    from .prompts import EXAMPLES, MODES, TASKS, VERSION, render

    if not stage:
        typer.echo(VERSION)
        for name in TASKS:
            typer.echo(f"{name}  {len(EXAMPLES[name])} examples")
        return
    if stage not in TASKS or mode not in MODES:
        raise typer.BadParameter("Unknown stage or design mode. Run 'verilog-agent prompt'.")
    typer.echo(render(stage, mode=mode, reference=reference, retry=retry))
