import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

from .models import Diagnostic


class ToolError(RuntimeError):
    """The toolchain could not provide a trustworthy verdict."""


def diagnose(stage: str, log: str) -> Diagnostic:
    match = re.search(
        r"MISMATCH signal=(\S+) cycle=(\d+) input=(\w+) expected=(\w+) actual=(\w+)", log
    )
    if match:
        name, cycle, value, expected, actual = match.groups()
        # Hexadecimal evidence for a sign bit lost when widening.
        extra = len(expected) - len(value)
        sign_loss = (
            extra > 0
            and value[0].lower() in "89abcdef"
            and expected.lower() == "f" * extra + value.lower()
            and actual.lower() != expected.lower()
            and not re.search("[xz]", actual, re.IGNORECASE)
        )
        return Diagnostic(
            stage=stage,
            kind="sign_extension" if sign_loss else "logic",
            message=match[0],
            signal=name,
            input_value=value,
            cycle=int(cycle),
            expected=expected,
            actual=actual,
            confidence=0.9 if sign_loss and actual.lower() == "0" * extra + value.lower() else 0.4,
        )
    patterns = {
        "width": r"width|expects \d+ bits",
        "interface": r"port|unknown module|unable to bind",
        "sign_extension": r"signed|sign extension",
        "clock_reset": r"clock|reset|posedge|negedge",
        "boundary": r"overflow|out of bounds|out of range",
        "state": r"state|latch",
    }
    kind = next(
        (name for name, pattern in patterns.items() if re.search(pattern, log, re.IGNORECASE)),
        "logic",
    )
    return Diagnostic(stage=stage, kind=kind, message=log[-1600:] or "No diagnostics")


def execute(command: list[str], folder: Path, stage: str, timeout: float, emit) -> str:
    log_path = folder / f"{stage}.log"
    start = time.monotonic()
    with log_path.open("wb") as output:
        try:
            process = subprocess.Popen(
                command,
                cwd=folder,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={"PATH": os.environ["PATH"]},
            )
        except OSError as exc:
            raise ToolError(f"{stage}: {exc}") from exc
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise ToolError(f"{stage}: timeout after {timeout}s") from None
    with log_path.open("rb") as stream:
        # Bound memory use for verbose synthesis logs. Keep the end with the verdict.
        stream.seek(max(0, log_path.stat().st_size - 1_048_576))
        log = stream.read().decode(errors="replace")
    missing_tool = "Unable to find" in log and "Unable to find the root module" not in log
    if code < 0 or code in (126, 127) or missing_tool or "ABC: execution failed" in log:
        raise ToolError(f"{stage}: execution error {code}, see {log_path}")
    passed = code == 0
    if command[0] == "vvp":
        passed = (
            passed
            and "TEST_PASS" in log.splitlines()
            and not re.search(r"MISMATCH|FATAL:|ERROR:|TEST_FAIL", log)
        )
    emit(
        "tool",
        stage=stage,
        status="pass" if passed else "fail",
        exit_code=code,
        elapsed_ms=round((time.monotonic() - start) * 1000),
        log=f"{folder.name}/{log_path.name}",
    )
    return "" if passed else (log or "Missing TEST_PASS marker")


def simulate(folder, bench, stage, timeout, emit):
    output = f"{stage}.vvp"
    compile_cmd = ["iverilog", "-g2012", "-s", "tb", "-o", output, "dut.v", f"../{bench}"]
    failure = execute(compile_cmd, folder, f"compile_{stage}", timeout, emit)
    if failure:
        return diagnose(f"compile_{stage}", failure)
    failure = execute(["vvp", "-n", output], folder, stage, timeout, emit)
    if failure:
        return diagnose(stage, failure)
    return None


def verify(folder: Path, top: str, benches: list[str], timeout: float, emit) -> Diagnostic | None:
    # No shell. The only user-controlled Yosys identifier is validated here.
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", top):
        raise ValueError("invalid top module")
    if not benches:
        failure = execute(
            ["iverilog", "-g2012", "-s", top, "-tnull", "dut.v"],
            folder,
            "compile_only",
            timeout,
            emit,
        )
        if failure:
            return diagnose("compile_only", failure)
    for index, bench in enumerate(benches):
        stage = "smoke" if index == 0 else f"regression{index}"
        error = simulate(folder, bench, stage, timeout, emit)
        if error:
            return error
    script = f"read_verilog -sv dut.v; synth -top {top}; check -assert; stat"
    failure = execute(["yosys", "-p", script], folder, "synthesis", timeout, emit)
    return diagnose("synthesis", failure) if failure else None


def check_interface(folder, top, ir, timeout, emit):
    """Compare elaborated port declarations with explicit IR facts before simulation."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", top):
        raise ValueError("invalid top module")
    script = (
        f"read_verilog -sv dut.v; hierarchy -check -top {top}; proc; "
        "check -assert; write_json netlist.json"
    )
    failure = execute(["yosys", "-q", "-p", script], folder, "static", timeout, emit)
    if failure:
        return diagnose("static", failure)
    modules = json.loads((folder / "netlist.json").read_text())["modules"]
    ports = modules[top]["ports"]
    errors = []
    for port in ir.ports:
        name = port.name.value
        if not name:
            continue
        if name not in ports:
            errors.append(f"missing port {name}")
            continue
        actual = ports[name]
        attributes = {
            "direction": actual["direction"],
            "width": len(actual["bits"]),
            "signedness": "signed" if actual.get("signed") else "unsigned",
        }
        for key, value in attributes.items():
            expected = getattr(port, key).value
            if expected is not None and value != expected:
                errors.append(f"{name}.{key}: expected {expected}, got {value}")
    if errors:
        return Diagnostic(stage="static", kind="interface", message="; ".join(errors))
    return None
