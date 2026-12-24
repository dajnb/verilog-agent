import json

import pytest
from pydantic import ValidationError

from verilog_agent.semantic_ir import Clarification, apply_edits, extract
from verilog_agent.semantic_ir.schema import (
    Corrections,
    Fact,
    SemanticIR,
    Timing,
    source_quote,
)
from verilog_agent.semantic_ir.validator import validate

TASK = "module foo(output signed [7:0] y); combinational constant"
UNKNOWN = {"value": None, "status": "unknown", "evidence": None}


def test_markdown_evidence_must_still_match_operators_and_words():
    text = "The flag `valid` follows `~pending` on a rising edge."
    quote = source_quote(text, "flag valid follows ~pending on")
    assert quote == "flag `valid` follows `~pending` on"
    assert source_quote(text, "flag valid follows pending on") not in text
    assert source_quote(text, "flag valid follows ~pending on a falling edge") not in text
    macros = "use `LEFT | `RIGHT as mask"
    assert source_quote(macros, "use LEFT | RIGHT as mask") not in macros


def explicit(value):
    return {"value": value, "status": "explicit", "evidence": TASK}


def sample(width=8):
    timing = dict.fromkeys(Timing.model_fields, UNKNOWN)
    timing["kind"] = explicit("combinational")
    return SemanticIR.model_validate_json(
        json.dumps(
            {
                "module": explicit("foo"),
                "function": explicit("constant"),
                "ports": [
                    {
                        "name": explicit("y"),
                        "direction": explicit("output"),
                        "width": explicit(width),
                        "signedness": explicit("signed"),
                    }
                ],
                "arithmetic": UNKNOWN,
                "timing": timing,
                "behavior": UNKNOWN,
                "boundaries": UNKNOWN,
            }
        )
    )


def patch(path):
    return Corrections.model_validate_json(
        json.dumps({"edits": [{"path": path, "replacement": explicit(8)}]})
    )


def test_three_states():
    assert Fact[int](**UNKNOWN).value is None
    with pytest.raises(ValidationError):
        Fact[int](status="unknown", value=8, evidence=None)
    with pytest.raises(ValidationError):
        Fact[int](status="explicit", value=8, evidence=None)
    ambiguous = Fact[str](status="ambiguous", value=None, evidence=TASK)
    ir = sample().model_copy(update={"boundaries": ambiguous})
    with pytest.raises(Clarification):
        extract(TASK, lambda *a, **k: ir, lambda *a, **k: None)


def test_local_correction_and_immutable_input():
    original = sample(16)
    responses = iter([original, patch("/ports/0/width")])
    result = extract(TASK, lambda *a, **k: next(responses), lambda *a, **k: None)
    assert result == sample()
    assert original.ports[0].width.value == 16
    with pytest.raises(ValueError, match="Unexpected"):
        apply_edits(original, validate(original, TASK), patch("/timing/latency_cycles"))


def test_invalid_edits_stop_at_budget():
    responses = iter([sample(16), Corrections(edits=()), Corrections(edits=())])
    with pytest.raises(ValueError, match="two retries"):
        extract(TASK, lambda *a, **k: next(responses), lambda *a, **k: None)


def test_signal_and_timing_rules():
    data = sample().model_dump(mode="json")
    data["ports"][0]["signedness"] = explicit("unsigned")
    data["timing"]["clock"] = explicit("missing")
    data["timing"]["latency_cycles"] = explicit(-1)
    data["timing"]["reset_value"] = explicit(300)
    ir = SemanticIR.model_validate_json(json.dumps(data))
    rules = {i.rule for i in validate(ir, TASK)}
    assert {"DECL_SIGN", "REFERENCE", "LATENCY", "RESET_RANGE"} <= rules


def test_ansi_header_takes_precedence_over_port_mentions_in_prose():
    task = "The output y is the result.\n" + TASK
    assert not validate(sample(), task)
    assert [i.rule for i in validate(sample(16), task)] == ["DECL_WIDTH"]


def test_evidence_only_edit_preserves_width():
    data = sample().model_dump(mode="json")
    data["ports"][0]["width"]["evidence"] = "invented"
    ir = SemanticIR.model_validate_json(json.dumps(data))
    response = Corrections.model_validate_json(
        json.dumps({"edits": [{"path": "/ports/0/width/evidence", "replacement": explicit(16)}]})
    )
    assert apply_edits(ir, validate(ir, TASK), response) == sample()


def test_unsigned_default_is_not_explicit():
    data = sample().model_dump(mode="json")
    task = TASK.replace("signed ", "")
    data = json.loads(json.dumps(data).replace(TASK, task))
    data["ports"][0]["signedness"]["value"] = "unsigned"
    ir = SemanticIR.model_validate_json(json.dumps(data))
    assert [i.rule for i in validate(ir, task)] == ["DECL_SIGN"]


def test_wrapped_evidence_is_restored_without_accepting_edits_to_text():
    task = TASK.replace("combinational constant", "combinational\n  constant")
    ir = extract(task, lambda *a, **kw: sample(), lambda *a, **kw: None)
    assert ir.function.evidence == task
    assert not validate(ir, task)
    assert any(i.rule == "EVIDENCE" for i in validate(ir, task.replace("constant", "adder")))
