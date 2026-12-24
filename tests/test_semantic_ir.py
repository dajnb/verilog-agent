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


def clocked_ir(reset="clear", **fields):
    task = f"module foo(input tick, input {reset}, output reg q); sequential toggle"
    data = sample().model_dump(mode="json")
    data["function"] = explicit("toggle")
    data["ports"] = [
        {
            "name": explicit(name),
            "direction": explicit(direction),
            "width": explicit(1),
            "signedness": UNKNOWN,
        }
        for name, direction in (("tick", "input"), (reset, "input"), ("q", "output"))
    ]
    data["timing"].update(
        kind=explicit("sequential"), clock=explicit("tick"), reset=explicit(reset), **fields
    )
    return task, SemanticIR.model_validate_json(json.dumps(data).replace(TASK, task))


@pytest.mark.parametrize(
    ("reset", "level"), [("clear", "high"), ("clear_n", "low"), ("rstn", "low")]
)
def test_defaults_preserve_evidence_and_effective_interface(reset, level):
    from verilog_agent.llm import LanguageModel
    from verilog_agent.rtl_rag import constraints
    from verilog_agent.verification import interface

    task, ir = clocked_ir(reset)

    class Offline:
        parse = LanguageModel.parse
        requirements = None
        timing_defaults = True

        def ask(self, schema, *args, **kwargs):
            assert schema is SemanticIR
            return ir

    events = {}
    spec = Offline().parse(task, lambda key, **kw: events.update({key: kw}))
    expected = {"edge": "posedge", "active_level": level, "reset_type": "synchronous"}
    assert spec.ir == ir and spec.timing_defaults == expected
    assert events["timing_defaults"] == {"source": "default", "values": expected}
    assert spec.answers() == {}
    assert interface(spec, "foo") == ({reset: 1}, {"q": 1}, "tick")
    assert constraints(task, spec) == expected
    for key, value in expected.items():
        assert getattr(spec.ir.timing, key).status == "unknown"
        assert spec.interface()["timing"][key] == {
            "status": "default",
            "value": value,
            "evidence": None,
        }


@pytest.mark.parametrize("extra", ["falling edge", "异步复位", "active low", "dual clock"])
def test_contrary_evidence_or_multiple_clocks_require_clarification(extra):
    from verilog_agent.semantic_ir import resolve

    task, ir = clocked_ir()
    with pytest.raises(Clarification):
        resolve(task + " " + extra, lambda *a, **kw: ir, lambda *a, **kw: None, allow_defaults=True)


def test_defaults_never_replace_explicit_or_ambiguous_fields():
    from verilog_agent.semantic_ir import resolve

    task, ir = clocked_ir(edge=explicit("negedge"), active_level=explicit("low"))
    events = {}
    emit = lambda key, **kw: events.update({key: kw})
    with pytest.raises(Clarification, match="reset_type"):
        extract(task, lambda *a, **kw: ir, emit)
    assert events["clarification"]["suggested"] == {"reset_type": "synchronous"}
    _, chosen = resolve(task, lambda *a, **kw: ir, emit, allow_defaults=True)
    assert chosen == {"reset_type": "synchronous"}
    task, ir = clocked_ir(edge={"value": None, "status": "ambiguous", "evidence": "tick"})
    with pytest.raises(Clarification, match="edge"):
        resolve(task, lambda *a, **kw: ir, emit, allow_defaults=True)
