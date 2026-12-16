import re
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, model_validator

T = TypeVar("T")
Sign = Literal["signed", "unsigned"]


def source_quote(text: str, quote: str) -> str:
    """Recover exact source spans across whitespace or Markdown inline code delimiters."""
    if quote in text or not quote.strip():
        return quote
    pattern = r"\s+".join(re.escape(token) for token in quote.split())
    match = re.search(pattern, text)
    if match:
        return match[0]
    if "`" in text and "`" not in quote:
        # Map back to the original text. Never drop operators, negations or Verilog macros.
        delimiters = {
            i
            for span in re.finditer(r"(?<!`)`[^`\n]+`(?![`a-zA-Z0-9_$])", text)
            for i in (span.start(), span.end() - 1)
        }
        offsets = [i for i in range(len(text)) if i not in delimiters]
        match = re.search(pattern, "".join(text[i] for i in offsets))
        if match:
            return text[offsets[match.start()] : offsets[match.end() - 1] + 1]
    return quote


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Fact(Record, Generic[T]):
    value: T | None
    status: Literal["explicit", "unknown", "ambiguous"]
    evidence: str | None

    @model_validator(mode="after")
    def consistent(self):
        if (self.status == "explicit") != (self.value is not None):
            raise ValueError("Only explicit constraints have a value")
        if self.status == "unknown":
            if self.evidence is not None:
                raise ValueError("Unknown constraints have no evidence")
        elif not self.evidence or not self.evidence.strip():
            raise ValueError("Quote the original requirement")
        if isinstance(self.value, str) and not self.value.strip():
            raise ValueError("Empty value")
        return self


class Port(Record):
    name: Fact[str]
    direction: Fact[Literal["input", "output", "inout"]]
    width: Fact[int]
    signedness: Fact[Sign]


class Timing(Record):
    kind: Fact[Literal["combinational", "sequential"]]
    clock: Fact[str]
    edge: Fact[Literal["posedge", "negedge"]]
    reset: Fact[str]
    reset_type: Fact[Literal["synchronous", "asynchronous"]]
    active_level: Fact[Literal["high", "low"]]
    reset_value: Fact[int]
    latency_cycles: Fact[int]


class SemanticIR(Record):
    module: Fact[str]
    function: Fact[str]
    ports: tuple[Port, ...]
    arithmetic: Fact[Sign]
    timing: Timing
    behavior: Fact[str]
    boundaries: Fact[str]


class Edit(Record):
    path: str
    replacement: Fact[str | int]


class Corrections(Record):
    edits: tuple[Edit, ...]
