from typing import Literal

from pydantic import Field

from .semantic_ir.schema import Record, SemanticIR


class Spec(Record):
    function: str
    ports: str
    widths: str
    signedness: Literal["signed", "unsigned", "unknown", "ambiguous"]
    timing: str
    boundaries: str
    ir: SemanticIR | None = None
    lightweight: bool = Field(default=False, exclude=True)
    requirements: dict | None = None

    timing_defaults: dict[str, str] = Field(default_factory=dict)

    def timing_value(self, name):
        fact = getattr(self.ir.timing, name)
        if name in self.timing_defaults and fact.status == "unknown":
            return self.timing_defaults[name]
        return fact.value

    def timing_context(self):
        timing = self.ir.timing.model_dump()
        for name in self.timing_defaults:
            if timing[name]["status"] == "unknown":
                timing[name].update(status="default", value=self.timing_value(name))
        return timing

    def answers(self):
        return {
            key: choice
            for key, choice in (self.requirements or {}).get("decisions", {}).items()
            if choice.get("source") == "answer"
        }

    def artifact(self, task):
        if self.lightweight:
            return {"schema_version": "1.1", "raw_requirement": task, **self.interface()}
        return {"schema_version": "1.0", **self.ir.model_dump()}

    def interface(self):
        if self.ir and self.lightweight:
            return {
                "module": self.ir.module.value,
                "ports": [
                    {k: getattr(p, k).value for k in type(p).model_fields} for p in self.ir.ports
                ],
                "arithmetic": self.ir.arithmetic.value,
                "timing": {k: self.timing_value(k) for k in type(self.ir.timing).model_fields},
                "defaults": self.timing_defaults,
            }
        if self.ir:
            return self.ir.model_dump(include={"module", "ports", "arithmetic"}) | {
                "timing": self.timing_context()
            }
        return self.model_dump(include={"ports", "widths", "signedness", "timing"})

    @classmethod
    def from_ir(cls, ir: SemanticIR):
        return cls(
            function=ir.function.value or ir.function.status,
            ports=" ".join(p.name.value or p.name.status for p in ir.ports),
            widths=" ".join(str(p.width.value or p.width.status) for p in ir.ports),
            signedness=ir.arithmetic.value or ir.arithmetic.status,
            timing=ir.timing.kind.value or ir.timing.kind.status,
            boundaries=ir.boundaries.value or ir.boundaries.status,
            ir=ir,
        )


class Candidate(Record):
    rtl: str = Field(min_length=1)


class Patch(Record):
    old: str = Field(min_length=1)
    new: str

    def apply(self, source: str) -> str:
        if not self.old.strip() or source.count(self.old) != 1:
            raise ValueError("patch must match exactly one source fragment")
        return source.replace(self.old, self.new, 1)


class Diagnostic(Record):
    stage: str
    kind: str
    message: str
    signal: str | None = None
    input_value: str | None = None
    cycle: int | None = None
    expected: str | None = None
    actual: str | None = None
    confidence: float = 0.4
    history: list[dict] = Field(default_factory=list)


class Recovery(Record):
    action: Literal["patch", "retrieve", "replan", "review_test", "stop"]
    reason: str = Field(min_length=1, max_length=180)
    focus: str = Field(max_length=100)
