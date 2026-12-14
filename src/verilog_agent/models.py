from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Spec(Record):
    function: str
    ports: str
    widths: str
    signedness: Literal["signed", "unsigned", "unknown", "ambiguous"]
    timing: str
    boundaries: str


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
    cycle: int | None = None
    expected: str | None = None
    actual: str | None = None
    confidence: float = 0.4
