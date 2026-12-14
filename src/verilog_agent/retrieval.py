"""Task-independent in-memory hints. No index or experience store."""

import re
from dataclasses import dataclass

from rank_bm25 import BM25Plus

from .models import Diagnostic, Spec


@dataclass(frozen=True)
class Hint:
    name: str
    description: str
    interface: str
    dtype: str
    timing: str
    verified: bool = False


HINTS = (
    Hint(
        "widen",
        "Combinational 8 to 16 bit extension. Check output width and bit order.",
        "x y",
        "unknown",
        "combinational",
    ),
    Hint(
        "sign",
        "sign_extension signed: replicate the sign bit. Example: {{8{x[7]}}, x}",
        "x y",
        "signed",
        "combinational",
        verified=True,  # Exhaustive extend8 regression in tests/test_agent.py.
    ),
    Hint("zero", "unsigned zero extension: pad with zeroes", "x y", "unsigned", "combinational"),
    Hint(
        "register",
        "clock reset state: check edge, polarity and next state",
        "clk rst",
        "unknown",
        "sequential",
    ),
    Hint(
        "ports",
        "interface port connection: compare exact port names and directions",
        "",
        "unknown",
        "unknown",
    ),
)


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", text.lower())


def rank(task: str, spec: Spec, error: Diagnostic | None = None) -> dict:
    query = f"{task} {spec.function} {spec.widths} {spec.signedness}"
    weights = {"function": 5, "interface": 1, "dtype": 0.5, "timing": 1, "validation": 1}
    if error:
        query += f" {error.kind} {error.signal or ''}"
        focus = {
            "sign_extension": "dtype",
            "width": "dtype",
            "interface": "interface",
            "clock_reset": "timing",
            "state": "timing",
        }.get(error.kind, "function")
        weights[focus] = round(weights[focus] + 6 * error.confidence, 3)

    corpus = [tokens(hint.description.split("Example:")[0]) for hint in HINTS]
    scores = BM25Plus(corpus).get_scores(tokens(query))
    span = max(scores) - min(scores)
    ports = set(tokens(spec.ports))
    ranked = []
    for hint, score in zip(HINTS, scores):
        parts = {
            "function": round(float((score - min(scores)) / span), 4) if span else 0,
            "interface": float(bool(hint.interface) and set(hint.interface.split()) <= ports),
            "dtype": float(spec.signedness == hint.dtype and hint.dtype != "unknown"),
            "timing": float(hint.timing in tokens(spec.timing) and hint.timing != "unknown"),
            "validation": float(hint.verified),
        }
        total = sum(weights[key] * value for key, value in parts.items())
        ranked.append(
            {"name": hint.name, "hint": hint.description, "score": round(total, 3), "parts": parts}
        )
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return {"query": query, "weights": weights, "ranked": ranked}
