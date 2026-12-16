"""Trusted reference computations. State is local to a single test sequence."""

import re

from .verification_planner import Vectors


def select_reference(task, spec, inputs, outputs):
    timing = spec.ir.timing
    if (
        spec.timing == "sequential"
        and set(inputs) == {timing.reset.value, "en", "din"}
        and timing.reset.value not in ("en", "din")
        and timing.active_level.value
        and timing.reset_value.value == 0
        and inputs["en"] == 1
        and outputs == {"sum": inputs["din"]}
        and re.search(r"无符号饱和累加器|unsigned saturating accumulator", task, re.IGNORECASE)
        and re.search(r"en 为高|active.high enable", task, re.IGNORECASE)
        and str((1 << inputs["din"]) - 1) in task
        and not re.search(r"减法|取反|移位|流水线|subtract|shift|pipeline", task, re.IGNORECASE)
    ):
        return "saturating_accumulator"
    if spec.timing != "combinational" or len(inputs) != 1 or len(outputs) != 1:
        return "model"
    if re.search(
        r"禁止|不得|不要|取反|移位|再将|异或|加法|减法|\b(no sign|without|not |invert|shift|xor|add|subtract|then)\b",
        task,
        re.IGNORECASE,
    ):
        return "model"
    src, dst = next(iter(inputs.values())), next(iter(outputs.values()))
    signed = re.search(
        r"(?<![a-z])sign(?:ed)?[ -]exten|preserve the signed two.s complement|(?<!无)符号扩展",
        task,
        re.IGNORECASE,
    )
    zero = re.search(r"zero[ -]exten|零扩展|无符号扩展", task, re.IGNORECASE)
    if src >= dst or bool(signed) == bool(zero):
        return "model"
    return "sign_extension" if signed else "zero_extension"


def evaluate(kind, spec, vectors, inputs, outputs):
    if kind == "model":
        return vectors
    width = next(iter(outputs.values()))
    limit = (1 << width) - 1
    total = 0
    rows = []
    for row in vectors.rows:
        if len(row.inputs) != len(inputs):
            raise ValueError("Wrong number of input values")
        if kind == "saturating_accumulator":
            signals = dict(zip(inputs, row.inputs))
            timing = spec.ir.timing
            if signals[timing.reset.value] == int(timing.active_level.value == "high"):
                total = 0
            elif signals["en"]:
                total = min(limit, total + signals["din"])
            value = total
        elif kind in ("zero_extension", "sign_extension"):
            src = next(iter(inputs.values()))
            value = row.inputs[0]
            if kind == "sign_extension" and value & (1 << (src - 1)):
                value -= 1 << src
        else:
            raise ValueError("Unknown reference model")
        rows.append(row.model_copy(update={"expected": (value & limit,)}))
    return Vectors(rows=tuple(rows))
