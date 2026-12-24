"""Trusted reference computations. State is local to a single test sequence."""

import re

from .verification_planner import Vectors


def select_reference(task, spec, inputs, outputs):
    timing = spec.ir.timing
    if (
        spec.timing == "sequential"
        and set(inputs) == {timing.reset.value, "en", "din"}
        and timing.reset.value not in ("en", "din")
        and spec.timing_value("active_level")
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


def widen(kind, value, src, dst):
    if kind == "sign_extension" and value & (1 << (src - 1)):
        value -= 1 << src
    return value % (1 << dst)


def evaluate(kind, spec, vectors, inputs, outputs):
    if kind == "model":
        raise ValueError("Model-derived expectations require two executable rules")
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
            if signals[timing.reset.value] == int(spec.timing_value("active_level") == "high"):
                total = 0
            elif signals["en"]:
                total = min(limit, total + signals["din"])
            value = total
        elif kind in ("zero_extension", "sign_extension"):
            src = next(iter(inputs.values()))
            value = widen(kind, row.inputs[0], src, width)
        else:
            raise ValueError("Unknown reference model")
        rows.append(row.model_copy(update={"expected": (value & limit,)}))
    return Vectors(rows=tuple(rows))


def probes(kind, spec, inputs):
    """Each sequence can establish its own preconditions from any initial state."""
    if kind == "model":
        return {}
    if kind != "saturating_accumulator":
        sign = 1 << (next(iter(inputs.values())) - 1)
        return {
            "zero": [(0,)],
            "below_msb": [(sign - 1,)],
            "msb_only": [(sign,)],
            "all_ones": [(2 * sign - 1,)],
        }

    timing = spec.ir.timing
    active = int(spec.timing_value("active_level") == "high")
    limit = (1 << inputs["din"]) - 1

    def drive(en, data, reset=False):
        signals = {timing.reset.value: active if reset else 1 - active, "en": en, "din": data}
        return tuple(signals[name] for name in inputs)

    clear = drive(1, limit, True)
    add = drive(1, 1)
    full = drive(1, limit)
    hold = drive(0, 1)
    tests = {
        "reset": [clear],
        "hold_zero": [clear, hold],
        "first_add": [clear, add],
        "saturated_add": [clear, full, add],
        "saturated_hold": [clear, full, hold],
        "reset_nonzero": [clear, add, clear],
        "recovery": [clear, full, clear, add],
    }
    if limit > 1:
        tests.update(
            exact_limit=[clear, drive(1, limit - 1), add],
            overflow_by_one=[clear, drive(1, limit - 1), drive(1, 2)],
            overflow=[clear, drive(1, limit - 1), full],
            hold_nonzero=[clear, add, hold],
        )
    if limit > 3:
        tests["accumulate"] = [clear, add, add]
    return tests


def observed(kind, spec, inputs, vectors):
    """Return the conditions actually exercised on each edge, independent of case IDs."""
    if kind != "saturating_accumulator":
        patterns = probes(kind, spec, inputs)
        return [
            {key for key, seq in patterns.items() if row.inputs == seq[0]} for row in vectors.rows
        ]

    timing = spec.ir.timing
    active = int(spec.timing_value("active_level") == "high")
    limit = (1 << inputs["din"]) - 1
    prev = None
    recovered = False
    hits = []
    for row in vectors.rows:
        signals = dict(zip(inputs, row.inputs))
        data = signals["din"]
        tags = set()
        if signals[timing.reset.value] == active:
            tags.add("reset")
            if prev:
                tags.add("reset_nonzero")
            recovered = recovered or prev == limit
        elif not signals["en"]:
            if data:
                tags.add(
                    "hold_zero"
                    if not prev
                    else "saturated_hold"
                    if prev == limit
                    else "hold_nonzero"
                )
        elif data:
            if prev is None:
                raise ValueError("Assert reset before accumulation")
            if prev == 0:
                tags.add("first_add")
                if recovered and (data < limit or limit == 1):
                    tags.add("recovery")
            elif prev == limit:
                tags.add("saturated_add")
            elif prev + data == limit:
                tags.add("exact_limit")
            elif prev + data > limit:
                tags.add("overflow")
                if prev + data == limit + 1:
                    tags.add("overflow_by_one")
            else:
                tags.add("accumulate")
            recovered = False
        hits.append(tags)
        prev = row.expected[0]
    return hits
