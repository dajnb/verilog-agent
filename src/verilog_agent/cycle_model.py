"""Bounded, declarative combinational and clocked reference models. No execution of generated code."""

import ast
import keyword
import operator
import re

from pydantic import Field

from .semantic_ir.schema import Record


class Register(Record):
    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z_0-9]*$")
    width: int = Field(ge=1, le=256)
    update: str = Field(min_length=1, max_length=512)


class Observation(Record):
    name: str
    expression: str = Field(min_length=1, max_length=512)


class Logic(Record):
    outputs: tuple[Observation, ...] = Field(min_length=1, max_length=64)


class Equations(Logic):
    registers: tuple[Register, ...] = Field(min_length=1, max_length=32)


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.Gt: operator.gt,
    ast.LtE: operator.le,
    ast.GtE: operator.ge,
}
_UNARY = {ast.Invert: operator.invert, ast.USub: operator.neg, ast.Not: operator.not_}


def _literal(match):
    bits, base, digits = match.groups()
    width = int(bits)
    if not 1 <= width <= 256:
        raise ValueError("Literal width must be in 1..256")
    return str(int(digits, {"h": 16, "b": 2, "d": 10, "o": 8}[base.lower()]) % (1 << width))


def _parse(text, names):
    text = re.sub(r"\b(\d+)'([hHbBdDoO])([\da-fA-F_]+)\b", _literal, text)
    # Legal RTL identifiers (e.g. "in") can be reserved in the expression parser.
    # Alias only declared names, then restore them before the normal allowlist check.
    aliases = {}
    for name in names:
        if keyword.iskeyword(name) and re.search(rf"\b{name}\b", text):
            alias = f"__rtl_{name}"
            while alias in names or alias in text:
                alias += "_"
            aliases[alias] = name
            text = re.sub(rf"\b{name}\b", alias, text)
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f"Invalid cycle expression: {text}") from exc
    if sum(1 for _ in ast.walk(tree)) > 128:
        raise ValueError("Cycle expression too complex")

    def check(node):
        if isinstance(node, ast.Name):
            node.id = aliases.get(node.id, node.id)
            if node.id in names:
                return
        if (
            isinstance(node, ast.Constant)
            and type(node.value) is int
            and node.value.bit_length() <= 256
        ):
            return
        if isinstance(node, ast.IfExp):
            check(node.test)
            check(node.body)
            check(node.orelse)
        elif isinstance(node, ast.BoolOp):
            for item in node.values:
                check(item)
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            check(node.left)
            check(node.right)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _BINARY:
            check(node.left)
            check(node.comparators[0])
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            check(node.operand)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"signed", "popcount"}
            and len(node.args) == 2
            and not node.keywords
            and isinstance(node.args[1], ast.Constant)
            and type(node.args[1].value) is int
            and 1 <= node.args[1].value <= 256
        ):
            check(node.args[0])
        else:
            raise ValueError(f"Unsupported expression or unknown signal: {text}")

    check(tree)
    return tree


def _value(node, env):
    # None is uninitialized, never silently converted to zero.
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.IfExp):
        test = _value(node.test, env)
        if test is None:
            return None
        return _value(node.body if test else node.orelse, env)
    if isinstance(node, ast.BoolOp):
        for item in node.values:
            value = _value(item, env)
            if value is None or bool(value) == isinstance(node.op, ast.Or):
                return value
        return value
    if isinstance(node, ast.Call):
        value = _value(node.args[0], env)
        if value is None:
            return None
        width = node.args[1].value
        if node.func.id == "popcount":
            return (value & ((1 << width) - 1)).bit_count()
        sign = 1 << (width - 1)
        return (value + sign) % (2 * sign) - sign
    if isinstance(node, ast.UnaryOp):
        value = _value(node.operand, env)
        return None if value is None else int(_UNARY[type(node.op)](value))
    op, rhs = (
        (node.ops[0], node.comparators[0])
        if isinstance(node, ast.Compare)
        else (node.op, node.right)
    )
    left, right = _value(node.left, env), _value(rhs, env)
    if isinstance(op, ast.BitAnd) and 0 in (left, right):
        return 0
    if left is None or right is None:
        return None
    if isinstance(op, (ast.LShift, ast.RShift)) and not 0 <= right <= 256:
        raise ValueError("Invalid shift count")
    result = int(_BINARY[type(op)](left, right))
    if result.bit_length() > 512:
        raise ValueError("Intermediate result exceeds 512 bits")
    return result


class ExpressionError(ValueError):
    """The exact leaf that failed the existing expression allowlist."""

    def __init__(self, path, reason):
        self.path = path
        super().__init__(str(reason))


class Machine:
    def __init__(self, equations, inputs, outputs):
        self.inputs = inputs
        registers = equations.registers if isinstance(equations, Equations) else ()
        regs = {r.name for r in registers}
        if len(regs) != len(registers) or regs.intersection(inputs):
            raise ValueError("Register name collision")
        if {o.name for o in equations.outputs} != set(outputs) or len(equations.outputs) != len(
            outputs
        ):
            raise ValueError("Map every output exactly once")
        names = regs.union(inputs)

        def parse(text, path):
            try:
                return _parse(text, names)
            except ValueError as exc:
                raise ExpressionError(path, exc) from exc

        self.updates = {
            r.name: (parse(r.update, f"registers/{i}/update"), r.width)
            for i, r in enumerate(registers)
        }
        expressions = {
            o.name: parse(o.expression, f"outputs/{i}/expression")
            for i, o in enumerate(equations.outputs)
        }
        self.reads = {name: (expressions[name], width) for name, width in outputs.items()}

    def signature(self, output):
        """Ignore formatting and parentheses when comparing independent derivations."""
        return tuple(
            (name, width, ast.dump(tree))
            for name, (tree, width) in [*sorted(self.updates.items()), (output, self.reads[output])]
        )

    def trace(self, sequence):
        def read(fields, env):
            values = {}
            for name, (tree, width) in fields.items():
                result = _value(tree, env)
                values[name] = None if result is None else result % (1 << width)
            return values

        state = dict.fromkeys(self.updates)
        for row in sequence:
            if len(row) != len(self.inputs) or any(
                not 0 <= value < 1 << width for value, width in zip(row, self.inputs.values())
            ):
                raise ValueError("Wrong input count or input outside declared width")
            signals = dict(zip(self.inputs, row))
            state = read(self.updates, signals | state)
            yield tuple(read(self.reads, signals | state).values())
