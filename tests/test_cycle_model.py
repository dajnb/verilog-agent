import pytest

from verilog_agent.cycle_model import Equations, Machine, Observation, Register


def equations(update, expression="r"):
    return Equations(
        registers=(Register(name="r", width=8, update=update),),
        outputs=(Observation(name="q", expression=expression),),
    )


def test_simultaneous_updates_old_state_and_repeatable_trace():
    program = Equations(
        registers=(
            Register(name="n", width=3, update="0 if start else n + 1"),
            Register(name="hit", width=1, update="0 if start else n == 7"),
        ),
        outputs=(Observation(name="done", expression="hit"), Observation(name="n", expression="n")),
    )
    machine = Machine(program, {"start": 1}, {"n": 3, "done": 1})
    trace = list(machine.trace([(1,)] + [(0,)] * 9))
    assert trace[-3:] == [(7, 0), (0, 1), (1, 0)]
    assert next(machine.trace([(0,)])) == (None, None)


def test_signed_product_and_control_priority():
    machine = Machine(
        equations("8'h00 if reset else signed(a, 4) * signed(b, 4) if en else r"),
        {"reset": 1, "en": 1, "a": 4, "b": 4},
        {"q": 8},
    )
    assert list(machine.trace([(1, 1, 15, 2), (0, 1, 15, 2), (0, 0, 1, 3)])) == [
        (0,),
        (254,),
        (254,),
    ]


def test_python_keyword_ports_are_distinct_and_still_checked():
    ports = {"in": 8, "__rtl_in": 8, "index": 8}
    machine = Machine(equations("in ^ __rtl_in ^ index"), ports, {"q": 8})
    assert list(machine.trace([(1, 2, 4)])) == [(7,)]
    with pytest.raises(ValueError, match="unknown signal"):
        Machine(equations("in ^ __rtl_in"), {"in": 8}, {"q": 8})


@pytest.mark.parametrize(
    "expr",
    [
        "r.attr",
        "r[0]",
        "0 if 1 else open('file')",
        "x ** 100",
        "signed(x, 500)",
        "popcount(x, 257)",
        "popcount(x, x)",
        "popcount(x, 0)",
        "x << 9000000",
        "x << -1",
        "x + bogus",
        "lambda: 1",
        "4'b2222",
    ],
)
def test_only_bounded_expressions(expr):
    with pytest.raises(ValueError):
        list(Machine(equations(expr), {"x": 8}, {"q": 8}).trace([(1,)]))


def test_invalid_ports_and_patterns():
    with pytest.raises(ValueError, match="collision"):
        Machine(equations("r"), {"r": 1}, {"q": 8})
    with pytest.raises(ValueError, match="every output"):
        Machine(equations("r"), {"x": 1}, {"q": 8, "done": 1})
    with pytest.raises(ValueError, match="width"):
        list(Machine(equations("x"), {"x": 1}, {"q": 8}).trace([(2,)]))
