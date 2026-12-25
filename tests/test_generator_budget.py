"""Memory-budgeted generator validation and simulation diagnostics."""

from types import MappingProxyType

import numpy as np
import pytest

from cascqn import (Node, ParameterRegistry, SpaceRegistry, master_equation,
                    qnet as q, simulate, to_qutip)
from cascqn.qutip_backend import QuTiPEquation

qt = pytest.importorskip("qutip")


def atom():
    site = SpaceRegistry().add("Q", ("g", "e"))
    return site, Node(site, ports=("line",)).add_decay(
        "line", source=1, target=0, rate=1)


def static_equation():
    _, node = atom()
    return to_qutip(master_equation(node))


def dynamic_equation(rate):
    registry = ParameterRegistry()
    gamma = registry.declare("gamma", "rate", time_dependent=True)
    site = SpaceRegistry().add("Q", ("g", "e"))
    node = Node(site, ports=("line",)).add_decay(
        "line", source=1, target=0, rate=gamma)
    equation = to_qutip(master_equation(node), {gamma: rate}, registry=registry,
                        dynamic=True)
    return equation, registry, gamma


def test_static_generator_is_checked_once_and_reports_first_point():
    equation = static_equation()
    times = np.linspace(0.0, 1.0, 5)
    validation = np.linspace(0.1, 0.9, 5)

    assert equation.validate(times) == 1
    result = simulate(equation, {"Q": 1}, times, validation_times=validation)
    assert result.diagnostics["generator_checks"] == 1
    assert tuple(result.diagnostics["validation_times"]) == (float(validation[0]),)


def test_dynamic_generator_counts_and_reports_each_requested_point():
    equation, _, _ = dynamic_equation(lambda t: 1.0 + t)
    assert isinstance(equation.generator, qt.QobjEvo)

    times = np.array([0.0, 0.5, 1.0])
    validation = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    result = simulate(equation, {"Q": 1}, times, validation_times=validation)
    assert result.diagnostics["generator_checks"] == len(validation)
    assert tuple(result.diagnostics["validation_times"]) == tuple(validation)

    default = simulate(equation, {"Q": 1}, times)
    assert default.diagnostics["generator_checks"] == len(times)
    assert tuple(default.diagnostics["validation_times"]) == tuple(times)


def test_negative_rate_between_solver_samples_is_caught():
    equation, _, _ = dynamic_equation(lambda t: 4.0 * (t - 1.0) ** 2 - 1.0)

    assert equation.validate([0.0, 2.0]) == 2
    with pytest.raises(ValueError, match="nonnegative"):
        equation.validate([0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="nonnegative"):
        simulate(equation, {"Q": 1}, [0.0, 2.0],
                 validation_times=[0.0, 1.0, 2.0])


def test_check_generator_false_skips_budget_and_heavy_validation():
    equation = static_equation()
    times = np.array([0.0, 0.5, 1.0])

    with pytest.raises(MemoryError, match="max_bytes"):
        simulate(equation, {"Q": 1}, times, validation_max_bytes=1)

    result = simulate(equation, {"Q": 1}, times, check_generator=False,
                      validation_times=[0.0, 0.5, 1.0],
                      validation_max_bytes=1)
    assert result.diagnostics["generator_checks"] == 0
    assert tuple(result.diagnostics["validation_times"]) == ()


class _HugeSpace:
    dimension = 4096


def test_memory_preflight_rejects_before_dense_allocations():
    equation = QuTiPEquation(
        space=_HugeSpace(),
        output_operators=MappingProxyType({}),
        _bindings=None,
        generator=qt.qeye(1),
    )
    with pytest.raises(MemoryError, match="max_bytes"):
        equation.validate([0.0], max_bytes=1024)


def test_conditional_complete_positivity_criterion_is_preserved():
    site, node = atom()
    bad = master_equation(node).with_generator(
        -q.lindblad(site.sigma(0, 1)), label="negative dissipation")
    equation = to_qutip(bad)
    with pytest.raises(ValueError, match="conditional complete positivity"):
        equation.validate([0.0], max_bytes=1024 * 1024)


def test_between_samples_conditional_cp_for_edited_equation():
    site, node = atom()
    t = node.time
    eq = master_equation(node).with_generator(
        (4*(t-1)**2-1)*q.lindblad(site.sigma(0, 1)), label="sign change")
    assert to_qutip(eq, dynamic=True).validate([0, 2]) == 2
    with pytest.raises(ValueError, match="positivity.*t=1"):
        simulate(eq, {"Q": 1}, [0, 2], validation_times=[0, 1, 2])


@pytest.mark.parametrize("times", [[], [0, float("nan")], [1, 0], [-1], [2]])
def test_invalid_validation_grids(times):
    with pytest.raises(ValueError, match="alidation"):
        simulate(static_equation(), {"Q": 1}, [0, 1], validation_times=times)
