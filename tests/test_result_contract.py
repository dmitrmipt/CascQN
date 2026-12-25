"""Accuracy of sequential propagation, public diagnostics and series ownership."""

from dataclasses import replace
import subprocess
import sys

import numpy as np
import pytest
import sympy as sp

from cascqn import Node, QuantumNetwork, SpaceRegistry, close_moments, simulate

pytest.importorskip("scipy")


def setup_atom():
    site = SpaceRegistry().add("Q", ("g", "e"))
    node = Node(site, ports=("line",)).add_decay("line", source=1, target=0, rate=1)
    return node, site.projector(1)


@pytest.mark.parametrize("method", ["expm", "expm_multiply", "DOP853"])
def test_irregular_affine_system_and_diagnostics(method):
    node, projector = setup_atom()
    eq = replace(close_moments(node, projector), A=sp.ImmutableSparseMatrix([[-2]]),
                 b=sp.ImmutableSparseMatrix([[1]]))
    times = 2 + np.linspace(0, 4, 101)**2
    run = simulate(eq, {"Q": 0}, times, observables={"P": projector}, options={"method": method})
    assert run.diagnostics["method_requested"] == method
    actual = method if method == "DOP853" else "expm_multiply"
    assert run.diagnostics["method_used"] == actual
    np.testing.assert_allclose(run["P"], (1-np.exp(-2*(times-2)))/2, atol=1e-8)


def test_long_uniform_grid_has_no_affine_drift():
    node, pe = setup_atom()
    system = close_moments(node, pe)
    times = np.linspace(0, 20, 16385)
    result = simulate(system, {"Q": 1}, times, observables={"Pe": pe})
    assert result.diagnostics["method_used"] == "expm"
    assert result.diagnostics["affine_error"] < 1e-12
    np.testing.assert_allclose(result["Pe"], np.exp(-times), atol=1e-12)


@pytest.mark.parametrize("method", ["expm", "DOP853", "qutip"])
def test_result_copies_are_independent(method):
    node, pe = setup_atom()
    model = close_moments(node, pe)
    opts = {"options": {"method": method}}
    if method == "qutip":
        pytest.importorskip("qutip")
        model, opts = node, {"store_states": True}
    result = simulate(model, {"Q": 1}, [0, 1], observables={"Pe": pe}, outputs="line", **opts)
    for arr in (result.times, result["Pe"], result["line"]):
        with pytest.raises(ValueError):
            arr[0] = 0
    with pytest.raises(TypeError):
        result.expectations["Pe"] = 0
    with pytest.raises(TypeError):
        result.fluxes["line"] = 0
    if method != "qutip":
        with pytest.raises(ValueError):
            result.moment_values[0, 0] = 0
        with pytest.raises(ValueError):
            (result.raw.y if method == "DOP853" else result.raw)[0, 0] = 0
    mutable = result["Pe"].copy()
    mutable[0] = 0
    assert result["Pe"][0] == 1
    np.testing.assert_allclose(result.expect(pe), result["Pe"])


@pytest.mark.parametrize("eta", [0, sp.S.Half, 1])
def test_all_splitter_outputs_balance_coherent_input(eta):
    node, _ = setup_atom()
    model = QuantumNetwork(node).add_splitter("X", efficiency=eta).compile(inputs={"X.a": 1})
    ports = ["X.a", "X.b"]
    closed = close_moments(model, outputs=ports)
    run = simulate(closed, {"Q": 0}, [0, 1], outputs=ports)
    np.testing.assert_allclose(run["X.a"], float(eta))
    np.testing.assert_allclose(run["X.a"] + run["X.b"], 1)


def test_symbolic_and_scipy_branch_with_qutip_blocked():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
sys.modules['qutip'] = None
from cascqn import Node, SpaceRegistry, close_moments, simulate
site = SpaceRegistry().add("A", ("g", "e"))
pe = site.projector(1)
eq = close_moments(Node(site), pe)
run = simulate(eq, {"A": 1}, [0, 1], observables={"P": pe})
assert run["P"][-1] == 1
"""], check=True)
