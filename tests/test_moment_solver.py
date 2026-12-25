"""Closed systems evolved as sparse affine ODEs without building a Liouvillian."""

from dataclasses import replace

import numpy as np
import pytest
import sympy as sp

from cascqn import (Node, ParameterRegistry, SpaceRegistry, cascade, close_moments,
                    mixture, qnet as q, simulate, superposition)

pytest.importorskip("scipy")


@pytest.fixture
def qubit():
    site = SpaceRegistry().add("Q", ("g", "e"))
    node = Node(site, ports=("line",)).add_decay("line", source=1, target=0, rate=1)
    return site, node


def test_nonuniform_grid_affine_offset_and_no_state_reconstruction(qubit):
    site, node = qubit
    n = site.projector(1)
    original = close_moments(node, n)
    # Deliberately change the closed equation, leaving the original node intact.
    system = replace(original, A=sp.ImmutableSparseMatrix([[-2]]),
                     b=sp.ImmutableSparseMatrix([[1]]))
    t = np.array([4, 4.01, 4.52, 5, 8])
    result = simulate(system, {"Q": "g"}, t, observables={"P": n})
    expected = 0.5*(1 - np.exp(-2*(t-t[0])))
    np.testing.assert_allclose(result["P"], expected, atol=1e-12)
    np.testing.assert_allclose(result.moment_values[0], expected, atol=1e-12)
    np.testing.assert_allclose(result.expect(site.projector(0)), 1-expected)
    np.testing.assert_allclose(result.flux("line"), expected)
    assert result.states is None and result.final_state is None
    with pytest.raises(ValueError, match="closure"):
        result.expect(site.sigma(0, 1))
    with pytest.raises(ValueError, match="history"):
        simulate(system, {"Q": 1}, t, store_states=True)


def test_no_full_matrix_needed_for_product_states(qubit, monkeypatch):
    from cascqn import TensorSpace
    site, node = qubit
    eq = close_moments(node, site.projector(1))

    def fail(*args):
        raise AssertionError("unexpected dense matrix construction")
    monkeypatch.setattr(TensorSpace, "matrix", fail)
    t = np.linspace(0, 3, 41)
    r = simulate(eq, {"Q": 1}, t, outputs="line")
    np.testing.assert_allclose(r["line"], np.exp(-t), atol=1e-11)
    assert r.solver == "scipy.expm"
    sparse = simulate(eq, {"Q": 1}, t, outputs="line", options={"method": "expm_multiply"})
    assert sparse.solver == "scipy.expm_multiply"
    np.testing.assert_allclose(sparse["line"], r["line"], atol=1e-12)


def test_analytic_solution_of_pair_and_initial_moment_mapping():
    reg = SpaceRegistry()
    a, b = [reg.add(k, ("g", "e")) for k in "AB"]
    pair = cascade(*(Node(site, ports=("line",)).add_decay("line", source=1, target=0, rate=1)
                     for site in (a, b)))
    nb = b.projector("e")
    system = close_moments(pair, nb)
    t = np.linspace(0, 6, 61)
    assert len(system.operators) == 5
    for state in ({"A": "e", "B": "g"}, a.ket(1)*b.ket(0), np.diag([0, 0, 1, 0]),
                  system.initial_values(sp.diag(0, 0, 1, 0))):
        result = simulate(system, state, t, observables={"B": nb}, outputs="B.line")
        np.testing.assert_allclose(result["B"], t**2*np.exp(-t), atol=1e-10)
        np.testing.assert_allclose(result["B.line"], (1-t)**2*np.exp(-t), atol=1e-10)


def test_complex_moments_and_timed_readout(qubit):
    site, node = qubit
    s = site.sigma(0, 1)
    eq = close_moments(node, s)
    t = np.linspace(0, 3, 61)
    plus = superposition((1, {"Q": 0}), (1j, {"Q": 1}))
    timed = sp.exp(-2*sp.I*eq.time) * s
    run = simulate(eq, mixture((0.6, plus), (0.4, {"Q": 1})), t, observables={"C": timed})
    np.testing.assert_allclose(run["C"], 0.3j*np.exp((-0.5-2j)*t), atol=1e-10)


def test_dynamic_affine_system_and_zero_dimensional_identity(qubit):
    site, _ = qubit
    pe = site.projector(1)
    p = ParameterRegistry()
    w = p.declare("omega", "amplitude", time_dependent=True)
    driven = Node(site).add_drive(lower=0, upper=1, amplitude=w)
    eq = close_moments(driven, pe)
    assert eq.b != sp.zeros(3, 1)
    times = np.linspace(0, np.pi, 75)
    for value in (lambda t: 2*np.sin(t), 2*sp.sin(p.t)):
        r = simulate(eq, {"Q": "g"}, times, values={w: value}, registry=p, observables={"Pe": pe})
        assert r.solver.endswith("DOP853")
        np.testing.assert_allclose(r["Pe"], np.sin(1-np.cos(times))**2, atol=1e-8)
    with pytest.raises(ValueError, match="constant"):
        simulate(eq, {"Q": 0}, times, values={w: sp.sin(p.t)}, options={"method": "expm"})
    trivial = close_moments(driven, q.IdentityOperator)
    result = simulate(trivial, {"Q": 0}, times, observables={"one": q.IdentityOperator})
    np.testing.assert_allclose(result["one"], 1)
    assert result.moment_values.shape == (0, 75)


def test_dynamic_loss_matches_qutip(qubit):
    pytest.importorskip("qutip")
    site, _ = qubit
    p = ParameterRegistry()
    gamma = p.declare("g", "rate", time_dependent=True)
    atom = Node(site, ports=("out",)).add_decay("out", source=1, target=0, rate=gamma)
    system = close_moments(atom, outputs="out")
    kwargs = dict(initial={"Q": 1}, times=np.linspace(0, 2, 81), outputs="out",
                  registry=p, values={gamma: lambda t: 2*t})
    np.testing.assert_allclose(simulate(system, **kwargs)["out"], simulate(atom, **kwargs)["out"],
                               atol=2e-7)
