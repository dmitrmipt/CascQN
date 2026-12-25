"""Bound and time-dependent local unitarity, including passive components."""

import numpy as np
import pytest
import sympy as sp

from cascqn import (Node, QuantumNetwork, SpaceRegistry, cascade, close_moments,
                    master_equation, simulate, to_qutip)


@pytest.fixture
def site():
    return SpaceRegistry().add("Q", ("g", "e"))


@pytest.mark.parametrize("a", [1 / np.sqrt(2), 1 / sp.sqrt(2)])
def test_splitters(a):
    net = QuantumNetwork().add_scatterer("P", ("a", "b"), [[a, a], [-a, a]])
    assert net.compile().scattering_verified
    with pytest.raises(ValueError, match="unitary"):
        net.add_scatterer("X", ("a",), [[1 + sp.Rational(1, 10**14)]])


def test_local_blocks_cannot_cancel(site):
    z = sp.Symbol("z")
    node = Node(site, ports=("line",), scattering=[[z]])
    other = SpaceRegistry().add("R", ("g", "e"))
    model = cascade(node, Node(other, ports=("line",), scattering=[[1 / z]]))
    moments = close_moments(model, site.projector("e"))
    with pytest.raises(ValueError, match="Q.*unitary"):
        simulate(moments, {"Q": 0, "R": 0}, [0, 1], values={z: 2})


def test_operator_and_bare_slh(site):
    pytest.importorskip("qutip")
    z = sp.Symbol("z")
    s = site.projector(0) + z * site.projector(1)
    node = Node(site, ports=("line",), scattering=[[s]]).compile()
    numeric = to_qutip(node, {z: 1j})
    for model in (node, master_equation(node), node.slh):
        with pytest.raises(ValueError, match="unitary"):
            to_qutip(model, {z: 2}, **({"space": numeric.space} if model is node.slh else {}))


def test_passive_scattering_on_grid(site):
    node = Node(site, ports=("line",))
    z = sp.Function("z")(node.time)
    model = QuantumNetwork(node).add_scatterer("P", ("a",), [[z]]).compile()
    moments = close_moments(model, site.projector(1))
    simulate(moments, {"Q": 0}, [0, 1], values={z: lambda t: np.exp(1j*t)})
    with pytest.raises(ValueError, match="P.*unitary.*t=1"):
        simulate(moments, {"Q": 0}, [0, 1], values={z: lambda t: 1+t})
    pytest.importorskip("qutip")
    with pytest.raises(ValueError, match="P.*unitary"):
        to_qutip(model, {z: 2})
    numeric = to_qutip(model, {z: lambda t: 1+t}, dynamic=True)
    with pytest.raises(ValueError, match="P.*unitary.*t=1"):
        simulate(numeric, {"Q": 0}, [0, 1])
