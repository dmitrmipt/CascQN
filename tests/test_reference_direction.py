"""Independent analytical checks for cascade propagation direction."""

import numpy as np
import pytest
import sympy as sp

from cascqn import (Link, Node, QuantumNetwork, SpaceRegistry, cascade,
                    close_moments, master_equation, simulate)

pytest.importorskip("qutip")

PHASE = sp.pi / 3
ETA = sp.Rational(9, 16)
TIMES = np.linspace(0.0, 5.0, 101)
phi = np.pi / 3
eta = float(ETA)
x = TIMES  # gamma = 1
decay = np.exp(-x)


def make_nodes():
    registry = SpaceRegistry()
    a = registry.add("A", ("g", "e"))
    b = registry.add("B", ("g", "e"))
    node_a = Node(a, ports=("line",)).add_decay(
        "line", source=1, target=0, rate=1)
    node_b = Node(b, ports=("line",)).add_decay(
        "line", source=1, target=0, rate=1)
    return a, b, node_a, node_b


@pytest.mark.parametrize("upstream_excited", [True, False])
def test_single_excitation_reference_and_fluxes(upstream_excited):
    a, b, node_a, node_b = make_nodes()
    sa, sb = a.sigma(0, 1), b.sigma(0, 1)
    obs = {"A": a.projector(1), "B": b.projector(1), "corr": sa.dag() * sb}
    chain = cascade(node_a, node_b, phase=PHASE, efficiency=ETA)
    network = QuantumNetwork(node_b, node_a).connect(
        "A.line", "B.line", link=Link(PHASE, ETA)).compile()
    assert chain.output_ports == ("B.line", "link_loss")
    assert network.output_ports == ("B.line", "link_loss_1")
    assert chain.space.ids == network.space.ids == ("A", "B")
    closure = close_moments(chain, list(obs.values()), outputs=chain.output_ports)
    master = master_equation(chain)
    initial = {"A": int(upstream_excited), "B": int(not upstream_excited)}
    kwargs = {"initial": initial, "times": TIMES, "observables": obs}
    runs = (
        (simulate(chain, outputs=chain.output_ports, **kwargs), "link_loss"),
        (simulate(network, outputs=network.output_ports, **kwargs), "link_loss_1"),
        (simulate(closure, outputs=chain.output_ports, **kwargs), "link_loss"),
        (simulate(master, outputs=chain.output_ports, **kwargs), "link_loss"),
    )
    expected = {
        "A": decay,
        "B": eta * x**2 * decay,
        "corr": -np.exp(1j * phi) * np.sqrt(eta) * x * decay,
        "B.line": eta * (1 - x)**2 * decay,
    }
    fraction_lost = 1 - eta
    if not upstream_excited:
        expected = {"A": 0, "B": decay, "corr": 0, "B.line": decay}
        fraction_lost = 0
    for run, loss in runs:
        for key, value in expected.items():
            np.testing.assert_allclose(run[key], value, atol=1e-6, rtol=0)
        np.testing.assert_allclose(run[loss], fraction_lost * decay, atol=1e-6, rtol=0)


def test_blocked_line_keeps_basis_and_loss_balance():
    """The diverted field still carries the photons emitted upstream."""
    a, b, atom_a, atom_b = make_nodes()
    pair = cascade(atom_a, atom_b, efficiency=0)
    assert pair.space.ids == ("A", "B")
    assert pair.output_ports == ("B.line", "link_loss")
    t = np.linspace(0, 4, 41)
    run = simulate(pair, {"A": 1, "B": 0}, t, outputs=pair.output_ports,
                   observables={"A": a.projector(1), "B": b.projector(1)})
    np.testing.assert_allclose(run["B"], 0, atol=1e-9)
    np.testing.assert_allclose(run["B.line"], 0, atol=1e-9)
    np.testing.assert_allclose(run["link_loss"], np.exp(-t), rtol=0, atol=1e-6)
    np.testing.assert_allclose(run["A"], run["link_loss"], rtol=0, atol=1e-10)
