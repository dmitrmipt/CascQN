"""Check native QuTiP dynamics against independent analytical and symbolic results."""

import numpy as np
import pytest
import sympy as sp

from cascqn import (Node, ParameterRegistry, QuantumNetwork, SpaceRegistry,
                    TensorSpace, cascade, qnet as q, to_qutip)

qt = pytest.importorskip("qutip")
TOL = {"atol": 1e-11, "rtol": 1e-10}


def emitter(site, rate=1):
    return Node(site, ports=("line",)).add_decay("line", source="e", target="g", rate=rate)


def qubit():
    return SpaceRegistry().add("Q", ("g", "e"))


def test_decay_from_a_registered_node_and_aliases():
    site = qubit()
    registry = ParameterRegistry()
    rate = registry.declare("gamma", "rate")
    common = registry.declare("common", "rate")
    node = emitter(site, rate)
    m = to_qutip(node, {rate: common, common: 2}, registry=registry)
    assert node.compile().slh.free_symbols == {rate}
    assert m.values[rate] == 2 and m.H.isherm
    assert m.operator(site.projector("e")) == qt.basis(2, 1).proj()
    assert m.ket({"Q": 1}) == m.ket(site.ket("e")) == qt.basis(2, 1)
    assert m.output_operators["line"] == np.sqrt(2) * qt.destroy(2)
    assert m.operator(node.compile().coupling("line")) == m.output_operators["line"]
    times = np.linspace(0, 3, 61)
    result = qt.mesolve(m.H, m.ket({"Q": "e"}), times, c_ops=m.c_ops,
                        e_ops={"pop": m.operator(site.projector("e")), "flux": m.flux("line")},
                        options={**TOL, "store_states": True})
    np.testing.assert_allclose(result.e_data["pop"], np.exp(-2 * times), atol=1e-8)
    np.testing.assert_allclose(result.e_data["flux"], 2 * np.exp(-2 * times), atol=1e-8)
    np.testing.assert_allclose([rho.tr() for rho in result.states], 1, atol=1e-10)


def test_rabi_with_complex_amplitude_and_decoupled_channel():
    site = qubit()
    omega = sp.Symbol("Omega")
    atom = emitter(site, 0).add_drive(lower=0, upper=1, amplitude=omega).compile()
    m = to_qutip(atom, {omega: 3 + 4j})
    np.testing.assert_allclose(m.H.full(), [[0, 1.5 - 2j], [1.5 + 2j, 0]])
    assert m.c_ops == []
    assert m.flux("line").norm() == 0
    times = np.linspace(0, 2, 51)
    out = qt.mesolve(m.H, m.ket({"Q": "g"}), times, c_ops=m.c_ops,
                     e_ops=[m.operator(site.projector(1))], options=TOL)
    np.testing.assert_allclose(out.expect[0], np.sin(2.5 * times)**2, atol=2e-8)


def test_dephasing_damps_only_coherence():
    site = qubit()
    node = Node(site, ports=("phi",)).add_dephasing("phi", lower=0, upper=1, rate=2)
    m = to_qutip(node)
    initial = m.ket((site.ket("g") + site.ket("e")) / sp.sqrt(2))
    t = np.linspace(0, 2, 41)
    out = qt.mesolve(m.H, initial, t, c_ops=m.c_ops,
                     e_ops=[m.operator(site.projector(1)), m.operator(site.sigma(0, 1))],
                     options=TOL)
    np.testing.assert_allclose(out.expect[0], 0.5, atol=1e-9)
    np.testing.assert_allclose(out.expect[1], 0.5 * np.exp(-2 * t), atol=1e-8)


def test_cascade_collective_jump_transfers_one_excitation():
    sites = SpaceRegistry()
    a, b = [sites.add(label, ("g", "e")) for label in "AB"]
    eta = sp.Symbol("eta", nonnegative=True)
    graph = cascade(emitter(a), emitter(b), efficiency=eta, phase=sp.pi/2)
    m = to_qutip(graph, {eta: 0.64})
    assert m.space.ids == ("A", "B")
    assert m.H.dims == [[2, 2], [2, 2]]
    initial = m.ket({"B": "g", "A": "e"})
    assert initial == qt.tensor(qt.basis(2, 1), qt.basis(2, 0))
    assert initial == m.ket(a.ket("e") * b.ket("g"))
    t = np.linspace(0, 6, 101)
    obs = [m.operator(a.projector(1)), m.operator(b.projector(1)),
           m.flux("B.line"), m.flux("link_loss")]
    results = qt.mesolve(m.H, initial, t, c_ops=m.c_ops, e_ops=obs, options=TOL)
    expected = [np.exp(-t), 0.64 * t**2 * np.exp(-t),
                0.64 * (1-t)**2 * np.exp(-t), 0.36 * np.exp(-t)]
    np.testing.assert_allclose(results.expect, expected, atol=2e-8)


def test_network_coherent_displacement_and_master_equation_agree():
    site = qubit()
    node = emitter(site)
    graph = QuantumNetwork(node).add_splitter("D").connect("Q.line", "D.a")
    network = graph.compile(inputs={"Q.line": 1, "D.b": 2 * sp.I})
    m = to_qutip(network)
    ground = m.ket({"Q": "g"}).proj()
    assert tuple(m.output_operators) == ("D.a", "D.b")
    assert sum(qt.expect(m.flux(k), ground) for k in network.output_ports) == pytest.approx(5)
    for k in network.output_ports:
        assert m.flux(k) == m.operator(network.flux(k))
    # Test every matrix unit. This catches double-counting of coherent drives.
    generator = qt.liouvillian(m.H, m.c_ops)
    for i in (0, 1):
        for j in (0, 1):
            unit = site.sigma(i, j)
            reference = network.slh.symbolic_master_equation(unit)
            actual = qt.vector_to_operator(generator * qt.operator_to_vector(m.operator(unit)))
            assert actual == m.operator(network.simplify(reference))


def test_multilevel_factor_order_survives_zero_binding():
    reg = SpaceRegistry()
    a = reg.add("A", ("g", "m", "e"))
    b = reg.add("B", ("g", "e"))
    g = sp.Symbol("gamma", nonnegative=True)
    model = QuantumNetwork(emitter(b, g), emitter(a, g)).compile()
    m = to_qutip(model, {g: 0})
    assert m.space.ids == ("A", "B")
    assert m.H.dims == [[3, 2], [3, 2]]
    assert m.c_ops == [] and tuple(m.output_operators) == ("B.line", "A.line")
    rho = m.ket({"B": 0, "A": "m"}).proj()
    assert qt.expect(m.operator(a.projector("m")), rho) == 1
    assert qt.expect(m.operator(b.projector("e")), rho) == 0
    assert m.operator(q.IdentityOperator) == qt.tensor(qt.qeye(3), qt.qeye(2))


def test_bare_slh_and_isolated_node():
    site = qubit()
    model = emitter(site).compile()
    space = TensorSpace(site.hs)
    bare = to_qutip(model.slh, space=space, output_ports=["out"])
    assert bare.output_operators["out"] == qt.destroy(2)
    closed = to_qutip(Node(site, energies={"e": 2}))
    assert closed.c_ops == []
    np.testing.assert_array_equal(closed.H.full(), np.diag([0, 2]))
    with pytest.raises(ValueError, match="space"):
        to_qutip(model.slh)
    with pytest.raises(ValueError, match="port names"):
        to_qutip(model.slh, space=space, output_ports=[])


def test_reject_invalid_parameters_and_unresolved_time():
    site = qubit()
    p = ParameterRegistry()
    g = p.declare("gamma", "rate")
    eta = p.declare("eta", "efficiency")
    node = emitter(site, g)
    with pytest.raises(ValueError, match="gamma"):
        to_qutip(node)
    with pytest.raises(ValueError, match="nonnegative"):
        to_qutip(node, {g: -1})
    with pytest.raises(ValueError, match="finite"):
        to_qutip(node, {g: np.inf})
    with pytest.raises(ValueError, match="efficiency|eta"):
        to_qutip(node, {g: 1, eta: 1.5}, registry=p)
    graph = QuantumNetwork(node).add_splitter("D", efficiency=eta)
    with pytest.raises(ValueError, match="efficiency"):
        to_qutip(graph.compile(), {g: 1, eta: 1.5})
    node.add_drive(lower=0, upper=1, amplitude=1, frequency=2)
    with pytest.raises(ValueError, match="Time-dependent"):
        to_qutip(node, {g: 1})
    with pytest.raises(ValueError, match="time variable"):
        to_qutip(node, {p.t: 0, g: 1})


def test_reject_missing_sites_invalid_outputs_and_nonquantum_model():
    a, b = (SpaceRegistry().add(k, ("g", "e")) for k in "AB")
    m = to_qutip(cascade(emitter(a), emitter(b)))
    with pytest.raises(ValueError, match="every site"):
        m.ket({"A": "g"})
    with pytest.raises(ValueError, match="unknown level"):
        m.ket({"A": 99, "B": 0})
    with pytest.raises(ValueError, match="full model space"):
        m.ket(a.ket("e"))
    with pytest.raises(KeyError, match="Unknown output"):
        m.flux("A.line")
    with pytest.raises(ValueError, match="quantum site"):
        to_qutip(QuantumNetwork().add_splitter("D").compile())
    with pytest.raises(TypeError, match="Expected"):
        to_qutip(1)
