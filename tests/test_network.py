"""Routing, causality and physical checks for acyclic multiport networks."""

import pytest
import sympy as sp

from cascqn import (Link, Node, QuantumNetwork, SpaceRegistry, SymbolicModel,
                    chain, close_moments, qnet as q)


def emitters():
    registry = SpaceRegistry()
    for name in "ABC":
        site = registry.add(name, ("g", "e"))
        yield Node(site, ports=("line",)).add_decay("line", source=1, target=0, rate=1)


def test_chain_equivalence_with_two_loss_ports_and_a_drive():
    a, b, c = emitters()
    b.add_drive(lower=0, upper=1, amplitude=3)
    links = (Link(sp.pi / 2, sp.S.Half), Link(sp.pi, sp.Rational(1, 4)))
    ref = chain((a, b, c), links=links, input_amplitude=2 * sp.I)
    graph = QuantumNetwork(a, b.compile(), c)
    graph.connect("B.line", "C.line", link=links[1])
    graph.connect("A.line", "B.line", link=links[0])
    net = graph.compile(inputs={"A.line": 2 * sp.I})
    assert isinstance(net, SymbolicModel)
    assert net.input_ports == ref.input_ports
    assert net.output_ports == ref.output_ports
    assert net.link_loss_ports == ("link_loss_1", "link_loss_2")
    assert net.slh == ref.slh
    assert net.H_cascade == ref.H_cascade
    assert net.H_input == ref.H_input
    total = net.H0 + net.H_drive + net.H_input + net.H_cascade
    assert net.simplify(net.slh.H - total) == q.ZeroOperator


def test_two_crossed_edges_between_same_nodes_and_two_incident_fields():
    reg = SpaceRegistry()
    a, b = (reg.add(k, ("g", "e")) for k in "AB")
    first = Node(a, ports=("p", "q")).add_decay("p", source=1, target=0, rate=4)
    last = Node(b, ports=("x", "y"), scattering=[[0, 1], [-1, 0]])
    last.add_decay("x", source=1, target=0, rate=1)
    # Declare downstream first. A permutation belongs between the components.
    graph = QuantumNetwork(last, first)
    graph.connect("A.q", "B.x").connect("A.p", "B.y", link=Link(sp.pi / 2))
    net = graph.compile(inputs={"A.q": 3, "A.p": 2})
    swap = q.SLH([[0, 1], [sp.I, 0]], [[0], [0]], 0)
    ref = last.compile().slh.series_with_slh(swap.series_with_slh(first.compile().slh))
    expected = ref.coherent_input(2, 3)
    assert net.space.ids == ("A", "B")
    assert net.input_ports == ("A.p", "A.q")
    assert net.output_ports == ("B.x", "B.y")
    assert net.input_amplitudes == (2, 3)
    assert net.slh.S == expected.S
    for i in range(2):
        assert net.simplify(net.slh.L[i, 0] - expected.L[i, 0]) == q.ZeroOperator
    assert net.simplify(net.slh.H - expected.H) == q.ZeroOperator


def test_passive_three_port_permutation_and_external_order():
    graph = QuantumNetwork().add_scatterer("P", ("a", "b", "c"), sp.eye(3))
    graph.add_scatterer("R", ("x", "y", "z"), [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    graph.connect("P.c", "R.x").connect("P.a", "R.y")
    net = graph.compile(inputs={"P.a": 1, "P.b": 2, "P.c": 3, "R.z": 4})
    assert net.space.dimension == 1
    assert net.space.ids == ()
    assert net.input_ports == ("P.a", "P.b", "P.c", "R.z")
    assert net.output_ports == ("P.b", "R.x", "R.y", "R.z")
    assert net.slh.S == q.Matrix(sp.eye(4)[[1, 0, 3, 2], :]) * q.IdentityOperator
    for port, amplitude in zip(net.output_ports, (2, 1, 4, 3)):
        assert net.coupling(port) == amplitude * q.IdentityOperator


def test_operator_valued_switch_routes_a_field_without_feedback():
    source, receiver, _ = emitters()
    a, b = source.basis, receiver.basis
    ground, excited = b.projector(0), b.projector(1)
    switch = Node(b, ports=("x", "y"), scattering=[[ground, excited], [excited, ground]])
    net = QuantumNetwork(switch, source).connect("A.line", "B.y").compile()
    assert net.coupling("B.x") == a.sigma(0, 1) * excited
    assert net.coupling("B.y") == a.sigma(0, 1) * ground
    # The two projectors of B add to I in the full local basis.
    n = a.projector(1)
    assert net.space.matrix(net.drift(n) + n) == sp.zeros(4)
    system = close_moments(net, n)
    assert system.operators == (n,)
    assert system.derivative(n) == -system.mean(n)


def test_three_level_source_two_channels_two_receivers_and_loss():
    reg = SpaceRegistry()
    source = reg.add("S", ("g", "m", "e"))
    b, c = (reg.add(k, ("g", "e")) for k in "BC")
    src = Node(source, ports=("eg", "em"))
    src.add_decay("eg", source="e", target="g", rate=4)
    src.add_decay("em", source="e", target="m", rate=9)
    receivers = [Node(site, ports=("in",)).add_decay("in", source=1, target=0, rate=1)
                 for site in (b, c)]
    graph = QuantumNetwork(*receivers, src)
    graph.connect("S.eg", "C.in", link=Link(efficiency=sp.Rational(1, 4)))
    graph.connect("S.em", "B.in")
    net = graph.compile()
    assert net.space.dimension == 12
    assert net.input_ports == ("S.eg", "S.em", "vacuum_1")
    assert net.output_ports == ("B.in", "C.in", "link_loss_1")
    assert net.coupling("B.in") == b.sigma(0, 1) + 3 * source.sigma("m", "e")
    assert net.coupling("C.in") == c.sigma(0, 1) + source.sigma("g", "e")
    assert net.coupling("link_loss_1") == sp.sqrt(3) * source.sigma("g", "e")
    n = source.projector("e")
    assert net.drift(n) == -13 * n
    excitation = n + b.projector(1) + c.projector(1)
    flux = sum((net.flux(out) for out in net.output_ports), q.ZeroOperator)
    assert net.simplify(net.drift(excitation) + flux) == q.ZeroOperator


def test_interferometer_coherent_recombination_and_no_back_action():
    a, b, c = emitters()
    sa, sb, sc = (node.basis.sigma(0, 1) for node in (a, b, c))
    graph = QuantumNetwork(c, a, b).add_splitter("X").add_splitter("Y")
    graph.connect("B.line", "Y.a", link=Link(sp.pi)).connect("C.line", "Y.b")
    graph.connect("X.b", "C.line").connect("X.a", "B.line").connect("A.line", "X.a")
    net = graph.compile()
    assert net.input_ports == ("A.line", "X.b")
    assert net.output_ports == ("Y.a", "Y.b")
    assert net.space.dimension == 8
    for out, expected in [("Y.a", -sa - (sb + sc) / sp.sqrt(2)),
                          ("Y.b", (sc - sb) / sp.sqrt(2))]:
        assert net.simplify(net.coupling(out) - expected) == q.ZeroOperator
    x = (sb.dag() + sc.dag()) * sa / sp.sqrt(2)
    assert net.simplify(net.H_cascade - (x - x.dag()) / (2 * sp.I)) == q.ZeroOperator
    assert net.drift(sa) == -sp.S.Half * sa
    assert net.drift(sa.dag() * sa) == -sa.dag() * sa


def test_symbolic_splitter_unity_and_closure_with_coherent_inputs():
    a, *_ = emitters()
    eta = sp.Symbol("eta", nonnegative=True)
    graph = QuantumNetwork(a).add_splitter("X", efficiency=eta)
    graph.connect("A.line", "X.a")
    net = graph.compile()
    assert net.parameters == {eta}
    assert net.efficiencies == (eta,)
    assert net.scattering_verified
    assert net.simplify(net.slh.S.H * net.slh.S) == q.identity_matrix(2) * q.IdentityOperator
    system = close_moments(net, outputs=net.output_ports)
    n = a.basis.projector(1)
    assert system.operators == (n,)
    assert system.derivative(n) == -system.mean(n)
    assert system.flux("X.a") == eta * system.mean(n)
    assert system.flux("X.b") == (1 - eta) * system.mean(n)
    driven = graph.compile(inputs={"X.b": 2, "A.line": 1})
    zero = sp.diag(1, 0)
    eq = close_moments(driven, outputs=driven.output_ports)
    values = eq.initial_values(zero)
    total = sum(eq.flux(p) for p in driven.output_ports)
    assert sp.simplify(total.subs(values)) == 5


def test_snapshot_disconnected_components_and_zero_ports():
    a, b, c = emitters()
    isolated = Node(b.basis, energies={1: 3})
    no_fields = QuantumNetwork(isolated, Node(c.basis)).compile()
    assert no_fields.space.dimension == 4 and no_fields.slh.L.shape == (0, 1)
    graph = QuantumNetwork(isolated, a)
    a.add_drive(lower=0, upper=1, amplitude=3)
    before = graph.compile()
    graph.add(c).connect("A.line", "C.line")
    assert before.space.dimension == 4 and graph.compile().space.dimension == 8
    assert before.output_ports == ("A.line",)
    assert before.slh.H == before.H0 == 3 * b.basis.projector(1)
    assert before.H_drive == q.ZeroOperator


def test_frames_and_rwa_history_survive_assembly():
    a, b, c = emitters()
    a.add_drive(lower=0, upper=1, amplitude=2, frequency=4)
    frame = a.compile().rwa(4).in_frame({}, fields={"line": 3})
    graph = QuantumNetwork(frame, b, c).add_splitter("X", frequency=3)
    with pytest.raises(ValueError, match="reference"):
        graph.connect("A.line", "B.line")
    graph.connect("A.line", "X.a")
    net = graph.compile()
    assert net.input_frequencies == (3, 0, 0, 3)
    assert net.output_frequencies == (0, 0, 3, 3)
    assert len(frame.discarded) == 2
    assert net.discarded == tuple(("A", term) for term in frame.discarded)
    other = Node(b.basis, time=sp.Symbol("tau", real=True))
    with pytest.raises(ValueError, match="time symbol"):
        QuantumNetwork(a, other).compile()


def test_bad_port_tables_and_incident_fields():
    a, b, c = emitters()
    with pytest.raises(ValueError, match="at least one"):
        QuantumNetwork().compile()
    with pytest.raises(ValueError, match="Duplicate component"):
        QuantumNetwork(a, a)
    graph = QuantumNetwork(a, b, c)
    with pytest.raises(KeyError, match="missing"):
        graph.connect("A.line", "B.missing")
    with pytest.raises(TypeError, match="Link"):
        graph.connect("A.line", "B.line", link=1)
    graph.connect("A.line", "B.line", link=Link(efficiency=0))
    with pytest.raises(ValueError, match="Output"):
        graph.connect("A.line", "C.line")
    with pytest.raises(ValueError, match="Input"):
        graph.connect("C.line", "B.line")
    for name in ("B.line", "vacuum_1", "typo"):
        with pytest.raises(KeyError, match="free input"):
            graph.compile(inputs={name: 1})
    with pytest.raises(TypeError, match="mapping"):
        graph.compile(inputs=[1])
    with pytest.raises(KeyError, match="Unknown output"):
        graph.compile().flux("A.line")


def test_invalid_passive_components():
    graph = QuantumNetwork()
    with pytest.raises(ValueError, match="unitary"):
        graph.add_scatterer("X", ("a", "b"), [[1, 1], [0, 1]])
    with pytest.raises(ValueError, match="shape"):
        graph.add_scatterer("X", ("a", "b"), [[1]])
    with pytest.raises(ValueError, match="Duplicate port"):
        graph.add_splitter("X", ports=("a", "a"))
    with pytest.raises(ValueError, match="two ports"):
        graph.add_splitter("X", ports=("a",))
    with pytest.raises(ValueError, match="without dots"):
        graph.add_splitter("X.Y")
    with pytest.raises(ValueError, match="efficiency"):
        graph.add_splitter("X", efficiency=2)


@pytest.mark.parametrize("loop", [("A",), ("A", "B", "C")])
def test_reject_cycles_including_self_connection(loop):
    graph = QuantumNetwork(*emitters())
    for i, source in enumerate(loop):
        graph.connect(source + ".line", loop[(i + 1) % len(loop)] + ".line")
    with pytest.raises(ValueError, match="Directed cycle: .*A"):
        graph.compile()
