"""Contract tests for public node, chain and network model behavior."""

from dataclasses import replace

import pytest
import sympy as sp

from cascqn import (
    CascadeModel,
    Link,
    Node,
    NodeModel,
    QuantumNetwork,
    SpaceRegistry,
    SymbolicModel,
    TensorSpace,
    chain,
    qnet as q,
)


def emitters(*names):
    registry = SpaceRegistry()
    nodes = []
    for name in names:
        site = registry.add(name, ("g", "e"))
        node = Node(site, ports=("line",))
        node.add_decay("line", source=1, target=0, rate=1)
        nodes.append(node)
    return nodes


def test_node_model_exposes_composite_contract():
    site = SpaceRegistry().add("Q", ("g", "e"))
    gamma = sp.Symbol("gamma", nonnegative=True)
    delta, x = sp.symbols("delta x", real=True)
    node = Node(site, energies={"e": delta}, ports=("line", "loss"))
    node.add_decay("line", source=1, target=0, rate=gamma)
    node.add_decay("loss", source=1, target=0, rate=2 * gamma)
    node.add_drive(lower=0, upper=1, amplitude=3)
    model = node.compile()

    assert isinstance(model, NodeModel)
    assert model.output_ports == model.ports == ("line", "loss")
    assert isinstance(model.space, TensorSpace)
    assert model.space.ids == ("Q",) and model.space.dimension == 2
    assert model.space.matrix(site.projector(1)) == sp.diag(0, 1)

    jump = model.coupling("line")
    assert model.simplify(model.flux("line") - jump.dag() * jump) == q.ZeroOperator
    assert model.simplify(model.flux("line") - gamma * site.projector(1)) == q.ZeroOperator
    assert model.simplify(model.flux("loss") - 2 * gamma * site.projector(1)) == q.ZeroOperator
    with pytest.raises(KeyError):
        model.flux("missing")

    assert model.simplify(model.slh.H - model.H0 - model.H_drive) == q.ZeroOperator
    trig_identity = sp.sin(x) ** 2 + sp.cos(x) ** 2 - 1
    assert model.simplify(trig_identity) == 0
    assert model.simplify(sp.Matrix([[trig_identity]])) == sp.zeros(1)


@pytest.mark.parametrize(
    ("frequency", "amplitude", "expected"),
    [
        (None, 2, sp.Matrix([[0, 1], [1, 0]])),
        (None, 2 * sp.I, sp.Matrix([[0, -sp.I], [sp.I, 0]])),
        (0, 2, sp.Matrix([[0, 2], [2, 0]])),
        (0, 2 * sp.I, sp.zeros(2)),
    ],
)
def test_add_drive_frequency_none_and_zero_keep_distinct_semantics(
    frequency, amplitude, expected
):
    site = SpaceRegistry().add("Q", ("g", "e"))
    node = Node(site, ports=("line",)).add_drive(
        lower=0, upper=1, amplitude=amplitude, frequency=frequency
    )
    model = node.compile()
    assert model.space.matrix(model.slh.H) == expected


def test_level_positions_are_zero_based_and_strings_are_labels():
    site = SpaceRegistry().add("Q", ("1", "0"))
    t = sp.Symbol("t", real=True)
    energy = sp.Symbol("w", real=True)

    def build(lower, upper, source, target, frame_level):
        node = Node(site, energies={frame_level: energy}, ports=("line",), time=t)
        node.add_decay("line", source=source, target=target, rate=4)
        node.add_drive(lower=lower, upper=upper, amplitude=2, frequency=energy)
        return node.compile()

    positional = build(0, 1, 1, 0, 0)
    labeled = build("1", "0", "0", "1", "1")
    assert positional.slh == labeled.slh
    assert positional.in_frame({0: energy}).slh == labeled.in_frame({"1": energy}).slh
    assert positional.in_frame({1: energy}).slh == labeled.in_frame({"0": energy}).slh

    assert site.sigma(0, 1) == site.sigma("1", "0")
    assert site.sigma(0, 1) != site.sigma("0", "1")
    with pytest.raises(ValueError):
        Node(site, energies={2: 1})
    with pytest.raises(ValueError):
        Node(site, energies={"2": 1})


def test_rwa_history_is_an_immutable_snapshot():
    t = sp.Symbol("t", real=True)
    nu, delta = sp.symbols("nu delta", real=True)
    site = SpaceRegistry().add("Q", ("g", "e"))
    node = Node(site, ports=("line",), time=t)
    node.add_drive(lower=0, upper=1, amplitude=2, frequency=nu)
    node.add_drive(lower=0, upper=1, amplitude=3 * sp.I, frequency=delta)
    lab = node.compile()
    lab_h = lab.slh.H

    first = lab.rwa(nu)
    assert lab.discarded == ()
    assert lab.slh.H == lab_h
    assert len(first.discarded) == 2
    assert all(term.drive_index == 0 for term in first.discarded)
    assert {sp.simplify(term.frequency) for term in first.discarded} == {-nu, nu}

    node.add_drive(lower=0, upper=1, amplitude=5, frequency=3 * nu)
    assert lab.discarded == () and lab.slh.H == lab_h

    history = first.discarded
    with pytest.raises(ValueError):
        first.rwa(3 * nu)
    assert first.discarded == history

    second = first.rwa(delta)
    assert [term.drive_index for term in second.discarded] == [0, 0, 1, 1]
    assert first.discarded == history
    assert second.in_frame({}).discarded == second.discarded


def test_loss_port_names_segments_and_preserves_prefix_compatibility():
    a, b, c = emitters("A", "B", "C")
    eta = sp.Symbol("eta", nonnegative=True)

    ideal_first = chain([a, b, c], links=[Link(), Link(efficiency=eta)])
    assert ideal_first.loss_port(1) is None
    assert ideal_first.loss_port(2) == "link_loss_2"
    assert "link_loss_2" in ideal_first.output_ports

    full = chain(
        [a, b, c],
        links=[Link(efficiency=eta), Link(efficiency=sp.Rational(1, 4))],
    )
    assert full.loss_port(1) == "link_loss_1"
    assert full.loss_port(2) == "link_loss_2"
    assert all(full.loss_port(k) in full.output_ports for k in (1, 2))

    pair = chain([a, b], links=[Link(efficiency=eta)])
    assert pair.loss_port(1) == "link_loss"

    short = full.prefix(2)
    assert isinstance(short, CascadeModel)
    assert short.loss_port(1) == "link_loss"
    assert short.output_ports == ("B.line", "link_loss")

    graph = QuantumNetwork(*emitters("A", "B", "C"))
    graph.connect("A.line", "B.line")
    graph.connect("B.line", "C.line", link=Link(efficiency=eta))
    network = graph.compile()
    assert isinstance(network, SymbolicModel)
    assert network.loss_port(1) is None
    assert network.loss_port(2) == "link_loss_2"
    assert network.link_loss_ports == (None, "link_loss_2")
    assert "link_loss_2" in network.output_ports

    graph = QuantumNetwork(*emitters("A", "B", "C"))
    graph.connect("A.line", "B.line", link=Link(efficiency=eta))
    graph.connect("B.line", "C.line")
    network = graph.compile()
    assert network.loss_port(1) == "link_loss_1"
    assert network.loss_port(2) is None


def test_node_model_rejects_invalid_direct_replacements():
    site = SpaceRegistry().add("Q", ("g", "e"))
    node = Node(site, ports=("a", "b"))
    node.add_decay("a", source=1, target=0, rate=1)
    model = node.compile()

    invalid = [
        {"couplings": model.couplings[:-1]},
        {"couplings": (*model.couplings, q.ZeroOperator)},
        {"field_frequencies": model.field_frequencies[:-1]},
        {"level_frequencies": model.level_frequencies[:-1]},
        {"ports": model.ports[:-1]},
    ]
    for changes in invalid:
        with pytest.raises(ValueError):
            replace(model, **changes)

    off_diagonal = site.sigma("g", "e") + site.sigma("e", "g")
    with pytest.raises(ValueError):
        replace(model, H0=off_diagonal)


def test_composite_models_reject_invalid_direct_replacements():
    a, b, c = emitters("A", "B", "C")
    eta = sp.Symbol("eta", nonnegative=True)

    cascade_model = chain(
        [a, b, c],
        links=[Link(efficiency=eta), Link(efficiency=eta)],
        input_amplitude=1,
    )
    invalid_cascade = [
        {"nodes": ()},
        {"line_ports": cascade_model.line_ports[:-1]},
        {"links": cascade_model.links[:-1]},
        {"link_loss_ports": cascade_model.link_loss_ports[:-1]},
        {"input_ports": cascade_model.input_ports[:-1]},
        {"output_ports": cascade_model.output_ports[:-1]},
        {"field_frequencies": cascade_model.field_frequencies[:-1]},
    ]
    for changes in invalid_cascade:
        with pytest.raises(ValueError):
            replace(cascade_model, **changes)

    graph = QuantumNetwork(*emitters("A", "B", "C"))
    graph.connect("A.line", "B.line", link=Link(efficiency=eta))
    graph.connect("B.line", "C.line", link=Link(efficiency=eta))
    network = graph.compile(inputs={"A.line": 1})

    invalid_network = [
        {"connections": network.connections[:-1]},
        {"link_loss_ports": network.link_loss_ports[:-1]},
        {"input_ports": network.input_ports[:-1]},
        {"output_ports": network.output_ports[:-1]},
        {"input_frequencies": network.input_frequencies[:-1]},
        {"output_frequencies": network.output_frequencies[:-1]},
        {"input_amplitudes": network.input_amplitudes[:-1]},
    ]
    for changes in invalid_network:
        with pytest.raises(ValueError):
            replace(network, **changes)


def test_same_physical_field_through_three_interfaces():
    from cascqn import close_moments, master_equation

    atom, = emitters("Q")
    site = atom.basis
    models = atom.compile(), chain([atom]), QuantumNetwork(atom).compile()
    for model, port in zip(models, ("line", "Q.line", "Q.line")):
        assert model.space == models[0].space
        assert model.coupling(port) == site.sigma(0, 1)
        assert model.flux(port) == site.projector(1)
        assert model.drift(site.projector(1)) == -site.projector(1)
        assert master_equation(model).outputs[port] == model.coupling(port)
        closed = close_moments(model, outputs=port)
        assert closed.flux(port) == closed.mean(site.projector(1))
