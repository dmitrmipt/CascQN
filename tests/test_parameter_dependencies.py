"""Parameter dependency discovery, binding validation and envelope rules."""

import numpy as np
import pytest
import sympy as sp

from cascqn import (Node, ParameterRegistry, SpaceRegistry, cascade, close_moments,
                    master_equation, qnet as q, simulate, to_qutip)

qt = pytest.importorskip("qutip")


def test_edited_equation_requires_only_its_own_parameters():
    sites = SpaceRegistry()
    a, b = [sites.add(name, ("g", "e")) for name in "AB"]
    p = ParameterRegistry()
    eta = p.declare("eta", "efficiency")
    r = p.declare("r", "rate")
    pair = cascade(
        Node(a, ports=("line",)).add_decay("line", source=1, target=0, rate=1),
        Node(b, ports=("line",)).add_decay("line", source=1, target=0, rate=1),
        efficiency=eta,
    )
    frozen = master_equation(pair).with_generator(
        q.ZeroSuperOperator, label="switch off", outputs={}
    )
    assert not frozen.required_parameters
    assert eta not in frozen.required_parameters

    times = np.linspace(0, 1, 5)
    initial = {"A": "g", "B": "g"}
    observable = {"A": a.projector(1)}
    frozen_run = simulate(frozen, initial, times, observables=observable,
                          values={}, registry=p)
    np.testing.assert_allclose(frozen_run["A"], 0)

    pumped = frozen.add_term(
        r * q.lindblad(a.sigma(0, 1).dag()), label="pump with r"
    )
    assert set(pumped.required_parameters) == {r}
    with pytest.raises(ValueError, match=r"\br\b"):
        simulate(pumped, initial, times, observables=observable,
                 values={}, registry=p)

    pumped_run = simulate(pumped, initial, times, observables=observable,
                          values={r: 1}, registry=p)
    assert pumped_run["A"][-1] > 0


def test_required_parameters_includes_callbacks_and_scalars_but_not_time():
    p = ParameterRegistry()
    site = SpaceRegistry().add("Q", ("g", "e"))
    omega = p.declare("Omega", "amplitude", time_dependent=True)
    r = p.declare("r", "rate")
    model = (Node(site, ports=("out",))
             .add_decay("out", source=1, target=0, rate=r)
             .add_drive(lower="g", upper="e", amplitude=omega)
             .compile())

    assert set(model.required_parameters) == {omega, r}
    assert p.t not in model.required_parameters

    with pytest.raises(ValueError, match="Omega"):
        simulate(model, {"Q": 0}, [0, 1], values={r: 1}, registry=p)


def test_invalid_efficiency_callback_rejected_even_for_upstream_only_closure():
    sites = SpaceRegistry()
    a, b = [sites.add(name, ("g", "e")) for name in "AB"]
    p = ParameterRegistry()
    eta = p.declare("eta", "efficiency")
    pair = cascade(
        Node(a, ports=("line",)).add_decay("line", source=1, target=0, rate=1),
        Node(b, ports=("line",)).add_decay("line", source=1, target=0, rate=1),
        efficiency=eta,
    )
    upstream = close_moments(pair, a.projector(1))

    assert not upstream.required_parameters
    run = simulate(upstream, {"A": 1, "B": 0}, [0, 1])
    assert eta in run.diagnostics["unchecked_parameters"]
    with pytest.raises(ValueError, match=r"(?i)eta|efficiency|\[0, 1\]"):
        simulate(upstream, {"A": 1, "B": 0}, [0, 1],
                 values={eta: lambda t: 3}, registry=p)


def test_constant_frequency_rejects_time_dependence_but_envelopes_are_free():
    p = ParameterRegistry()
    site = SpaceRegistry().add("Q", ("g", "e"))
    omega = p.declare("omega", "frequency")
    driven = Node(site).add_drive(lower=0, upper=1, amplitude=1, frequency=omega)

    for bad in (2 * p.t, lambda t: 2 * t):
        with pytest.raises(ValueError, match=r"(?i)omega|constant|frequency|depend"):
            to_qutip(driven, {omega: bad}, registry=p, dynamic=True)

    amplitude = p.declare("Omega", "amplitude", time_dependent=True)
    tau = p.declare("tau", "time")
    driven = Node(site).add_drive(lower=0, upper=1, amplitude=amplitude)
    symbolic = to_qutip(
        driven,
        {amplitude: sp.exp(-(p.t / tau) ** 2), tau: 1},
        registry=p,
        dynamic=True,
    )
    callable_bound = to_qutip(
        driven,
        {amplitude: lambda t: np.exp(-t ** 2)},
        registry=p,
        dynamic=True,
    )
    assert isinstance(symbolic.H, qt.QobjEvo)
    for t in (0.0, 0.5, 1.0):
        np.testing.assert_allclose(
            symbolic.H(t).full(), callable_bound.H(t).full()
        )


def test_derivative_of_callable_parameter_has_explicit_error():
    p = ParameterRegistry()
    site = SpaceRegistry().add("Q", ("g", "e"))
    omega = p.declare("Omega", "amplitude", time_dependent=True)
    node = Node(site).add_drive(
        lower=0, upper=1, amplitude=sp.Derivative(omega, p.t)
    )

    with pytest.raises(
        ValueError,
        match=(r"(?i)(?:derivative|differentiat).*(?:callable|callback)"
               r"|(?:callable|callback).*(?:derivative|differentiat)"),
    ):
        to_qutip(node, {omega: lambda t: np.sin(t)}, registry=p, dynamic=True)


def test_registry_aliases_resolve_fixed_and_callable_values():
    p = ParameterRegistry()
    site = SpaceRegistry().add("Q", ("g", "e"))
    rate = p.declare("gamma", "rate")
    alias = p.declare("alias_gamma", "rate")
    node = Node(site, ports=("out",)).add_decay(
        "out", source=1, target=0, rate=rate
    )
    times = np.linspace(0, 2, 41)

    constant = simulate(
        node, {"Q": 1}, times, outputs="out",
        values={rate: alias, alias: 2}, registry=p,
    )
    changing = simulate(
        node, {"Q": 1}, times, outputs="out",
        values={rate: alias, alias: lambda t: 2 * t}, registry=p,
    )
    np.testing.assert_allclose(
        constant["out"], 2 * np.exp(-2 * times), atol=2e-7
    )
    np.testing.assert_allclose(
        changing["out"], 2 * times * np.exp(-times ** 2), atol=2e-7
    )


def test_network_parameters_and_readout_only_coefficient():
    from cascqn import QuantumNetwork

    p = ParameterRegistry()
    site = SpaceRegistry().add("Q", ("g", "e"))
    omega = p.declare("Omega", "amplitude", time_dependent=True)
    node = Node(site, ports=("out",)).add_drive(lower=0, upper=1, amplitude=omega)
    model = QuantumNetwork(node).compile()
    assert model.required_parameters == {omega}
    moments = close_moments(model, site.projector(1))
    assert moments.required_parameters == {omega}
    factor = sp.Symbol("scale")
    run = simulate(moments, {"Q": 1}, [0, 1], values={omega: 0, factor: 3},
                   observables={"weighted": factor*site.projector(1)})
    assert run.diagnostics["required_parameters"] == {omega, factor}
    np.testing.assert_allclose(run["weighted"], 3)
