"""Time-dependent fields, drives, decay rates, scattering and detectors."""

import numpy as np
import pytest
import sympy as sp

from cascqn import (Node, ParameterRegistry, SampledPulse, SpaceRegistry, cascade,
                    close_moments, simulate, to_qutip)

qt = pytest.importorskip("qutip")


@pytest.fixture
def setup():
    p = ParameterRegistry()
    site = SpaceRegistry().add("Q", ("g", "e"))
    return p, site


def test_complex_iq_envelope_and_observable(setup):
    p, site = setup
    w = p.declare("Omega", "amplitude", time_dependent=True)
    atom = Node(site).add_drive(lower=0, upper=1, amplitude=w)
    signal = lambda t: 2j * np.sin(t)
    numeric = to_qutip(atom, {w: signal}, registry=p, dynamic=True)
    assert isinstance(numeric.H, qt.QobjEvo)
    assert numeric.H(0).norm() == 0
    assert numeric.H(0.5).isherm
    t = np.linspace(0, np.pi, 101)
    obs = sp.exp(sp.I*p.t) * site.sigma(0, 1)
    result = simulate(numeric, {"Q": 0}, t, observables={"x": obs}, store_states=True)
    angle = 1 - np.cos(t)
    np.testing.assert_allclose(result["x"], np.exp(1j*t)*np.sin(angle)*np.cos(angle), atol=3e-7)
    np.testing.assert_allclose(result.expect(obs), result["x"], atol=1e-9)
    with pytest.raises(ValueError, match="Unbound.*Omega"):
        simulate(atom, {"Q": 0}, t)


def test_carrier_and_symbolic_substitution(setup):
    p, site = setup
    field = p.declare("omega", "amplitude", time_dependent=True)
    width = p.declare("width", "time")
    atom = Node(site).add_drive(lower=0, upper=1, amplitude=field, frequency=3)
    numeric = to_qutip(atom, {field: sp.exp(-(p.t/width)**2), width: 2}, registry=p, dynamic=True)
    for t in (0, 0.5, 2):
        np.testing.assert_allclose(numeric.H(t).full(), np.exp(-(t/2)**2)*np.cos(3*t)*qt.sigmax().full())


def test_one_time_varying_jump_contains_all_terms_and_measures_the_field(setup):
    p, site = setup
    g = p.declare("gamma", "rate", time_dependent=True)
    single = Node(site, ports=("line",)).add_decay("line", source=1, target=0, rate=g)
    numeric = to_qutip(single, {g: lambda t: 2*t}, dynamic=True, registry=p)
    assert len(numeric.c_ops) == 1
    assert isinstance(numeric.c_ops[0], qt.QobjEvo)
    assert numeric.c_ops[0](0).norm() == 0
    times = np.linspace(0, 2, 71)
    result = simulate(numeric, {"Q": 1}, times, outputs="line", store_states=True)
    np.testing.assert_allclose(result["line"], 2*times*np.exp(-times**2), atol=2e-7)
    np.testing.assert_allclose(result.expect(site.projector(1)), np.exp(-times**2), atol=2e-7)
    with pytest.raises(ValueError, match="nonnegative"):
        to_qutip(single, {g: lambda t: -1}, dynamic=True).c_ops[0](1)


def test_dynamic_phase_and_coherent_input_on_two_sites():
    reg, p = SpaceRegistry(), ParameterRegistry()
    a, b = [reg.add(k, ("g", "e")) for k in "AB"]
    phase = p.declare("phi", "phase", time_dependent=True)
    field = p.declare("beta", "field_amplitude", time_dependent=True)
    pair = cascade(Node(a, ports=("line",)), Node(b, ports=("line",)),
                   phase=phase, input_amplitude=field)
    numeric = to_qutip(pair, {phase: 2*p.t, field: lambda t: 2*t}, dynamic=True, registry=p)
    expected = qt.tensor(qt.qeye(2), qt.qeye(2))
    assert numeric.output_operators["B.line"](1) == 2*np.exp(2j) * expected
    assert numeric.flux("B.line")(1) == 4*expected


@pytest.mark.parametrize("kind", ["linear", "previous"])
def test_sampled_pulses_interpolation_and_zero_padding(setup, kind):
    p, site = setup
    field = p.declare("omega", "amplitude", time_dependent=True)
    node = Node(site).add_drive(lower=0, upper=1, amplitude=field)
    wave = SampledPulse([0, 1, 2], [0, np.pi, 0], kind=kind)
    assert wave(-0.5) == wave(2.5) == 0
    assert wave(0.5) == (np.pi/2 if kind == "linear" else 0)
    assert wave(1) == np.pi
    run = simulate(node, {"Q": 0}, np.linspace(0, 2, 81), values={field: wave},
                   observables={"P": site.projector(1)}, options={"max_step": 0.005})
    assert run["P"][-1] == pytest.approx(1, abs=2e-6)
    with pytest.raises(ValueError, match="sample"):
        SampledPulse([0, 1], [1])
    with pytest.raises(ValueError, match="increasing"):
        SampledPulse([0, 0], [1, 2])


@pytest.mark.parametrize("kind", ["linear", "previous"])
def test_short_pi_pulse_between_requested_output_times(setup, kind):
    p, site = setup
    field = p.declare("omega", "amplitude", time_dependent=True)
    atom = Node(site).add_drive(lower=0, upper=1, amplitude=field)
    population = site.projector(1)
    pulse = SampledPulse([0.401, 0.411, 0.421], [0, 100*np.pi, 0], kind=kind)
    for model in (atom, close_moments(atom, [population])):
        run = simulate(model, {"Q": 0}, [0, 1], values={field: pulse},
                       observables={"P": population})
        assert run["P"][-1] == pytest.approx(1, abs=2e-6)


def test_unphysical_payloads_and_unknown_time(setup):
    p, site = setup
    w = p.declare("w", "amplitude", time_dependent=True)
    node = Node(site).add_drive(lower=0, upper=1, amplitude=w)
    with pytest.raises(ValueError, match="Non-finite"):
        to_qutip(node, {w: lambda t: np.nan}, dynamic=True).H(0.5)
    with pytest.raises(ValueError, match="freeze"):
        simulate(node, {"Q": 1}, [0, 1], values={p.t: 0})
