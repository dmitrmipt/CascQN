"""Breakpoint segmentation for sampled pulses and time discontinuities."""

import numpy as np
import pytest

from cascqn import (Node, ParameterRegistry, SampledPulse, SpaceRegistry,
                    close_moments, simulate)

qt = pytest.importorskip("qutip")


@pytest.fixture
def drive():
    p = ParameterRegistry()
    site = SpaceRegistry().add("Q", ("g", "e"))
    field = p.declare("omega", "amplitude", time_dependent=True)
    atom = Node(site).add_drive(lower=0, upper=1, amplitude=field)
    return p, site, field, atom


def expected_real_population(times, jump):
    elapsed = np.where(times < jump, times, jump + 2 * (times - jump))
    return np.sin(0.5 * elapsed) ** 2


@pytest.mark.parametrize("use_moments", [False, True])
@pytest.mark.parametrize("breaks", [
    [0.5],
    (0.5,),
    np.array([0.5]),
    [0.0, 0.5, 1.0],
])
def test_accepts_breakpoint_sequences(drive, use_moments, breaks):
    p, site, field, atom = drive
    population = site.projector(1)
    model = close_moments(atom, [population]) if use_moments else atom
    pulse = SampledPulse([0, 0.5, 1], [1, 2, 2], kind="previous")
    times = np.linspace(0, 1, 21)
    run = simulate(model, {"Q": 0}, times, values={field: pulse},
                   observables={"P": population}, breakpoints=breaks)
    np.testing.assert_array_equal(run.times, times)
    np.testing.assert_allclose(run["P"], expected_real_population(times, 0.5),
                               atol=2e-6)


@pytest.mark.parametrize("bad", [
    [0.5, 0.25],
    [0.5, 0.5],
    [np.nan],
    [np.inf],
    [0.5 + 0.1j],
    0.5,
    [[0.5]],
    "0.5",
])
def test_rejects_bad_breakpoints(drive, bad):
    p, site, field, atom = drive
    pulse = SampledPulse([0, 1], [1, 1], kind="previous")
    with pytest.raises(ValueError, match="[Bb]reakpoint"):
        simulate(atom, {"Q": 0}, [0, 1], values={field: pulse},
                 breakpoints=bad)


@pytest.mark.parametrize("use_moments", [False, True])
def test_sparse_output_segments_internally(drive, use_moments):
    p, site, field, atom = drive
    population = site.projector(1)
    model = close_moments(atom, [population]) if use_moments else atom
    pulse = SampledPulse([0, 0.5, 1], [1, 2, 2], kind="previous")
    run = simulate(model, {"Q": 0}, [0, 1], values={field: pulse},
                   observables={"P": population}, breakpoints=[0.5])
    assert run.times.tolist() == [0.0, 1.0]
    assert run["P"].shape == (2,)
    assert run["P"][0] == pytest.approx(0, abs=1e-12)
    assert run["P"][-1] == pytest.approx(np.sin(0.5 * 1.5) ** 2, abs=2e-6)


@pytest.mark.parametrize("use_moments", [False, True])
def test_shifted_start_keeps_absolute_times_and_pulse_times(drive, use_moments):
    p, site, field, atom = drive
    population = site.projector(1)
    model = close_moments(atom, [population]) if use_moments else atom
    pulse = SampledPulse([2.0, 2.5, 3.0], [1, 2, 2], kind="previous")
    run = simulate(model, {"Q": 0}, [2.0, 3.0], values={field: pulse},
                   observables={"P": population}, breakpoints=pulse.times)
    np.testing.assert_array_equal(run.times, [2.0, 3.0])
    assert run["P"][-1] == pytest.approx(np.sin(0.5 * 1.5) ** 2, abs=2e-6)


@pytest.mark.parametrize("use_moments", [False, True])
def test_complex_drive_with_discontinuity(drive, use_moments):
    p, site, field, atom = drive
    population = site.projector(1)
    model = close_moments(atom, [population]) if use_moments else atom
    pulse = SampledPulse([0, 0.5, 1], [2j, 4j, 4j], kind="previous")
    run = simulate(model, {"Q": 0}, [0, 1], values={field: pulse},
                   observables={"P": population}, breakpoints=[0.5])
    assert run["P"][-1] == pytest.approx(np.sin(1.5) ** 2, abs=2e-6)


def test_final_only_storage_with_breakpoints(drive):
    p, site, field, atom = drive
    pulse = SampledPulse([0, 0.5, 1], [1, 2, 2], kind="previous")
    options = dict(values={field: pulse}, breakpoints=[0.5],
                   observables={"P": site.projector(1)})
    full = simulate(atom, {"Q": 0}, [0, 1], store_states=True, **options)
    final = simulate(atom, {"Q": 0}, [0, 1], store_states=False, **options)
    assert full.states is not None and len(full.states) == 2
    assert final.states is None
    assert final.times.tolist() == [0.0, 1.0]
    assert (final.final_state - full.final_state).norm() < 1e-12
    assert final.final_state.tr() == pytest.approx(1)
    np.testing.assert_allclose(final["P"], full["P"], atol=1e-12)
    np.testing.assert_allclose(full.expect(site.projector(1)), full["P"], atol=1e-12)
    with pytest.raises(ValueError, match="store_states"):
        final.expect(site.projector(1))


@pytest.mark.parametrize("use_moments", [False, True])
def test_no_repeated_timestamps(drive, use_moments):
    p, site, field, atom = drive
    population = site.projector(1)
    model = close_moments(atom, [population]) if use_moments else atom
    pulse = SampledPulse([0, 0.25, 0.5, 1], [1, 2, 2, 2], kind="previous")
    times = [0.0, 0.25, 0.5, 1.0]
    run = simulate(model, {"Q": 0}, times, values={field: pulse},
                   observables={"P": population},
                   breakpoints=[0.0, 0.25, 0.5, 1.0])
    np.testing.assert_array_equal(run.times, times)
    assert len(set(run.times)) == len(run.times) == len(run["P"]) == 4
    if not use_moments:
        stored = simulate(atom, {"Q": 0}, times, values={field: pulse},
                          observables={"P": population},
                          breakpoints=[0.0, 0.25, 0.5, 1.0], store_states=True)
        assert len(stored.states) == 4


@pytest.mark.parametrize("use_moments", [False, True])
def test_wrapped_pi_pulse_convergence_and_continuation(drive, use_moments):
    _, site, field, atom = drive
    pe = site.projector(1)
    model = close_moments(atom, pe) if use_moments else atom
    pulse = SampledPulse([0.401, 0.411, 0.421], [0, 100*np.pi, 0], kind="previous")
    kwargs = dict(values={field: lambda t: pulse(t)}, observables={"P": pe},
                  breakpoints=pulse.times)
    for step in (None, 0.005, 0.0025):
        options = {} if step is None else {"max_step": step}
        run = simulate(model, {"Q": 0}, [0, 1], **kwargs, options=options)
        assert run["P"][-1] == pytest.approx(1, abs=1e-5)
        assert len(run.raw_segments) == 4
        if step:
            assert run.diagnostics["options"]["max_step"] == step
    direct = simulate(model, {"Q": 0}, [0, 1], values={field: pulse}, observables={"P": pe})
    assert direct.diagnostics["breakpoints"] == tuple(pulse.times)
    np.testing.assert_allclose(run["P"], direct["P"], atol=1e-6)
    if not use_moments:
        left = simulate(model, {"Q": 0}, [0, 0.416], **kwargs)
        right = simulate(model, left.final_state, [0.416, 1], **kwargs)
        assert right["P"][0] == pytest.approx(0.5, abs=1e-6)
        assert right["P"][-1] == pytest.approx(1, abs=1e-6)


@pytest.mark.parametrize("use_moments", [False, True])
def test_independent_microsecond_grids_no_sub_ulp_steps(drive, use_moments):
    _, site, field, atom = drive
    pe = site.projector(1)
    model = close_moments(atom, pe) if use_moments else atom
    times = np.linspace(0, 2e-6, 401)
    knots = np.linspace(0, 2e-6, 17)
    assert np.any(times[::25] != knots)
    pulse = SampledPulse(knots, np.full(17, np.pi/2e-6), kind="previous")
    run = simulate(model, {"Q": 0}, times, values={field: pulse}, observables={"P": pe})
    np.testing.assert_array_equal(run.times, times)
    np.testing.assert_allclose(run["P"], np.sin(np.pi*times/4e-6)**2, atol=2e-6)
