"""Hermiticity validation for time-dependent Hamiltonians."""

import numpy as np
import pytest
import sympy as sp

from cascqn import (ParameterRegistry, SpaceRegistry, TensorSpace, simulate,
                    to_qutip, qnet as q)

qt = pytest.importorskip("qutip")

TIMES = [0, 0.5, 1]


def _site():
    return SpaceRegistry().add("Q", ("g", "e"))


def _compile_slh(site, parameters, hamiltonian, values=None):
    return to_qutip(
        q.SLH([[1]], [[0]], hamiltonian),
        values,
        space=TensorSpace(site.hs),
        time=parameters.t,
        dynamic=True,
    )


def _complex_drive(site, parameters):
    omega = parameters.declare("Omega", "amplitude", time_dependent=True)
    hamiltonian = (
        omega * site.sigma(0, 1)
        + sp.conjugate(omega) * site.sigma(1, 0)
    )
    return _compile_slh(
        site,
        parameters,
        hamiltonian,
        {omega: lambda t: (1 + 2j) * np.cos(t)},
    )


@pytest.mark.parametrize("offset", [0, 1])
def test_non_hermitian_dynamic_hamiltonian_rejected(offset):
    site = _site()
    p = ParameterRegistry()
    numeric = _compile_slh(site, p, (offset + sp.I*p.t) * site.projector("e"))
    assert isinstance(numeric.H, qt.QobjEvo)
    assert numeric.H(0).isherm
    with pytest.raises(ValueError, match="Hermitian.*t=0.5"):
        simulate(numeric, {"Q": "e"}, TIMES)


def test_complex_drive_preserves_trace_and_absolute_time():
    site = _site()
    pe = site.projector("e")
    numeric = _complex_drive(site, ParameterRegistry())
    times = np.linspace(0.0, 1.0, 11)
    observables = {"Pe": pe}
    whole = simulate(numeric, {"Q": "g"}, times, observables=observables)
    left = simulate(numeric, {"Q": "g"}, times[:6], observables=observables)
    assert left.states is None
    right = simulate(
        numeric, left.final_state, times[5:], observables=observables
    )
    np.testing.assert_allclose(right["Pe"], whole["Pe"][5:], atol=1e-7)
    np.testing.assert_allclose(right["Pe"][0], left["Pe"][-1], atol=1e-7)
    assert whole.diagnostics["hamiltonian_checks"] == len(times)
    assert whole.diagnostics["trace_error"] < 1e-8
    assert whole.final_state.isherm


def test_final_trace_is_checked_even_if_validation_samples_miss_defect():
    site = _site()
    p = ParameterRegistry()
    numeric = _compile_slh(site, p, sp.I*p.t*(1-p.t)*site.projector("e"))
    with pytest.raises(ValueError, match="Trace error"):
        simulate(numeric, {"Q": "e"}, [0, 1])
