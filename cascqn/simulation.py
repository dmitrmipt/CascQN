"""One entry point for state dynamics and closed systems of moments."""

from collections.abc import Mapping

import numpy as np

from .moments import MomentSystem
from .node import Node
from .pulses import _max_step
from .qutip_backend import QuTiPEquation, QuTiPModel, to_qutip
from .results import SimulationResult, _requests, _time_grid


def simulate(model, initial, times, *, values=None, registry=None, observables=None,
             outputs=(), store_states=False, options=None, check_generator=True):
    """Propagate from times[0], selecting the solver from the supplied model.

    Products use {site: level}. Kets, density matrices, mixtures and
    superpositions are accepted. Times are in seconds. For a MomentSystem,
    use options={'method': 'expm' or 'DOP853', ...} to override automatic
    method selection. Otherwise options are forwarded to QuTiP.
    """
    times = _time_grid(times)
    obs, ports = _requests(observables, outputs)
    if options is not None and not isinstance(options, Mapping):
        raise TypeError("Solver options must be a mapping")
    settings = dict(options or {})
    if isinstance(model, MomentSystem):
        from .moment_solver import _integrate
        if store_states:
            raise ValueError("Moments alone do not provide a state history")
        return _integrate(model, initial, times, values, registry, obs, ports, settings)

    if isinstance(model, Node):
        model = model.compile()
    if isinstance(model, (QuTiPModel, QuTiPEquation)):
        if values is not None or registry is not None:
            raise ValueError("The supplied QuTiP model is already bound")
        numeric = model
    else:
        numeric = to_qutip(model, values, registry=registry, dynamic=True)

    import qutip as qt

    def observable(op):
        if isinstance(op, (qt.Qobj, qt.QobjEvo)):
            dims = [h.dimension for h in numeric.space.full_space.local_factors]
            if op.dims != [dims, dims]:
                raise ValueError(f"Observable must have tensor dimensions {dims}")
            return op
        return numeric.operator(op)

    numeric._bindings.validate(times)
    initial_state = numeric.state(initial)
    rho = initial_state.proj() if initial_state.isket else initial_state
    e_ops = {key: observable(op) for key, op in obs.items()}
    e_ops.update({name: numeric.flux(name) for name in ports})
    checks = h_checks = 0
    if isinstance(numeric, QuTiPEquation):
        # The supplied generator already includes all dissipative processes.
        # Its physical detector fields must not be applied a second time.
        h, jumps = numeric.generator, []
        if check_generator:
            checks = numeric.validate(times)
        solver = "qutip.liouvillian"
    else:
        h_checks = numeric.validate(times)
        h, jumps = numeric.H, numeric.c_ops
        solver = "qutip.mesolve"
    if any(isinstance(op, qt.QobjEvo) for op in [h, *jumps]):
        settings.setdefault("max_step", _max_step(times, numeric.values))
    if {"store_states", "store_final_state"} & settings.keys():
        raise ValueError("Use the store_states argument. The final state is always retained")
    settings.setdefault("rtol", 1e-8)
    settings.setdefault("atol", 1e-10)
    settings.setdefault("normalize_output", False)
    result = qt.mesolve(h, rho, times, c_ops=jumps, e_ops=e_ops,
                        options={**settings, "store_final_state": True,
                                 "store_states": store_states})
    states = tuple(result.states) if store_states else None

    def evaluate(op, is_output):
        operator = numeric.flux(op) if is_output else observable(op)
        if isinstance(operator, qt.QobjEvo):
            return np.asarray([qt.expect(operator(t), state) for t, state in zip(times, states)])
        return np.asarray(qt.expect(operator, states))

    trace_error = abs(result.final_state.tr() - 1)
    if (h_checks or checks) and (not np.isfinite(trace_error) or trace_error > 1e-6):
        raise ValueError(f"Trace error after integration: {trace_error:g}")
    diagnostics = {"sites": numeric.space.ids, "dimension": numeric.space.dimension,
                   "options": settings, "generator_checks": checks, "stats": result.stats,
                   "hamiltonian_checks": h_checks, "trace_error": trace_error}
    return SimulationResult(
        model, times, numeric.values, {name: np.asarray(result.e_data[name]) for name in obs},
        {name: np.asarray(result.e_data[name]) for name in ports}, solver, diagnostics,
        raw=result, states=states, final_state=result.final_state,
        _evaluate=evaluate if store_states else None,
    )
