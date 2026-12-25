"""One entry point for state dynamics and closed systems of moments."""

from collections.abc import Mapping

import numpy as np

from .master import MasterEquation
from .moments import MomentSystem
from .node import Node
from .pulses import _edges, _max_step, _segments
from .qutip_backend import (DEFAULT_VALIDATION_BYTES, QuTiPEquation, QuTiPModel,
                            _validation_budget, _validation_grid, to_qutip)
from .results import SimulationResult, _requests, _time_grid


def simulate(model, initial, times, *, values=None, registry=None, observables=None,
             outputs=(), store_states=False, options=None, check_generator=True,
             breakpoints=None, validation_times=None,
             validation_max_bytes=DEFAULT_VALIDATION_BYTES):
    """Propagate from times[0], selecting the solver from the supplied model.

    Products use {site: level}. Kets, density matrices, mixtures and
    superpositions are accepted. Times are in seconds. For a MomentSystem,
    use options={'method': 'expm' or 'DOP853', ...} to override automatic
    method selection. Otherwise options are forwarded to QuTiP.
    Supply absolute breakpoints for discontinuous callbacks. For smooth
    narrow pulses use options={"max_step": ...} to specify the time scale.
    validation_times overrides the generator sampling grid. Coefficients
    are also checked at requested output times and segment boundaries.
    validation_max_bytes limits the estimated dense Choi workspace.
    """
    times = _time_grid(times)
    if validation_times is not None:
        validation_times = _validation_grid(validation_times)
        if validation_times[0] < times[0] or validation_times[-1] > times[-1]:
            raise ValueError("Validation grid must stay inside the simulation interval")
    obs, ports = _requests(observables, outputs)
    if options is not None and not isinstance(options, Mapping):
        raise TypeError("Solver options must be a mapping")
    settings = dict(options or {})
    if isinstance(model, MomentSystem):
        from .moment_solver import _integrate
        if store_states:
            raise ValueError("Moments alone do not provide a state history")
        return _integrate(model, initial, times, values, registry, obs, ports, settings,
                          breakpoints, validation_times)

    budget = 0
    if isinstance(model, (MasterEquation, QuTiPEquation)) and check_generator:
        budget = _validation_budget(model.space.dimension, validation_max_bytes)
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

    edges, one_sided = _edges(times, numeric.values, breakpoints)
    samples = np.union1d(times, edges)
    grid_checks = samples if validation_times is None else validation_times
    numeric._bindings.validate(np.union1d(samples, grid_checks))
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
            checks = numeric.validate(grid_checks, max_bytes=validation_max_bytes)
        solver = "qutip.liouvillian"
    else:
        h_checks = numeric.validate(grid_checks)
        h, jumps = numeric.H, numeric.c_ops
        solver = "qutip.mesolve"
    if any(isinstance(op, qt.QobjEvo) for op in [h, *jumps]):
        settings.setdefault("max_step", _max_step(times, numeric.values))
    if {"store_states", "store_final_state"} & settings.keys():
        raise ValueError("Use the store_states argument. The final state is always retained")
    settings.setdefault("rtol", 1e-8)
    settings.setdefault("atol", 1e-10)
    settings.setdefault("normalize_output", False)
    def restricted(op, grid):
        # Adaptive QuTiP integrators can evaluate beyond the requested endpoint.
        # Only the generator is one-sided. Detectors see the actual sample time.
        if not one_sided or not isinstance(op, qt.QobjEvo):
            return op
        lo, hi = np.nextafter(grid[[0, -1]], grid[[-1, 0]])
        return qt.QobjEvo(lambda t: op(min(hi, max(lo, t))))

    segments = []
    saved = []
    series = {name: [] for name in e_ops}
    for grid, keep in _segments(times, edges):
        result = qt.mesolve(restricted(h, grid), rho, grid,
                            c_ops=[restricted(j, grid) for j in jumps], e_ops=e_ops,
                            options={**settings, "store_final_state": True,
                                     "store_states": store_states})
        segments.append(result)
        rho = result.final_state
        if store_states:
            saved.extend(result.states[keep])
        for name in series:
            series[name].extend(result.e_data[name][keep])
    states = tuple(saved) if store_states else None

    def evaluate(op, is_output):
        operator = numeric.flux(op) if is_output else observable(op)
        if isinstance(operator, qt.QobjEvo):
            return np.asarray([qt.expect(operator(t), state) for t, state in zip(times, states)])
        return np.asarray(qt.expect(operator, states))

    trace_error = abs(result.final_state.tr() - 1)
    if (h_checks or checks) and (not np.isfinite(trace_error) or trace_error > 1e-6):
        raise ValueError(f"Trace error after integration: {trace_error:g}")
    diagnostics = {"sites": numeric.space.ids, "dimension": numeric.space.dimension,
                   "breakpoints": tuple(edges[1:-1]),
                   "validation_times": tuple(grid_checks[:checks + h_checks]),
                   "validation_estimated_bytes": budget,
                   "options": settings, "generator_checks": checks, "stats": result.stats,
                   "hamiltonian_checks": h_checks, "trace_error": trace_error}
    return SimulationResult(
        model, times, numeric.values, {name: np.asarray(series[name]) for name in obs},
        {name: np.asarray(series[name]) for name in ports}, solver, diagnostics,
        raw=result, raw_segments=tuple(segments), states=states, final_state=result.final_state,
        _evaluate=evaluate if store_states else None,
    )
