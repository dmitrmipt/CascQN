"""Sparse integration of closed moment equations, independent of QuTiP."""

from collections.abc import Mapping

import numpy as np

from . import qnet as q
from ._coefficients import Bindings
from ._dependencies import dependencies
from .moments import MomentValues, _check_projectors, _coordinates
from .pulses import _edges, _max_step, _segments
from .results import SimulationResult
from .states import _Preparation, _levels, _state_array


def _initial(system, spec, bindings):
    space = system.model.space
    if isinstance(spec, Mapping):
        if isinstance(spec, MomentValues) or set(spec) == set(system.moments):
            values = (spec.ordered(system) if isinstance(spec, MomentValues)
                      else [spec[key] for key in system.moments])
            data = [bindings.coefficient(value) for value in values]
            if any(callable(v) for v in data):
                raise ValueError("Initial moments must be numerical constants")
            return np.asarray(data, dtype=complex)
        # For a product state each matrix unit can be evaluated locally,
        # without materializing even a length-D state vector.
        levels = dict(zip(space.ids, _levels(space, spec)))

        def mean(op):
            factors = op.operands if isinstance(op, q.OperatorTimes) else (op,)
            return all(part.j == part.k == levels[part.space.label] for part in factors)
        return np.asarray([mean(op) for op in system.operators], dtype=complex)
    if isinstance(spec, _Preparation) and not spec.coherent:
        return sum(float(p) * _initial(system, item, bindings) for p, item in spec.terms)

    state = _state_array(space, spec, bindings.fixed)

    # Each closure term has at most one matrix unit per site. In the
    # spectator factors bra and ket indices must agree.
    dims = tuple(hs.dimension for hs in space.full_space.local_factors)
    axes = {name: i for i, name in enumerate(space.ids)}
    tensor = state.reshape(dims * state.ndim)

    def average(op):
        row, col = [slice(None)] * len(dims), [slice(None)] * len(dims)
        factors = op.operands if isinstance(op, q.OperatorTimes) else (op,)
        for part in factors:
            axis = axes[part.space.label]
            row[axis], col[axis] = part.index_j, part.index_k
        if state.ndim == 1:
            return np.vdot(tensor[tuple(row)], tensor[tuple(col)])
        # Tr(rho |j><k|) = sum_s rho[k,s; j,s]. Repeated axis labels
        # take the diagonal of the view without reshaping it into a copy.
        labels = list(range(len(dims) - len(factors)))
        return np.einsum(tensor[tuple(col + row)], labels + labels, [])

    return np.asarray([average(op) for op in system.operators], dtype=complex)


def _system_matrix(system, bindings):
    """Compile the augmented sparse generator for [m, 1], including affine b."""
    from scipy.sparse import csr_matrix

    n = len(system.operators)
    entries = dict(system.A.todok())
    entries.update({(i, n): v for (i, _), v in system.b.todok().items()})
    items = sorted(entries.items())
    rows, cols, data = [], [], []
    changing = {}
    for (i, j), expr in items:
        coeff = bindings.coefficient(expr)
        rows.append(i)
        cols.append(j)
        if callable(coeff):
            changing.setdefault(coeff, []).append(len(data))
            coeff = 0
        data.append(coeff)
    # Sorted, unique entries ensure CSR data positions coincide with our list.
    matrix = csr_matrix((data, (rows, cols)), shape=(n + 1, n + 1), dtype=complex)
    return matrix, changing


def _integrate(system, initial, times, values, registry, obs, ports, settings, breakpoints,
               validation_times):
    from scipy.integrate import solve_ivp
    from scipy.sparse.linalg import expm_multiply

    source = system.model
    space = source.space
    readouts = [*obs.values(), *(source.flux(name) for name in ports)]
    required = system.required_parameters | dependencies(system.time, *readouts)
    bindings = Bindings(source, values, registry, system.time, dynamic=True, required=required)
    edges, one_sided = _edges(times, bindings.values, breakpoints)
    samples = np.union1d(times, edges)
    if validation_times is not None:
        samples = np.union1d(samples, validation_times)
    bindings.validate(samples)
    vector = np.append(_initial(system, initial, bindings), 1.0 + 0j)
    if settings.pop("strict_bounds", False):
        _check_projectors(system.operators, vector[:-1])
    matrix, changing = _system_matrix(system, bindings)
    index = {op: i for i, op in enumerate(system.operators)}
    index[q.IdentityOperator] = len(index)

    def expansion(op):
        parts = []
        for term, coefficient in _coordinates(source, op).items():
            if term not in index:
                raise ValueError(f"{term} is outside this closure. Rebuild with close_moments()")
            parts.append((index[term], bindings.coefficient(coefficient)))
        return parts

    requested = {name: expansion(op) for name, op in obs.items()}
    requested.update({name: expansion(source.flux(name)) for name in ports})
    elapsed = times - times[0]
    steps = np.diff(times)
    uniform = np.allclose(steps, steps[0], rtol=1e-12, atol=0)
    requested_method = method = settings.pop("method", "auto")
    if method == "auto":
        if changing or settings:
            method = "DOP853"
        elif uniform and len(vector) <= 64:
            method = "expm"
        else:
            method = "expm_multiply"
    if method in ("expm", "expm_multiply"):
        if changing or settings:
            raise ValueError("Matrix exponentials require constant coefficients and no ODE options")
        if method == "expm" and uniform:
            # For small closures reuse one propagator rather than launching
            # a sparse exponential for every requested time interval.
            from scipy.linalg import expm
            dt = elapsed[-1] / (len(times) - 1)
            step = expm(matrix.toarray() * dt)
            data = np.empty((len(vector), len(times)), dtype=complex)
            data[:, 0] = vector
            for i in range(1, len(times)):
                data[:, i] = step @ data[:, i-1]
            solver = "scipy.expm"
        elif uniform:
            data = expm_multiply(matrix, vector, start=0, stop=elapsed[-1], num=len(times)).T
            solver = "scipy.expm_multiply"
        else:
            # The augmented generator is constant. Propagate the previous
            # column by the local interval instead of restarting at t0.
            data = np.empty((len(vector), len(times)), dtype=complex, order="F")
            data[:, 0] = vector
            for i, dt in enumerate(steps, start=1):
                data[:, i] = expm_multiply(matrix * dt, data[:, i-1])
            solver = "scipy.expm_multiply"
        raw = data
        segments = [raw]
    else:
        def rhs(t, y):
            if one_sided:
                t = min(hi, max(lo, t))
            for func, positions in changing.items():
                matrix.data[positions] = func(t)
            return matrix @ y

        settings.setdefault("rtol", 1e-9)
        settings.setdefault("atol", 1e-11)
        if changing:
            settings.setdefault("max_step", _max_step(times, bindings.values))
        segments, chunks = [], []
        for grid, keep, (lo, hi) in _segments(times, edges):
            raw = solve_ivp(rhs, (grid[0], grid[-1]), vector, method=method,
                            t_eval=grid, **settings)
            if not raw.success or raw.y.shape[1] != len(grid):
                raise RuntimeError(f"Incomplete integration: {raw.message}")
            segments.append(raw)
            chunks.append(raw.y[:, keep])
            vector = raw.y[:, -1]
        data = np.concatenate(chunks, axis=1) if len(chunks) > 1 else raw.y
        solver = f"scipy.solve_ivp/{method}"

    data.flags.writeable = False

    def series(parts):
        values = np.zeros(len(times), dtype=complex)
        for row, factor in parts:
            weights = np.asarray([factor(t) for t in times]) if callable(factor) else factor
            values += weights * data[row]
        return np.real_if_close(values, tol=1000)

    def evaluate(op, is_output):
        return series(expansion(source.flux(op) if is_output else op))

    diagnostics = {"sites": space.ids, "dimension": space.dimension,
                   "required_parameters": required,
                   "unchecked_parameters": frozenset(bindings.unchecked),
                   "binding_checks": len(samples),
                   "method_requested": requested_method,
                   "method_used": "expm_multiply" if solver == "scipy.expm_multiply" else method,
                   "affine_error": float(np.max(np.abs(data[-1] - 1))),
                   "breakpoints": tuple(edges[1:-1]),
                   "variables": len(system.operators), "nonzero_entries": matrix.nnz,
                   "options": {"method": method, **settings}}
    return SimulationResult(
        system, times, bindings.values, {key: series(requested[key]) for key in obs},
        {key: series(requested[key]) for key in ports}, solver, diagnostics, raw=raw,
        raw_segments=tuple(segments), moment_values=data[:-1], _evaluate=evaluate,
    )
