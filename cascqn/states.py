"""Initial preparations shared by the QuTiP and SciPy solvers."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import sympy as sp

from . import qnet as q
from .spaces import LocalBasis, TensorSpace


@dataclass(frozen=True)
class _Preparation:
    terms: tuple
    coherent: bool


def superposition(*terms):
    """Normalized coherent sum of (complex amplitude, ket specification) pairs."""
    if not terms:
        raise ValueError("A superposition needs at least one term")
    return _Preparation(tuple(terms), True)


def mixture(*terms):
    """Incoherent mixture of (probability, state specification) pairs."""
    if not terms:
        raise ValueError("A mixture needs at least one term")
    probabilities = np.asarray([float(p) for p, _ in terms])
    if (not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or abs(probabilities.sum() - 1) > 1e-10):
        raise ValueError("Mixture probabilities must be nonnegative and sum to one")
    return _Preparation(tuple(terms), False)


def _levels(space, spec):
    if set(spec) != set(space.ids):
        raise ValueError(f"Specify one level for every site {space.ids}")
    return tuple(LocalBasis(hs, hs.label)._level(spec[hs.label])
                 for hs in space.full_space.local_factors)


def _density(state):
    return np.outer(state, state.conj()) if state.ndim == 1 else state


def _ket_vector(ket):
    """Convert finite basis kets without requiring QuTiP in the SciPy backend."""
    if isinstance(ket, q.BasisKet):
        v = np.zeros(ket.space.dimension, dtype=complex)
        v[ket.index] = 1
        return v
    if isinstance(ket, q.TensorKet):
        v = np.ones(1, dtype=complex)
        for factor in ket.operands:
            v = np.kron(v, _ket_vector(factor))
        return v
    if isinstance(ket, q.KetPlus):
        return sum(_ket_vector(term) for term in ket.operands)
    if isinstance(ket, q.ScalarTimesKet):
        return complex(ket.coeff) * _ket_vector(ket.term)
    raise TypeError("Expected a finite sum of product basis kets")


def _state_array(space: TensorSpace, spec, values):
    """Return a normalized vector or density matrix. Never reorder input arrays."""
    d = space.dimension
    if isinstance(spec, Mapping):
        labels = _levels(space, spec)
        index = 0
        for hs, level in zip(space.full_space.local_factors, labels):
            index = index * hs.dimension + hs.basis_labels.index(level)
        vec = np.zeros(d, dtype=complex)
        vec[index] = 1
        return vec
    if isinstance(spec, _Preparation):
        total = np.zeros(d if spec.coherent else (d, d), dtype=complex)
        for scale, term in spec.terms:
            state = _state_array(space, term, values)
            if spec.coherent and state.ndim != 1:
                raise ValueError("Superpositions require pure kets")
            total += complex(scale) * (state if spec.coherent else _density(state))
        if spec.coherent:
            norm = np.linalg.norm(total)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError("Superposition must have a finite nonzero norm")
            total /= norm
        return total

    if isinstance(spec, (q.Operator, q.State)):
        if isinstance(spec, q.State) and (isinstance(spec, q.Bra)
                                         or spec.space != space.full_space):
            raise ValueError("Expected a ket on the full model space")
        spec = spec.substitute(dict(values)) if values else spec
        if isinstance(spec, q.Operator):
            spec = space.matrix(spec)
        else:
            spec = _ket_vector(spec)
    if hasattr(spec, "full") and hasattr(spec, "dims"):
        dims = [hs.dimension for hs in space.full_space.local_factors]
        if not (spec.isket or spec.isoper) or spec.dims[0] != dims or (
                spec.isoper and spec.dims[1] != dims):
            raise ValueError(f"Initial Qobj must have tensor dimensions {dims}")
        spec = spec.full()
    if isinstance(spec, sp.MatrixBase):
        spec = spec.subs(values)
    array = np.asarray(spec, dtype=complex)
    if not np.isfinite(array).all():
        raise ValueError("Initial state must be finite")
    if array.shape in ((d,), (d, 1)):
        if abs(np.linalg.norm(array) - 1) > 1e-9:
            raise ValueError("Initial ket must have unit norm")
        return array.reshape(d)
    if array.shape != (d, d):
        raise ValueError(f"Expected a length-{d} ket or {d} x {d} density matrix")
    if not np.allclose(array, array.conj().T, rtol=0, atol=1e-10):
        raise ValueError("Density matrix must be Hermitian")
    if abs(np.trace(array) - 1) > 1e-9:
        raise ValueError("Density matrix must have unit trace")
    # Boundary states can acquire a small negative eigenvalue on integration.
    # Match the default ODE tolerance without projecting the supplied state.
    if np.linalg.eigvalsh(array).min() < -1e-8:
        raise ValueError("Density matrix must be positive semidefinite")
    return array


def _qutip_state(space, spec, values):
    import qutip as qt

    array = _state_array(space, spec, values)
    dims = [hs.dimension for hs in space.full_space.local_factors]
    return qt.Qobj(array, dims=[dims, dims if array.ndim == 2 else [1] * len(dims)])
