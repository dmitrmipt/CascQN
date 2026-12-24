"""Build finite-level SLH components and transform their frequency references."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property

import sympy as sp

from . import qnet as q
from .parameters import _scalar
from .spaces import LocalBasis


def _real(value, name):
    value = _scalar(value)
    if value.is_real is not True:
        raise ValueError(f"{name} must be real, got {value}")
    return value


def _rate(value):
    value = _scalar(value)
    if value.is_nonnegative is not True:
        raise ValueError(f"Rate must be nonnegative, got {value}")
    return value


def _frequency(value, time):
    value = _real(value, "Frequency")
    if value.has(time):
        raise ValueError("Reference and carrier frequencies must be constant in time")
    return value


def _level_map(site, entries):
    """Normalize positions and labels while detecting duplicate aliases."""
    result = {}
    for key, value in entries.items():
        label = site._level(key)
        if label in result:
            raise ValueError(f"Duplicate value for level {label!r}")
        result[label] = value
    return result


def _clean(op):
    return op.expand().simplify_scalar()


def _port_names(ports):
    if isinstance(ports, str) or not isinstance(ports, Sequence):
        raise TypeError("Ports must be an ordered sequence of names")
    if any(not isinstance(p, str) or not p or p != p.strip() for p in ports):
        raise ValueError("Each port needs a non-empty name")
    if len(set(ports)) != len(ports):
        raise ValueError("Duplicate port name")
    return tuple(ports)


def _scattering(hs, ports, matrix):
    """Normalize the port matrix and check both unitarity identities.

    Only an inconclusive operator identity requires a local matrix expansion.
    Undecidable symbolic equalities leave the verification flag unset.
    """
    size = len(ports)
    if matrix is None:
        return q.Matrix(sp.eye(size)) * q.IdentityOperator, True
    matrix = matrix if isinstance(matrix, q.Matrix) else q.Matrix(matrix)
    if matrix.shape != (size, size):
        raise ValueError(f"Scattering matrix must have shape {(size, size)}")

    def element(value):
        if not isinstance(value, q.Operator):
            return _scalar(value) * q.IdentityOperator
        if not value.space.is_tensor_factor_of(hs):
            raise ValueError("Scattering operator acts outside the node")
        return value

    matrix = matrix.element_wise(element)
    verified = True
    for product in (matrix.H * matrix, matrix * matrix.H):
        for i in range(size):
            for j in range(size):
                residual = _clean(product[i, j] - (q.IdentityOperator if i == j else q.ZeroOperator))
                if residual == q.ZeroOperator:
                    continue
                entries = q.convert_to_sympy_matrix(residual, full_space=hs)
                for entry in entries:
                    zero = sp.simplify(entry).is_zero
                    if zero is False:
                        raise ValueError("Scattering matrix is not unitary")
                    if zero is None:
                        verified = False
    return matrix, verified


@dataclass(frozen=True)
class DriveTerm:
    """One raising term c exp(i frequency t) |upper><lower| and its adjoint."""

    drive_index: int
    transition: q.LocalSigma
    coefficient: sp.Expr
    frequency: sp.Expr

    def operator(self, time):
        term = self.coefficient * sp.exp(sp.I * self.frequency * time) * self.transition
        return term + term.dag()


@dataclass(frozen=True)
class NodeModel:
    """A snapshot of one node. The port order also indexes field references."""

    basis: LocalBasis
    time: sp.Symbol
    ports: tuple[str, ...]
    H0: q.Operator
    harmonics: tuple[DriveTerm, ...]
    scattering: q.Matrix
    couplings: tuple[q.Operator, ...]
    scattering_verified: bool
    level_frequencies: tuple[sp.Expr, ...]
    field_frequencies: tuple[sp.Expr, ...]
    discarded: tuple[DriveTerm, ...] = ()

    @cached_property
    def H_drive(self):
        return sum((term.operator(self.time) for term in self.harmonics), q.ZeroOperator)

    @cached_property
    def slh(self) -> q.SLH:
        """The ordinary QNET triple. Zero couplings retain their port indices."""
        column = [[op] for op in self.couplings] if self.ports else sp.zeros(0, 1)
        return q.SLH(self.scattering, column, self.H0 + self.H_drive)

    def coupling(self, port: str) -> q.Operator:
        if port not in self.ports:
            raise KeyError(f"Unknown port {port!r}")
        return self.couplings[self.ports.index(port)]

    def in_frame(self, levels: Mapping, *, fields: Mapping | None = None) -> "NodeModel":
        """Apply *relative* diagonal rotations to the system and named fields.

        For U_ii = exp(i r_i t), D_pp = exp(i f_p t), transform
        H -> U H U† + i dU/dt U†, L -> D U L U†, S -> D U S U† D†.
        Omitted frequencies are zero. No harmonics are removed here.
        """
        levels = _level_map(self.basis, levels)
        fields = {} if fields is None else fields
        for port in fields:
            if port not in self.ports:
                raise KeyError(f"Unknown port {port!r}")
        r = {i: _frequency(levels.get(i, 0), self.time) for i in self.basis.levels}
        f = tuple(_frequency(fields.get(p, 0), self.time) for p in self.ports)
        h0 = self.H0
        # I + sum (exp(i r_i t) - 1) P_i leaves unspecified levels untouched.
        u = q.IdentityOperator
        for level, rate in r.items():
            if rate != 0:
                proj = self.basis.projector(level)
                h0 -= rate * proj
                u += (sp.exp(sp.I * rate * self.time) - 1) * proj

        def rotate(op, field_shift):
            if op.space != q.TrivialSpace:
                op = u * op * u.dag()
            return _clean(sp.exp(sp.I * field_shift * self.time) * op)

        def shift(term):
            op = term.transition
            freq = sp.simplify(term.frequency + r[op.j] - r[op.k])
            return replace(term, frequency=freq)

        scattering = self.scattering
        if self.ports:
            scattering = q.Matrix([
                [rotate(self.scattering[i, j], fi - fj) for j, fj in enumerate(f)]
                for i, fi in enumerate(f)
            ])
        return replace(
            self, H0=_clean(h0), harmonics=tuple(map(shift, self.harmonics)),
            scattering=scattering,
            couplings=tuple(rotate(op, rate) for op, rate in zip(self.couplings, f)),
            level_frequencies=tuple(a + b for a, b in zip(self.level_frequencies, r.values())),
            field_frequencies=tuple(a + b for a, b in zip(self.field_frequencies, f)),
        )

    def rwa(self, *frequencies) -> "NodeModel":
        """Drop explicitly selected drive harmonics, always in conjugate pairs.

        A nonzero frequency denotes both signs. The caller must check separation
        from slow scales, including the bandwidth of any envelope. No Fourier
        analysis of the supplied envelope is performed.
        """
        targets = tuple(_frequency(v, self.time) for v in frequencies)
        if not targets or any(v.is_zero for v in targets):
            raise ValueError("RWA requires explicit nonzero fast frequencies")
        keep, drop = [], []
        matched = set()
        for term in self.harmonics:
            matches = {v for v in targets if sp.simplify(term.frequency - v) == 0
                       or sp.simplify(term.frequency + v) == 0}
            matched.update(matches)
            (drop if matches else keep).append(term)
        missing = set(targets) - matched
        if missing:
            raise ValueError(f"No drive harmonics at frequencies {missing}")
        return replace(self, harmonics=tuple(keep), discarded=self.discarded + tuple(drop))


class Node:
    """Specify local physics in a fixed basis, then compile a symbolic model.

    Energies are angular frequencies (hbar = 1). Unspecified levels have zero
    energy. Each named port contributes exactly one row of L, in declaration
    order. Multiple couplings on the same port add coherently.
    """

    def __init__(self, basis: LocalBasis, *, energies: Mapping | None = None,
                 ports: Sequence[str] = (), scattering=None, time=None):
        if not isinstance(basis, LocalBasis):
            raise TypeError("Expected a registered local basis")
        self.basis = basis
        self.time = sp.Symbol("t", real=True) if time is None else time
        if not isinstance(self.time, sp.Symbol) or self.time.is_real is not True:
            raise ValueError("Time must be a real SymPy symbol")
        self.ports = _port_names(ports)
        self._scattering, self._verified = _scattering(basis.hs, self.ports, scattering)
        self._couplings = dict.fromkeys(self.ports, q.ZeroOperator)
        self._harmonics = []
        self._drive_count = 0
        levels = _level_map(basis, {} if energies is None else energies)
        self._h0 = sum((_real(e, "Energy") * basis.projector(i)
                        for i, e in levels.items()), q.ZeroOperator)

    def _append(self, port, operator):
        if port not in self._couplings:
            raise KeyError(f"Unknown port {port!r}")
        self._couplings[port] += operator
        return self

    def add_coupling(self, port: str, *, source, target, amplitude):
        """Add amplitude * |target><source|, including diagonal couplings."""
        op = self.basis.sigma(target, source)
        return self._append(port, _scalar(amplitude) * op)

    def add_decay(self, port: str, *, source, target, rate, phase=0):
        """Add sqrt(rate) exp(i phase) |target><source| to a port."""
        if self.basis._level(source) == self.basis._level(target):
            raise ValueError("Decay needs two different levels")
        coeff = sp.sqrt(_rate(rate)) * sp.exp(sp.I * _real(phase, "Phase"))
        return self.add_coupling(port, source=source, target=target, amplitude=coeff)

    def add_dephasing(self, port: str, *, lower, upper, rate):
        """An isolated such channel damps the selected coherence at rate."""
        z = self.basis.projector(upper) - self.basis.projector(lower)
        if z == q.ZeroOperator:
            raise ValueError("Dephasing needs two different levels")
        return self._append(port, sp.sqrt(_rate(rate) / 2) * z)

    def add_drive(self, *, lower, upper, amplitude, frequency=None, phase=0):
        """Add a complex envelope or a real dipole drive with a carrier.

        Without a carrier the raising coefficient is amplitude*exp(-i phase)/2.
        With a carrier it is Re[amplitude*exp(-i(frequency*t + phase))].
        Both cases include the adjoint and can be added on the same transition.
        """
        op = self.basis.sigma(upper, lower)
        if op.j == op.k:
            raise ValueError("A drive needs two different levels")
        coeff = _scalar(amplitude) * sp.exp(-sp.I * _real(phase, "Phase")) / 2
        nu = sp.S.Zero if frequency is None else _frequency(frequency, self.time)
        self._harmonics.append(DriveTerm(self._drive_count, op, coeff, -nu))
        if frequency is not None:
            self._harmonics.append(DriveTerm(self._drive_count, op, sp.conjugate(coeff), nu))
        self._drive_count += 1
        return self

    def compile(self) -> NodeModel:
        """Snapshot current declarations without applying a frame or an RWA."""
        return NodeModel(
            basis=self.basis, time=self.time, ports=self.ports,
            H0=self._h0, harmonics=tuple(self._harmonics),
            scattering=self._scattering, couplings=tuple(self._couplings.values()),
            scattering_verified=self._verified,
            level_frequencies=(sp.S.Zero,) * len(self.basis.levels),
            field_frequencies=(sp.S.Zero,) * len(self.ports),
        )
