"""Native QuTiP 5 operators for SLH models and explicit master equations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from operator import mul
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp

from . import qnet as q
from ._coefficients import Bindings
from ._scattering import ATOL
from .cascade import CascadeModel
from .master import MasterEquation
from .network import SymbolicModel
from .node import Node, NodeModel, _port_names
from .parameters import ParameterRegistry
from .spaces import TensorSpace
from .states import _qutip_state

if TYPE_CHECKING:
    from qutip import Qobj, QobjEvo


DEFAULT_VALIDATION_BYTES = 512 * 1024**2


def _validation_grid(times):
    raw = tuple(times)
    if np.iscomplexobj(raw):
        raise ValueError("Validation times must be real")
    grid = np.asarray(raw, dtype=float)
    if (grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0)):
        raise ValueError("Provide finite, strictly increasing validation times")
    return grid


def _validation_budget(d, max_bytes):
    # Dense generator, Choi, projections, eigenproblem and temporary copies.
    # The same workspace is reused for successive samples.
    estimated = 8 * np.dtype(complex).itemsize * int(d)**4
    if max_bytes is not None:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer or None")
        if estimated > max_bytes:
            raise MemoryError(f"D={d} requires approximately {estimated} bytes for validation, "
                              f"exceeding max_bytes={max_bytes}. Use the SLH solver or "
                              "increase validation_max_bytes if memory permits.")
    return estimated


def _operator(op, space, bindings):
    """Separate constant tensor factors from scalar coefficients just once."""
    import qutip as qt

    if not isinstance(op, q.Operator):
        raise TypeError("Expected a QNET operator")
    if not op.space.is_tensor_factor_of(space.full_space):
        raise ValueError("Operator acts outside the model space")
    expanded = op.expand()
    parts = expanded.operands if isinstance(expanded, q.OperatorPlus) else (expanded,)
    constant, varying = None, []
    for term in parts:
        factor = 1
        if isinstance(term, q.ScalarTimesOperator):
            factor = bindings.coefficient(term.coeff)
            term = term.term
        matrix = q.convert_to_qutip(term, full_space=space.full_space)
        if callable(factor):
            varying.append([matrix, factor])
        else:
            value = matrix * factor
            constant = value if constant is None else constant + value
    if not varying:
        return constant
    return qt.QobjEvo(([constant] if constant is not None else []) + varying)


def _superoperator(expr, space, bindings):
    """Embed each left/right factor before constructing its superoperator."""
    import qutip as qt

    def convert(term):
        return _superoperator(term, space, bindings)

    if expr in (q.ZeroSuperOperator, q.IdentitySuperOperator):
        unit = qt.spre(_operator(q.IdentityOperator, space, bindings))
        return unit if expr == q.IdentitySuperOperator else 0 * unit
    if isinstance(expr, (q.SPre, q.SPost)):
        action = qt.spre if isinstance(expr, q.SPre) else qt.spost
        return action(_operator(expr.operands[0], space, bindings))
    if isinstance(expr, q.ScalarTimesSuperOperator):
        scalar = bindings.coefficient(expr.coeff)
        result = convert(expr.term)
        return result * (qt.coefficient(scalar) if callable(scalar) else scalar)
    if isinstance(expr, q.SuperOperatorPlus):
        return reduce(lambda a, b: a + b, map(convert, expr.operands))
    if isinstance(expr, q.SuperOperatorTimes):
        return reduce(mul, map(convert, expr.operands))
    raise TypeError(f"Unsupported symbolic superoperator: {type(expr).__name__}")


@dataclass(frozen=True)
class _QuTiPBase:
    space: TensorSpace
    output_operators: Mapping[str, Qobj | QobjEvo]
    _bindings: Bindings

    @property
    def values(self):
        return self._bindings.values

    @property
    def time(self):
        return self._bindings.time

    def operator(self, op: q.Operator) -> Qobj | QobjEvo:
        """Bind a symbolic observable and embed it in the entire system."""
        return _operator(op, self.space, self._bindings)

    def state(self, spec) -> Qobj:
        """Check and convert a preparation, array, symbolic state or QuTiP state."""
        return _qutip_state(self.space, spec, self._bindings.fixed)

    def ket(self, levels: Mapping[str, str | int] | q.State) -> Qobj:
        result = self.state(levels)
        if not result.isket:
            raise ValueError("Expected a pure ket")
        return result

    def flux(self, output: str) -> Qobj | QobjEvo:
        """J†J of a named physical field, including its coherent displacement."""
        if output not in self.output_operators:
            raise KeyError(f"Unknown output {output!r}, available {tuple(self.output_operators)}")
        jump = self.output_operators[output]
        return jump.dag() * jump


@dataclass(frozen=True)
class QuTiPModel(_QuTiPBase):
    """Hamiltonian and physical jumps in the original tensor basis."""

    H: Qobj | QobjEvo

    def validate(self, times=(0,), *, atol=ATOL):
        """Check the total Hamiltonian for Hermiticity at the given times."""
        import qutip as qt

        if not np.isfinite(atol) or atol < 0:
            raise ValueError("Expected a nonnegative finite tolerance")
        times = _validation_grid(times)
        varying = isinstance(self.H, qt.QobjEvo)
        count = 0
        for t in times:
            hamiltonian = self.H(t) if varying else self.H
            scale = float(hamiltonian.norm("max"))
            defect = float((hamiltonian - hamiltonian.dag()).norm("max"))
            if not np.isfinite(scale) or not np.isfinite(defect):
                raise ValueError(f"Non-finite Hamiltonian at t={t}")
            if defect > atol * max(1.0, scale):
                raise ValueError(f"Hamiltonian must be Hermitian at t={t}")
            count += 1
            if not varying:
                break
        return count

    @property
    def c_ops(self) -> list[Qobj | QobjEvo]:
        """Only drop static zeros. A time-dependent jump can start at zero."""
        import qutip as qt
        return [j for j in self.output_operators.values()
                if isinstance(j, qt.QobjEvo) or j.norm("max") != 0]


@dataclass(frozen=True)
class QuTiPEquation(_QuTiPBase):
    """A complete generator. Output operators are exclusively for measurements."""

    generator: Qobj | QobjEvo

    def validate(self, times=(0,), *, atol=ATOL, max_bytes=DEFAULT_VALIDATION_BYTES):
        """Check trace, Hermiticity and conditional CP at the specified times.

        The finite-dimensional test uses a dense projected Choi matrix.
        For a varying generator it only certifies the sampled instants.
        """
        import qutip as qt

        if not np.isfinite(atol) or atol < 0:
            raise ValueError("Expected a nonnegative finite tolerance")
        times = _validation_grid(times)
        d = self.space.dimension
        _validation_budget(d, max_bytes)
        identity = np.eye(d).reshape(-1)
        proj = np.eye(d*d) - np.outer(identity, identity) / d
        varying = isinstance(self.generator, qt.QobjEvo)
        count = 0
        for t in times:
            generator = self.generator(t) if varying else self.generator
            matrix = generator.full()
            limit = atol * max(1., np.linalg.norm(matrix, ord=np.inf))
            if not np.isfinite(matrix).all():
                raise ValueError(f"Non-finite generator at t={t}")
            if np.max(np.abs(identity @ matrix)) > limit:
                raise ValueError(f"Generator violates trace preservation at t={t}")
            choi = qt.to_choi(generator).full()
            if np.max(np.abs(choi - choi.conj().T)) > limit:
                raise ValueError(f"Generator violates Hermiticity preservation at t={t}")
            if np.linalg.eigvalsh(proj @ choi @ proj).min() < -limit:
                raise ValueError(f"Generator violates conditional complete positivity at t={t}")
            count += 1
            if not varying:
                break
        return count


def to_qutip(model: Node | NodeModel | CascadeModel | SymbolicModel | q.SLH | MasterEquation,
             values: Mapping[sp.Expr, object] | None = None, *,
             registry: ParameterRegistry | None = None,
             space: TensorSpace | None = None, output_ports: Sequence[str] | None = None,
             dynamic=False, time: sp.Symbol | None = None) -> QuTiPModel | QuTiPEquation:
    """Convert a model for mesolve. Use dynamic=True to allow QobjEvo.

    Bare triples require an explicit space and, for timed coefficients, time.
    An edited MasterEquation is converted directly, without regenerating SLH.
    """
    try:
        import qutip as qt
    except ModuleNotFoundError as exc:
        if exc.name != "qutip":
            raise
        raise ImportError('Install the QuTiP extra with pip install -e ".[qutip]"') from exc

    if isinstance(model, Node):
        model = model.compile()
    if isinstance(model, q.SLH):
        if not isinstance(space, TensorSpace):
            raise ValueError("Provide space=TensorSpace(...) for a bare SLH triple")
        slh = model
        names = (tuple(f"out_{i+1}" for i in range(slh.cdim)) if output_ports is None
                 else _port_names(output_ports))
        if len(names) != slh.cdim:
            raise ValueError(f"Expected {slh.cdim} output port names")
    else:
        if space is not None or output_ports is not None or time is not None:
            raise ValueError("Only bare SLH triples accept space, time or output_ports")
        if isinstance(model, MasterEquation):
            space, time = model.space, model.time
        elif isinstance(model, (NodeModel, CascadeModel, SymbolicModel)):
            space, names = model.space, model.output_ports
            slh, time = model.slh, model.time
        else:
            raise TypeError("Expected a node, cascade, network, master equation or QNET SLH")
    if not space.ids:
        raise ValueError("State evolution requires at least one quantum site")

    source = model.model if isinstance(model, MasterEquation) else model
    required = model.required_parameters if isinstance(model, MasterEquation) and model.history else None
    bindings = Bindings(source, values, registry, time, dynamic=dynamic, required=required)
    if isinstance(model, MasterEquation):
        generator = _superoperator(model.generator, space, bindings)
        outputs = {name: _operator(op, space, bindings) for name, op in model.outputs.items()}
        return QuTiPEquation(space, MappingProxyType(outputs), bindings, generator)

    if not slh.space.is_tensor_factor_of(space.full_space):
        raise ValueError("SLH operators act outside the specified space")
    # Bind any symbols unique to the scattering matrix as well.
    for entry in slh.S.matrix.ravel():
        if entry.free_symbols:
            _operator(entry, space, bindings)
    h = _operator(slh.H, space, bindings)
    if isinstance(h, qt.Qobj) and not h.isherm:
        raise ValueError("Hamiltonian must be Hermitian")
    outputs = {name: _operator(jump, space, bindings)
               for name, jump in zip(names, slh.Ls, strict=True)}
    return QuTiPModel(space, MappingProxyType(outputs), bindings, h)
