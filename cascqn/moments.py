"""Exact closure of equal-time expectations in a finite local operator basis."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

import sympy as sp

from . import qnet as q
from ._dependencies import dependencies
from .cascade import CascadeModel
from .network import SymbolicModel
from .node import Node, NodeModel
from .spaces import TensorSpace


_Model = NodeModel | CascadeModel | SymbolicModel


def _space(model: _Model) -> TensorSpace:
    if not isinstance(model, NodeModel):
        return model.space
    return TensorSpace(model.basis.hs)


def _flux(model: _Model, name: str) -> q.Operator:
    jump = model.coupling(name)
    return jump.dag() * jump


def _basis_terms(product):
    """Replace each site's first projector by I minus all its other projectors."""
    factors = product.operands if isinstance(product, q.OperatorTimes) else (product,)
    terms = {q.IdentityOperator: 1}
    for op in factors:
        if op == q.IdentityOperator:
            continue
        if not isinstance(op, q.LocalSigma):
            raise ValueError(f"Expected products of local matrix units, got {op!r}")
        if op.index_j == op.index_k == 0:
            # Factors are on distinct sites after expansion by QNET.
            extra = {}
            for label in op.space.basis_labels[1:]:
                proj = q.LocalSigma(label, label, hs=op.space)
                extra.update({key * proj: -sign for key, sign in terms.items()})
            terms.update(extra)
        else:
            terms = {key * op: sign for key, sign in terms.items()}
    return terms


def _coordinates(model: _Model, op: q.Operator) -> dict[q.Operator, sp.Expr]:
    """Collect equal terms before testing which coefficients actually survive."""
    if not isinstance(op, q.Operator):
        raise TypeError("Each observable must be a QNET operator")
    if not op.space.is_tensor_factor_of(_space(model).full_space):
        raise ValueError("Observable acts outside the model space")
    expanded = op.expand()
    summands = expanded.operands if isinstance(expanded, q.OperatorPlus) else (expanded,)
    coefficients = defaultdict(lambda: sp.S.Zero)
    for term in summands:
        if term == q.ZeroOperator:
            continue
        coeff = sp.S.One
        if isinstance(term, q.ScalarTimesOperator):
            coeff, term = sp.sympify(term.coeff), term.term
        for key, sign in _basis_terms(term).items():
            coefficients[key] += sign * coeff
    simplify = sp.simplify if isinstance(model, NodeModel) else model.simplify
    result = {}
    for key, coeff in coefficients.items():
        value = simplify(coeff)
        if value.is_zero is not True:
            result[key] = value
    return result


def _check_projectors(operators, values):
    for op, value in zip(operators, values, strict=True):
        factors = op.operands if isinstance(op, q.OperatorTimes) else (op,)
        if all(part.j == part.k for part in factors):
            if not sp.sympify(value).is_number:
                raise ValueError("Strict projector bounds require numerical values")
            z = complex(value)
            if abs(z.imag) > 1e-12 or not -1e-12 <= z.real <= 1+1e-12:
                raise ValueError(f"Expected projector {op} in [0, 1], got {value}")


class MomentValues(dict):
    """SymPy substitutions carrying the ordered tensor basis and moment labels."""

    def __init__(self, system, values):
        super().__init__(zip(system.moments, values, strict=True))
        self.space = _space(system.model)
        self.operators = system.operators
        self._labels = tuple(system.moments)

    def ordered(self, system):
        """Match by operator, including a permutation of the same closure."""
        if self.space != _space(system.model) or set(self.operators) != set(system.operators):
            raise ValueError("Different moment basis or operators. Recompute initial_values")
        if set(self) != set(self._labels):
            raise ValueError("Missing or unexpected initial moments")
        labels = dict(zip(self.operators, self._labels))
        return [self[labels[op]] for op in system.operators]


@dataclass(frozen=True)
class MomentSystem:
    """A closed affine system d m/dt = A m + b for normalized states.

    Each entry of moments is the expectation of the corresponding operator.
    Layers group the seed operators and successive rounds of dependencies.
    Adjoint pairs are kept as separate entries in this complex representation.
    """

    model: _Model
    layers: tuple[tuple[q.Operator, ...], ...]
    A: sp.ImmutableSparseMatrix
    b: sp.ImmutableSparseMatrix

    @property
    def time(self):
        return self.model.time

    @cached_property
    def required_parameters(self):
        """Dependencies of the closed equations before specifying readouts."""
        return dependencies(self.time, *self.A.todok().values(), *self.b.todok().values())

    @cached_property
    def operators(self):
        return tuple(op for layer in self.layers for op in layer)

    @cached_property
    def _index(self):
        return {op: i for i, op in enumerate(self.operators)}

    @cached_property
    def moments(self):
        return sp.ImmutableMatrix(
            len(self.operators), 1, lambda i, _: sp.Function(f"m_{i + 1}")(self.time)
        )

    @cached_property
    def rhs(self):
        return self.A * self.moments + self.b

    @cached_property
    def equations(self):
        return tuple(sp.Eq(m.diff(self.time), f) for m, f in zip(self.moments, self.rhs))

    def _evaluate(self, observable, *, derivative):
        result = sp.S.Zero
        for op, coeff in _coordinates(self.model, observable).items():
            if op == q.IdentityOperator:
                result += coeff.diff(self.time) if derivative else coeff
                continue
            if op not in self._index:
                raise ValueError(
                    f"{op} is outside this closure. Include the observable "
                    "or its output port in close_moments().")
            i = self._index[op]
            if derivative:
                result += coeff.diff(self.time) * self.moments[i] + coeff * self.rhs[i]
            else:
                result += coeff * self.moments[i]
        return result

    def mean(self, observable: q.Operator) -> sp.Expr:
        """Express an expectation using only the closed set of moments."""
        return self._evaluate(observable, derivative=False)

    def derivative(self, observable: q.Operator) -> sp.Expr:
        """Total derivative of a mean, including explicit time dependence."""
        return self._evaluate(observable, derivative=True)

    def flux(self, output: str) -> sp.Expr:
        """Mean photon flux at a named port, including coherent displacement."""
        return self.mean(_flux(self.model, output))

    def initial_values(self, rho: sp.MatrixBase, *, strict=False) -> MomentValues:
        """Map moments to Tr(rho O) for a normalized state in tensor basis order.

        Strict mode checks projector ranges, not positivity of the full state.
        """
        space = _space(self.model)
        if not isinstance(rho, sp.MatrixBase) or rho.shape != (space.dimension,) * 2:
            raise ValueError(f"Expected a {space.dimension} x {space.dimension} density matrix")
        values = [sp.trace(rho * space.matrix(op)) for op in self.operators]
        if strict:
            _check_projectors(self.operators, values)
        return MomentValues(self, values)


def close_moments(
    model: Node | _Model,
    observables: q.Operator | Iterable[q.Operator] = (),
    *,
    outputs: str | Iterable[str] = (),
) -> MomentSystem:
    """Close requested observables and output fluxes under the adjoint generator.

    Only reached products of local matrix units are generated. The identity
    contributes a constant, so a D-dimensional model needs at most D**2 - 1
    entries. No factorization or numerical truncation is performed.
    """
    if isinstance(model, Node):
        model = model.compile()
    if not isinstance(model, _Model):
        raise TypeError("Expected a Node, NodeModel, CascadeModel or SymbolicModel")
    if isinstance(observables, q.Operator):
        observables = (observables,)
    if isinstance(outputs, str):
        outputs = (outputs,)
    seeds = [*observables, *(_flux(model, name) for name in outputs)]
    if not seeds:
        raise ValueError("Request at least one observable or output port")

    # Discover dependencies breadth first. Each column index is assigned once.
    index = {}
    layers = []
    entries, offsets = {}, {}
    pending = []

    def register(op):
        if op != q.IdentityOperator and op not in index:
            index[op] = len(index)
            pending.append(op)

    for seed in seeds:
        for op in _coordinates(model, seed):
            register(op)
    while pending:
        layer, pending = tuple(pending), []
        layers.append(layer)
        for op in layer:
            i = index[op]
            drift = model.slh.symbolic_heisenberg_eom(op, expand_simplify=False)
            for term, coeff in _coordinates(model, drift).items():
                if term == q.IdentityOperator:
                    offsets[i, 0] = coeff
                else:
                    register(term)
                    entries[i, index[term]] = coeff

    n = len(index)
    return MomentSystem(
        model, tuple(layers),
        sp.ImmutableSparseMatrix(n, n, entries), sp.ImmutableSparseMatrix(n, 1, offsets)
    )
