"""Bind a finite, time-independent SLH model to native QuTiP 5 objects."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import sympy as sp

from . import qnet as q
from .cascade import CascadeModel
from .network import SymbolicModel
from .node import Node, NodeModel, _port_names
from .parameters import ParameterRegistry, _check_efficiency, _scalar
from .qnet.convert.to_qutip import convert_to_qutip
from .spaces import LocalBasis, TensorSpace

if TYPE_CHECKING:
    from qutip import Qobj


def _bind(values, registry, time):
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise TypeError("Provide a mapping from symbols to numerical values")
    if time is not None and time in values:
        raise ValueError("Cannot freeze the time variable in a static model")
    if registry is not None:
        return registry.resolve(values)
    bound = {}
    for symbol, value in values.items():
        if not isinstance(symbol, sp.Symbol):
            raise TypeError("Expected SymPy symbols as keys or a ParameterRegistry")
        value = _scalar(value)
        if not value.is_number:
            raise ValueError(f"Provide a number for {symbol} or resolve aliases with a registry")
        if symbol.is_real and not value.is_real:
            raise ValueError(f"{symbol} must be real")
        if symbol.is_nonnegative and not value.is_nonnegative:
            raise ValueError(f"{symbol} must be nonnegative")
        bound[symbol] = value
    return bound


def _numeric(expr, values, time):
    bound = expr.substitute(dict(values)) if values else expr
    missing = bound.free_symbols
    if time is not None and time in missing:
        raise ValueError("Time-dependent coefficients require a time-dependent solver adapter")
    if missing:
        raise ValueError("Unbound parameters: " + ", ".join(sorted(map(str, missing))))
    return bound


@dataclass(frozen=True)
class QuTiPModel:
    """A static Hamiltonian and physical jumps in the original tensor basis."""

    space: TensorSpace
    H: Qobj
    output_operators: Mapping[str, Qobj]
    values: Mapping[sp.Expr, sp.Expr]
    time: sp.Symbol | None

    @property
    def c_ops(self) -> list[Qobj]:
        """Solver channels. Exact zero jumps still exist in output_operators."""
        return [jump for jump in self.output_operators.values() if jump.norm("max") != 0]

    def operator(self, op: q.Operator) -> Qobj:
        """Bind a symbolic observable and embed it in the entire system."""
        if not isinstance(op, q.Operator):
            raise TypeError("Expected a QNET operator")
        return convert_to_qutip(_numeric(op, self.values, self.time),
                                full_space=self.space.full_space)

    def ket(self, levels: Mapping[str, str | int] | q.State) -> Qobj:
        """Make a product ket by site ID or convert a full symbolic ket."""
        if isinstance(levels, Mapping):
            if set(levels) != set(self.space.ids):
                raise ValueError(f"Specify one level for every site {self.space.ids}")
            import qutip
            factors = self.space.full_space.local_factors
            return qutip.tensor([
                convert_to_qutip(LocalBasis(hs, hs.label).ket(levels[hs.label]))
                for hs in factors
            ])
        if (not isinstance(levels, q.State) or isinstance(levels, q.Bra)
                or levels.space != self.space.full_space):
            raise ValueError("Expected a ket on the full model space")
        return convert_to_qutip(_numeric(levels, self.values, self.time),
                                full_space=self.space.full_space)

    def flux(self, output: str) -> Qobj:
        """Return J†J for the physical field, including its coherent displacement."""
        if output not in self.output_operators:
            raise KeyError(f"Unknown output {output!r}, available {tuple(self.output_operators)}")
        jump = self.output_operators[output]
        return jump.dag() * jump


def to_qutip(model: Node | NodeModel | CascadeModel | SymbolicModel | q.SLH,
             values: Mapping[sp.Expr, object] | None = None, *,
             registry: ParameterRegistry | None = None,
             space: TensorSpace | None = None,
             output_ports: Sequence[str] | None = None) -> QuTiPModel:
    """Convert a static model for qutip.mesolve, retaining all physical ports.

    For a bare QNET SLH triple provide the complete TensorSpace explicitly.
    Its output names default to out_1, out_2, ... in the order of L.
    """
    try:
        import qutip
    except ModuleNotFoundError as exc:
        if exc.name != "qutip":
            raise
        raise ImportError('Install the QuTiP extra with pip install -e ".[qutip]"') from exc

    if isinstance(model, Node):
        model = model.compile()
    if isinstance(model, q.SLH):
        if not isinstance(space, TensorSpace):
            raise ValueError("Provide space=TensorSpace(...) for a bare SLH triple")
        slh, time = model, None
        names = (tuple(f"out_{i+1}" for i in range(slh.cdim)) if output_ports is None
                 else _port_names(output_ports))
        if len(names) != slh.cdim:
            raise ValueError(f"Expected {slh.cdim} output port names")
    else:
        if space is not None or output_ports is not None:
            raise ValueError("Only bare SLH triples accept space or output_ports")
        if isinstance(model, NodeModel):
            space, names = TensorSpace(model.basis.hs), model.ports
        elif isinstance(model, (CascadeModel, SymbolicModel)):
            space, names = model.space, model.output_ports
        else:
            raise TypeError("Expected a node, cascade, network model or QNET SLH triple")
        slh, time = model.slh, model.time
    if not space.ids:
        raise ValueError("State evolution requires at least one quantum site")
    if not slh.space.is_tensor_factor_of(space.full_space):
        raise ValueError("SLH operators act outside the specified space")

    bound = _bind(values, registry, time)
    if isinstance(model, CascadeModel):
        efficiencies = (link.efficiency for link in model.links if link.efficiency is not None)
    elif isinstance(model, SymbolicModel):
        efficiencies = model.efficiencies
    else:
        efficiencies = ()
    for eta in efficiencies:
        _check_efficiency(eta.subs(bound))

    numeric = _numeric(slh, bound, time)
    # Keep the displaced SLH representation intact. Moving the drive to H
    # would require separate jumps for the detector fields and the solver.
    h: qutip.Qobj = convert_to_qutip(numeric.H, full_space=space.full_space)
    if not h.isherm:
        raise ValueError("Hamiltonian must be Hermitian")
    outputs = {name: convert_to_qutip(jump, full_space=space.full_space)
               for name, jump in zip(names, numeric.Ls, strict=True)}
    return QuTiPModel(space, h, MappingProxyType(outputs), MappingProxyType(bound), time)
