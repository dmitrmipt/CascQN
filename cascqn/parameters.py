"""Physical parameter declarations and checked substitutions for CascQN."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import re

import sympy as sp

from . import qnet as q
from .spaces import LocalBasis


# The unit is the convention for input values, not a SymPy unit multiplier.
_KINDS = {
    "time": ("s", "real"),
    "frequency": ("rad/s", "real"),
    "detuning": ("rad/s", "real"),
    "amplitude": ("rad/s", "complex"),
    "field_amplitude": ("1/sqrt(s)", "complex"),
    "rate": ("1/s", "nonnegative"),
    "phase": ("rad", "real"),
    "efficiency": ("1", "nonnegative"),
}


def _scalar(value) -> sp.Expr:
    # Do not parse strings as Python or SymPy source.
    try:
        expr = sp.sympify(value, strict=True)
    except sp.SympifyError as exc:
        raise TypeError(f"Expected a scalar, got {value!r}") from exc
    if not isinstance(expr, sp.Expr) or expr.is_commutative is not True:
        raise TypeError(f"Expected a commutative scalar, got {value!r}")
    if expr.is_finite is False or expr.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        raise ValueError(f"Expected a finite value, got {expr}")
    return expr


def angular_frequency(hz) -> sp.Expr:
    """Convert a real frequency or signed detuning from Hz to rad/s."""
    hz = _scalar(hz)
    if hz.is_real is not True:
        raise ValueError("Frequency in Hz must be real")
    return 2 * sp.pi * hz


def _check_efficiency(value: sp.Expr, name="efficiency") -> None:
    """Check power transmission, allowing a symbolic upper bound until binding."""
    if value.is_nonnegative is not True:
        raise ValueError(f"{name} must be nonnegative, got {value}")
    above = (value - 1).is_positive
    if above or (above is None and value.is_number):
        raise ValueError(f"{name} must be in [0, 1], got {value}")


@dataclass(frozen=True)
class Parameter:
    """Metadata for an ordinary SymPy symbol or an applied function of time."""

    name: str
    kind: str
    node_id: str | None
    symbol: sp.Expr

    @property
    def unit(self) -> str:
        return _KINDS[self.kind][0]

    @property
    def time_dependent(self) -> bool:
        return self.symbol.is_Function

    def validate(self, value: sp.Expr) -> None:
        assumption = _KINDS[self.kind][1]
        if assumption == "real" and value.is_real is not True:
            raise ValueError(f"{self.symbol} must be real, got {value}")
        if self.kind == "efficiency":
            _check_efficiency(value, self.symbol)
        elif assumption == "nonnegative" and value.is_nonnegative is not True:
            raise ValueError(f"{self.symbol} must be nonnegative, got {value}")


class ParameterRegistry:
    """Declare site-specific or shared symbols, then specialize expressions."""

    def __init__(self):
        self._by_symbol: dict[sp.Expr, Parameter] = {}
        self._by_name: dict[str, Parameter] = {}
        self.t = self.declare("t", "time")

    def __iter__(self) -> Iterator[Parameter]:
        return iter(self._by_symbol.values())

    def __getitem__(self, symbol: sp.Expr) -> Parameter:
        return self._by_symbol[symbol]

    def declare(self, name: str, kind: str, *, node: LocalBasis | None = None,
                time_dependent: bool = False) -> sp.Expr:
        """Return a SymPy expression. Repeating the same declaration is safe.

        Kinds are time, frequency, detuning, amplitude, field_amplitude,
        rate, phase and efficiency. Omit node for a shared parameter. Set time_dependent
        for an applied function of the registry's time symbol.
        """
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise ValueError(f"Invalid parameter name {name!r}")
        if kind not in _KINDS:
            raise ValueError(f"Unknown parameter kind {kind!r}")
        if node is not None and not isinstance(node, LocalBasis):
            raise TypeError("node must be a registered local basis")
        if not isinstance(time_dependent, bool):
            raise TypeError("time_dependent must be a boolean")
        node_id = node.id if node is not None else None
        key = name if node_id is None else f"{name}_{node_id}"
        previous = self._by_name.get(key)
        if previous is not None:
            if (previous.name, previous.kind, previous.node_id, previous.time_dependent) != (
                name, kind, node_id, time_dependent
            ):
                raise ValueError(f"Conflicting declaration for {key}")
            return previous.symbol

        assumptions = {_KINDS[kind][1]: True}
        if time_dependent:
            symbol = sp.Function(key, **assumptions)(self.t)
        else:
            symbol = sp.Symbol(key, **assumptions)
        param = Parameter(name, kind, node_id, symbol)
        self._by_name[key] = param
        self._by_symbol[symbol] = param
        return symbol

    def resolve(self, values: Mapping[sp.Expr, object]) -> dict[sp.Expr, sp.Expr]:
        """Resolve parameter aliases and validate values before binding a model."""
        raw = {}
        for key, value in values.items():
            if key not in self._by_symbol:
                raise KeyError(f"Undeclared parameter {key!r}")
            value = _scalar(value)
            if value in self._by_symbol and self[key].unit != self[value].unit:
                raise ValueError(f"Incompatible units for {key} and {value}")
            if not self[key].time_dependent and self[key].kind in ("frequency", "detuning"):
                if value.has(self.t):
                    raise ValueError(f"Constant frequency {key} cannot depend on time")
            if value != key:
                raw[key] = value

        resolved = {}
        visiting = set()

        def resolve(key):
            if key in resolved:
                return resolved[key]
            if key in visiting:
                raise ValueError(f"Cyclic parameter substitution at {key}")
            visiting.add(key)
            value = raw[key]
            dependencies = {symbol: resolve(symbol) for symbol in raw if value.has(symbol)}
            value = _scalar(value.xreplace(dependencies))
            self[key].validate(value)
            # Infer units for scaled aliases, without treating general envelopes
            # as dimensionless mathematical expressions.
            if not self[key].time_dependent:
                _, alias = raw[key].as_coeff_Mul()
                if alias in self._by_symbol and self[key].unit != self[alias].unit:
                    raise ValueError(f"Incompatible units for {key} and {alias}")
            visiting.remove(key)
            resolved[key] = value
            return value

        for key in raw:
            resolve(key)
        return resolved

    def substitute(self, expr, values: Mapping[sp.Expr, object]):
        """Specialize SymPy or QNET expressions without modifying the original."""
        resolved = self.resolve(values)
        if isinstance(expr, (sp.Expr, sp.MatrixBase)):
            return expr.subs(resolved)
        if isinstance(expr, q.Expression):
            return expr.substitute(resolved)
        raise TypeError("Expected a SymPy expression, matrix or QNET expression")
