"""Compile scalar expressions once for both numerical backends."""

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import sympy as sp
from sympy.core.function import AppliedUndef

from ._scattering import ATOL, bind_scattering
from ._dependencies import dependencies
from .parameters import _check_efficiency, _scalar


def _number(value, name):
    z = complex(value)
    if not np.isfinite(z):
        raise ValueError(f"Non-finite coefficient {name}")
    return z.real if z.imag == 0 else z


def _validate(symbol, value, kind=None):
    if symbol.is_real and not value.is_real:
        raise ValueError(f"{symbol} must be real")
    if symbol.is_nonnegative and not value.is_nonnegative:
        raise ValueError(f"{symbol} must be nonnegative")
    if kind == "efficiency":
        _check_efficiency(value, symbol)


def _callback(symbol, func, kind):
    def checked(t):
        value = _number(func(t), symbol)
        if symbol.is_real and isinstance(value, complex):
            raise ValueError(f"{symbol} must be real at t={t}")
        if symbol.is_nonnegative and value < 0:
            raise ValueError(f"{symbol} must be nonnegative at t={t}")
        if kind == "efficiency" and value > 1:
            raise ValueError(f"{symbol} must be in [0, 1] at t={t}")
        return value
    return checked


class Bindings:
    """Validated values and a common t -> coefficient compiler.

    Unknown functions must be bound explicitly. Callable parameters are
    isolated from SymPy substitutions so conjugation and products still work.
    """

    def __init__(self, model, values, registry, time, *, dynamic, required=None):
        if values is None:
            values = {}
        if not isinstance(values, Mapping):
            raise TypeError("Provide a mapping from symbols to numerical values")
        if time is not None and time in values:
            raise ValueError("Cannot freeze the time variable")
        self.time = time
        self.dynamic = dynamic
        self.callbacks = {}
        self._cache = {}
        fixed = {}
        for key, value in values.items():
            if not isinstance(key, (sp.Symbol, AppliedUndef)):
                raise TypeError("Expected SymPy symbols or time functions as keys")
            if registry is not None and key not in (p.symbol for p in registry):
                raise KeyError(f"Undeclared parameter {key!r}")
            if callable(value):
                if not dynamic:
                    raise ValueError("Time-dependent values require dynamic=True")
                kind = registry[key].kind if registry is not None else None
                if kind in ("frequency", "detuning") and not registry[key].time_dependent:
                    raise ValueError(f"Constant frequency {key} cannot be callable")
                self.callbacks[key] = _callback(key, value, kind)
            else:
                fixed[key] = _scalar(value)
        if registry is not None:
            fixed = registry.resolve(fixed)
        else:
            for key, value in fixed.items():
                _validate(key, value)
        self.fixed = fixed
        self.values = MappingProxyType({**fixed, **{k: values[k] for k in self.callbacks}})
        self._checks = []
        self.required = required
        self.unchecked = set()

        for eta in getattr(model, "efficiencies", ()):
            if not self._relevant(eta):
                continue
            bound = eta.subs(fixed)
            if not bound.free_symbols and not bound.atoms(AppliedUndef):
                _check_efficiency(bound)
            else:
                self._checks.append((eta, self._compile(bound)))

        self._scattering = bind_scattering(model, self.coefficient, self._relevant)

    def _relevant(self, expr):
        if self.required is None:
            return True
        missing = dependencies(self.time, expr) - self.values.keys() - self.required
        self.unchecked.update(missing)
        return not missing

    def _check_efficiencies(self, t):
        for name, test in self._checks:
            value = test(t)
            if isinstance(value, complex) or not 0 <= value <= 1:
                raise ValueError(f"Invalid efficiency {name} at t={t}, expected [0, 1]")

    def validate(self, times):
        if self._checks or self.callbacks:
            for t in times:
                self._check_efficiencies(t)
                for callback in self.callbacks.values():
                    callback(t)
        for name, residual in self._scattering:
            for t in times:
                defect = abs(residual(t))
                if defect > ATOL:
                    raise ValueError(f"Scattering at {name} is not unitary at t={t} "
                                     f"(defect {defect:g})")

    def coefficient(self, expression):
        expr = sp.sympify(expression)
        if expr not in self._cache:
            raw = self._compile(expr.subs(self.fixed))
            if callable(raw) and self._checks:
                def checked(t):
                    self._check_efficiencies(t)
                    return raw(t)
                self._cache[expr] = checked
            else:
                self._cache[expr] = raw
        return self._cache[expr]

    def _compile(self, expr):
        # Replace applied functions before finding free symbols. Their only
        # free symbol may be t even when their values have never been supplied.
        if expr.has(sp.Derivative):
            if any(d.has(*self.callbacks) for d in expr.atoms(sp.Derivative)):
                raise ValueError("Derivative of a callback requires an analytical expression")
            expr = expr.doit()
            if expr.has(sp.Derivative):
                raise ValueError("Unresolved derivative in a numerical coefficient")
        used = [key for key in self.callbacks if expr.has(key)]
        variables = [sp.Dummy() for _ in used]
        scalar = expr.xreplace(dict(zip(used, variables)))
        missing = (scalar.free_symbols - set(variables) - {self.time}) | scalar.atoms(AppliedUndef)
        if missing:
            raise ValueError("Unbound parameters: " + ", ".join(sorted(map(str, missing))))
        if not scalar.free_symbols:
            return _number(scalar, expr)
        if not self.dynamic or self.time is None:
            raise ValueError("Time-dependent coefficients require dynamic=True and a time symbol")
        functions = [self.callbacks[k] for k in used]
        evaluate = sp.lambdify((self.time, *variables), scalar, modules="numpy", dummify=True)

        def value(t):
            return _number(evaluate(t, *(f(t) for f in functions)), expr)
        return value
