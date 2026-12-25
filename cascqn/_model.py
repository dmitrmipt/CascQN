"""Shared observables for compiled SLH models."""

import sympy as sp

from . import qnet as q
from ._dependencies import slh_dependencies


def _simplify(expr, links=()):
    # Nonnegative eta alone does not tell SymPy that 1-eta is nonnegative.
    rules = {}
    for link in links:
        if link.efficiency is not None:
            r = sp.sqrt(1 - link.efficiency)
            if r.is_real is not True:
                rules[sp.conjugate(r)] = r

    def scalar(x):
        # QNET supplies either a SymPy expression or a ScalarValue wrapper.
        return sp.simplify(sp.sympify(x).xreplace(rules))

    if isinstance(expr, sp.MatrixBase):
        return expr.applyfunc(scalar)
    if isinstance(expr, sp.Basic):
        return scalar(expr)
    return expr.expand().simplify_scalar(func=scalar)


class _Model:
    """Compiled nodes, chains and networks expose the same physical fields."""

    @property
    def required_parameters(self):
        """Scalar symbols and applied time functions needed for this model."""
        return slh_dependencies(self)

    def simplify(self, expr):
        return _simplify(expr)

    def drift(self, observable: q.Operator) -> q.Operator:
        """Adjoint generator on an observable with no explicit time derivative."""
        rhs = self.slh.symbolic_heisenberg_eom(observable, expand_simplify=False)
        return self.simplify(rhs)

    def flux(self, output: str) -> q.Operator:
        """Normally ordered output intensity operator for vacuum fluctuations."""
        jump = self.coupling(output)
        return self.simplify(jump.dag() * jump)
