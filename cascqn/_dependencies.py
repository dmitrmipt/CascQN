"""Discover dependencies without evaluating expressions or importing a solver."""

import sympy as sp
from sympy.core.function import AppliedUndef

from . import qnet as q


def dependencies(time, *expressions):
    """Include applied unknown functions, which free_symbols alone misses."""
    result = set()

    def visit(expr):
        if isinstance(expr, sp.Basic):
            result.update(expr.free_symbols)
            result.update(expr.atoms(AppliedUndef))
        elif isinstance(expr, q.Expression):
            for arg in expr.args:
                visit(arg)

    for expr in expressions:
        visit(expr)
    result.discard(time)
    return frozenset(result)


def slh_dependencies(model):
    triple = model.slh
    return dependencies(model.time, triple.H, *triple.Ls, *triple.S.matrix.flat,
                        *getattr(model, "efficiencies", ()))
