"""Local checks of both unitarity identities, independent of QuTiP."""

import sympy as sp

from . import qnet as q

ATOL = 1e-9


def residuals(matrix):
    """Entries of the two defects. Expand only the sites a defect acts on."""
    size = matrix.shape[0]
    for product in (matrix.H * matrix, matrix * matrix.H):
        for i in range(size):
            for j in range(size):
                target = q.IdentityOperator if i == j else q.ZeroOperator
                op = (product[i, j] - target).expand().simplify_scalar()
                if op != q.ZeroOperator:
                    yield from q.convert_to_sympy_matrix(op, full_space=op.space)


def verified(matrix):
    certain = True
    for entry in residuals(matrix):
        value = sp.simplify(entry)
        if value.is_zero:
            continue
        if value.is_number and value.has(sp.Float) and abs(complex(value)) <= ATOL:
            continue
        if value.is_zero is False:
            raise ValueError("Scattering matrix is not unitary")
        certain = False
    return certain


def _targets(model):
    if isinstance(model, q.SLH):
        yield "SLH", model.S
        return
    if hasattr(model, "components"):
        parts = model.components
    else:
        parts = ((n.basis.id, n) for n in getattr(model, "nodes", (model,)))
    for name, component in parts:
        if not component.scattering_verified:
            yield name, component.slh.S


def bind_scattering(model, coefficient, relevant):
    """Check constant residuals immediately and retain varying ones for replay."""
    varying = []
    for name, matrix in _targets(model):
        for entry in residuals(matrix):
            if not relevant(entry):
                continue
            value = coefficient(entry)
            if callable(value):
                varying.append((name, value))
            elif abs(value) > ATOL:
                raise ValueError(f"Scattering at {name} is not unitary (defect {abs(value):g})")
    return varying
