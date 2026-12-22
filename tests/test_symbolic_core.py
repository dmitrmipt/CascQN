"""Physical checks independent of the inherited QNET tests."""

import subprocess
import sys

import sympy as sp

from cascqn import qnet as q


def test_local_import_is_independent():
    # Use a fresh interpreter so another test cannot preload a dependency.
    subprocess.run([sys.executable, "-c", """
import sys
import sympy
from pathlib import Path
indexed_printer = sympy.Indexed._sympystr
from cascqn import qnet
assert Path(qnet.__file__).resolve() == Path("cascqn/qnet/__init__.py").resolve()
assert sympy.Indexed._sympystr is indexed_printer
assert not {"qnet", "qutip", "pyx", "scipy"} & sys.modules.keys()
"""], check=True)


def test_phase_cascade_matches_independent_matrices():
    a = q.LocalSpace("A", basis=("g", "e"), order_index=0)
    b = q.LocalSpace("B", basis=("g", "e"), order_index=1)
    ga, gb = sp.symbols("gamma_A gamma_B", positive=True)
    da, db, phi = sp.symbols("Delta_A Delta_B phi", real=True)
    sa, sb = (q.LocalSigma("g", "e", hs=s) for s in (a, b))
    first = q.SLH([[1]], [[sp.sqrt(ga) * sa]], da * sa.dag() * sa)
    second = q.SLH([[1]], [[sp.sqrt(gb) * sb]], db * sb.dag() * sb)
    net = (second << q.PhaseCC(phase=phi) << first).toSLH()

    def matrix(op):
        return q.convert_to_sympy_matrix(op, full_space=a * b)

    # Build the reference directly in the ordered basis gg, ge, eg, ee.
    lower = sp.Matrix([[0, 1], [0, 0]])
    la = sp.sqrt(ga) * sp.kronecker_product(lower, sp.eye(2))
    lb = sp.sqrt(gb) * sp.kronecker_product(sp.eye(2), lower)
    phase = sp.exp(sp.I * phi)
    x = lb.H * phase * la
    h = sp.diag(0, db, da, da + db) + (x - x.H) / (2 * sp.I)
    assert matrix(net.S[0, 0]) == phase * sp.eye(4)
    assert matrix(net.Ls[0]) == lb + phase * la
    assert (matrix(net.H) - h).applyfunc(sp.simplify) == sp.zeros(4)
    assert matrix(net.H) == matrix(net.H).H

    def clean(expr):
        return expr.expand().simplify_scalar()

    for i in a.basis_labels:
        for j in a.basis_labels:
            op = q.LocalSigma(i, j, hs=a)
            assert clean(net.symbolic_heisenberg_eom(op)
                         - first.symbolic_heisenberg_eom(op)) == q.ZeroOperator
    na, nb = sa.dag() * sa, sb.dag() * sb
    assert clean(net.symbolic_heisenberg_eom(nb)
                 - second.symbolic_heisenberg_eom(nb)) != q.ZeroOperator
    assert clean(net.symbolic_heisenberg_eom(na + nb)
                 + net.Ls[0].dag() * net.Ls[0]) == q.ZeroOperator


def test_port_order_and_independent_decay():
    a = q.LocalSpace("A", basis=("g", "e"), order_index=0)
    c = q.LocalSpace("C", basis=("g", "e", "s"), order_index=1)
    sa, cg, cs = (q.LocalSigma(i, "e", hs=hs)
                  for i, hs in [("g", a), ("g", c), ("s", c)])
    first = q.SLH([[1]], [[sa]], 0)
    atom = q.SLH([[1, 0], [0, 1]], [[cg], [cs]], 0)
    net = q.connect([first, atom], [((0, 0), (1, 0))], force_SLH=True)
    assert net.cdim == 2
    assert net.Ls[0] == sa + cg
    assert net.Ls[1] == cs
    assert q.convert_to_sympy_matrix(net.H, a * c).shape == (6, 6)
    assert q.convert_to_sympy_matrix(sa - sa, a * c) == sp.zeros(6)


def test_spin_one_in_increasing_m_order():
    spin = q.SpinSpace("J", spin=1)
    z, up, down = [q.convert_to_sympy_matrix(cls(hs=spin))
                   for cls in [q.Jz, q.Jplus, q.Jminus]]
    assert z == sp.diag(-1, 0, 1)
    assert up == sp.sqrt(2) * sp.Matrix([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    assert down == up.H
    assert up * down - down * up == 2 * z


def test_displacement_and_squeezing_in_truncated_basis():
    hs = q.LocalSpace("F", dimension=3)
    creation = sp.Matrix([[0, 0, 0], [1, 0, 0], [0, sp.sqrt(2), 0]])
    for op, generator in [
        (q.Displace(sp.I, hs=hs), sp.I * (creation + creation.H)),
        (q.Squeeze(1, hs=hs), (creation**2 - creation.H**2) / 2),
    ]:
        assert q.convert_to_sympy_matrix(op) == generator.exp()
