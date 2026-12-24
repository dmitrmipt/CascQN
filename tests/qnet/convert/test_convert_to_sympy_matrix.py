import sympy

import cascqn.qnet.algebra.core.operator_algebra
import cascqn.qnet.algebra.library.fock_operators
from cascqn.qnet.algebra.core.hilbert_space_algebra import LocalSpace
from cascqn.qnet.convert.to_sympy_matrix import convert_to_sympy_matrix


def test_convert_to_sympy_matrix():
    N = 4
    Hil = LocalSpace('full', basis=range(N))

    Hil_q1 = LocalSpace('Q1', basis=range(2))
    Hil_q2 = LocalSpace('Q2', basis=range(2))

    expr =  cascqn.qnet.algebra.core.operator_algebra.IdentityOperator
    assert convert_to_sympy_matrix(expr, Hil) == sympy.eye(N)

    expr =  cascqn.qnet.algebra.core.operator_algebra.ZeroOperator
    assert convert_to_sympy_matrix(expr, Hil) == sympy.zeros(N)

    expr = cascqn.qnet.algebra.library.fock_operators.Create(hs=Hil)
    assert convert_to_sympy_matrix(expr, Hil) == sympy.Matrix(
                [[0, 0, 0, 0],
                 [1, 0, 0, 0],
                 [0, sympy.sqrt(2), 0, 0],
                 [0, 0, sympy.sqrt(3), 0]])

    expr = cascqn.qnet.algebra.library.fock_operators.Destroy(hs=Hil)
    assert convert_to_sympy_matrix(expr, Hil) == sympy.Matrix(
                [[0, 1, 0, 0],
                 [0, 0, sympy.sqrt(2), 0],
                 [0, 0, 0, sympy.sqrt(3)],
                 [0, 0, 0, 0]])

    phi = sympy.symbols('phi', real=True)
    expr = cascqn.qnet.algebra.library.fock_operators.Phase(phi, hs=Hil)
    assert convert_to_sympy_matrix(expr, Hil) == sympy.Matrix(
                [[1, 0, 0, 0],
                 [0, sympy.exp(sympy.I*phi), 0, 0],
                 [0, 0, sympy.exp(2*sympy.I*phi), 0],
                 [0, 0, 0, sympy.exp(3*sympy.I*phi)]])

    expr = cascqn.qnet.algebra.core.operator_algebra.LocalSigma(1, 3, hs=Hil)
    assert convert_to_sympy_matrix(expr, Hil) == sympy.Matrix(
                [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]])

    expr = (cascqn.qnet.algebra.library.fock_operators.Create(hs=Hil)
            + cascqn.qnet.algebra.library.fock_operators.Destroy(hs=Hil))
    assert convert_to_sympy_matrix(expr, Hil) == sympy.Matrix(
                [[0,             1,             0,             0],
                 [1,             0, sympy.sqrt(2),             0],
                 [0, sympy.sqrt(2),             0, sympy.sqrt(3)],
                 [0,             0, sympy.sqrt(3),             0]])

    expr = (cascqn.qnet.algebra.library.fock_operators.Create(hs=Hil)
            * cascqn.qnet.algebra.library.fock_operators.Destroy(hs=Hil))
    assert convert_to_sympy_matrix(expr, Hil) == sympy.Matrix(
                [[ 0,  0,  0,  0],
                 [ 0,  1,  0,  0],
                 [ 0,  0,  2,  0],
                 [ 0,  0,  0,  3]])

    w1, w2 = sympy.symbols('omega_1, omega_2', real=True)
    expr = (w1 * (cascqn.qnet.algebra.library.fock_operators.Create(hs=Hil_q1)
                  * cascqn.qnet.algebra.library.fock_operators.Destroy(hs=Hil_q1))
            + w2 * (cascqn.qnet.algebra.library.fock_operators.Create(hs=Hil_q2)
                    * cascqn.qnet.algebra.library.fock_operators.Destroy(hs=Hil_q2)))
    assert convert_to_sympy_matrix(expr, expr.space) == sympy.Matrix(
                [[ 0,  0,   0,  0],
                 [ 0,  w2,  0,  0],
                 [ 0,  0,  w1,  0],
                 [ 0,  0,   0,  w1+w2]])

    J = sympy.symbols('J', real=True)
    expr = J * (cascqn.qnet.algebra.library.fock_operators.Create(hs=Hil_q1)
                * cascqn.qnet.algebra.library.fock_operators.Destroy(hs=Hil_q2)
                + cascqn.qnet.algebra.library.fock_operators.Destroy(hs=Hil_q1)
                * cascqn.qnet.algebra.library.fock_operators.Create(hs=Hil_q2))
    assert convert_to_sympy_matrix(expr, expr.space) == sympy.Matrix(
                [[ 0,  0,  0,  0],
                 [ 0,  0,  J,  0],
                 [ 0,  J,  0,  0],
                 [ 0,  0,  0,  0]])

    expr = cascqn.qnet.algebra.core.operator_algebra.Adjoint(
            cascqn.qnet.algebra.library.fock_operators.Create(hs=Hil))
    expr2 = cascqn.qnet.algebra.library.fock_operators.Destroy(hs=Hil)
    assert (convert_to_sympy_matrix(expr, expr.space)
            == convert_to_sympy_matrix(expr2, expr2.space))
