"""Space ordering, finite-level operators and fixed-size embeddings."""

import pytest
import sympy as sp

from cascqn import SpaceRegistry, qnet as q
from cascqn.qnet.algebra.core import hilbert_space_algebra as hs


def test_registration_order_and_subset_survive_later_registrations():
    reg = SpaceRegistry()
    z = reg.add("Z", ("g", "e"), label="Кубит")
    a = reg.add("A", ("g", "e"), label="Кубит")
    za = reg.tensor("A", "Z")
    reg.add("M", ("up", "down", "s"))
    assert reg["Z"] is z
    assert z.label == a.label and z.hs != a.hs
    assert za.ids == ("Z", "A")
    assert za.dimension == 4 and reg.tensor().dimension == 12
    assert reg.tensor("M", "A").ids == ("A", "M")
    assert reg.tensor("A").full_space == a.hs
    assert za.full_space.basis_labels == ("g,g", "g,e", "e,g", "e,e")
    assert za.matrix(q.IdentityOperator) == sp.eye(4)
    assert za.matrix(q.ZeroOperator) == sp.zeros(4)
    with pytest.raises(ValueError, match="full_space"):
        za.matrix(reg["M"].projector("s"))


def test_local_operators_in_mixed_dimensions():
    reg = SpaceRegistry()
    a = reg.add("Z", (0, 1))
    c = reg.add("C", ("g", "e", "s"))
    ac = reg.tensor()
    assert a.levels == ("0", "1")
    assert a.sigma(0, 1) == a.sigma("0", "1")
    assert c.sigma("s", "e").dag() == c.sigma("e", "s")
    assert c.ket("s") * c.ket("e").dag() == c.sigma("s", "e")
    assert c.sigma("g", "e") * c.sigma("e", "s") == c.sigma("g", "s")
    assert c.sigma("g", "e") * c.sigma("s", "e") == q.ZeroOperator
    assert c.sigma("e", "s") * c.sigma("s", "e") == c.projector("e")
    lc = sp.zeros(3)
    lc[2, 1] = 1
    la = sp.Matrix([[0, 1], [0, 0]])
    assert ac.matrix(c.sigma("s", "e")) == sp.kronecker_product(sp.eye(2), lc)
    assert ac.matrix(a.sigma(0, 1)) == sp.kronecker_product(la, sp.eye(3))
    assert ac.matrix(c.sigma("s", "e") * a.sigma(0, 1)) == sp.kronecker_product(la, lc)
    for k in range(6):
        i, j = divmod(k, 3)
        assert ac.full_space.basis_state(k) == a.ket(i) * c.ket(j)
        assert ac.full_space.basis_state(k - 6) == ac.full_space.basis_state(k)
    for k in (6, -7):
        with pytest.raises(IndexError):
            ac.full_space.basis_state(k)


def test_reject_invalid_registration_and_ambiguous_levels():
    reg = SpaceRegistry()
    with pytest.raises(ValueError):
        reg.tensor()
    for basis in ((), ("g", "g"), (0, "0"), ("g,e",), ("",), (True, 2)):
        with pytest.raises(ValueError):
            reg.add("Q", basis)
    for basis in ("ge", {"g", "e"}):
        with pytest.raises(TypeError):
            reg.add("Q", basis)
    site = reg.add("Q", ("g", "e"))
    with pytest.raises(ValueError):
        reg.add("Q", ("e", "g"))
    with pytest.raises(ValueError):
        reg.tensor("Q", "Q")
    with pytest.raises(KeyError):
        reg.tensor("other")
    for invalid in ("s", -1, 2, False):
        with pytest.raises(ValueError):
            site.sigma("g", invalid)
        with pytest.raises(ValueError):
            site.ket(invalid)


def test_symbolic_space_and_indexed_ket_do_not_enumerate_product(monkeypatch):
    def forbidden(*args):
        pytest.fail("Unexpected Cartesian product of all basis labels")

    monkeypatch.setattr(hs, "cartesian_product", forbidden)
    reg = SpaceRegistry()
    for i in range(32):
        reg.add(f"Spin{i}", ("0", "1"))
    product = reg.tensor()
    assert product.dimension == 2**32
    assert product.full_space.has_basis
    last = product.full_space.basis_state(product.dimension - 1)
    assert last.space == product.full_space
    assert all(ket.index == 1 for ket in last.operands)
