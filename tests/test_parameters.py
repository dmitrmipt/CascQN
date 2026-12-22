"""Physical assumptions, symbol ownership and substitution at the SLH boundary."""

import pytest
import sympy as sp

from cascqn import ParameterRegistry, SpaceRegistry, angular_frequency, qnet as q


def test_parameter_identity_and_metadata():
    p, sites = ParameterRegistry(), SpaceRegistry()
    a, b = [sites.add(name, (0, 1), label="qubit") for name in ("A", "B")]
    ga, gb = [p.declare("gamma", "rate", node=s) for s in (a, b)]
    shared = p.declare("gamma", "rate")
    assert len({ga, gb, shared}) == 3
    assert ga is p.declare("gamma", "rate", node=a)
    assert ga.is_nonnegative and not ga.is_positive
    assert p[ga].node_id == "A" and p[gb].node_id == "B"
    assert p[shared].node_id is None
    assert p[ga].unit == "1/s"
    assert p.t.is_real and p[p.t].unit == "s"
    assert [r.symbol for r in p] == [p.t, ga, gb, shared]
    for kind in ("detuning", "phase", "amplitude"):
        with pytest.raises(ValueError, match="Conflicting"):
            p.declare("gamma", kind, node=a)
    with pytest.raises(ValueError, match="Conflicting"):
        p.declare("gamma_A", "rate")
    with pytest.raises(ValueError, match="Conflicting"):
        p.declare("gamma", "rate", time_dependent=True)
    with pytest.raises(ValueError, match="Unknown"):
        p.declare("bad", "speed")
    with pytest.raises(KeyError):
        p.substitute(ga, {sp.Symbol("typo"): 0})


def test_physical_units_and_numeric_boundaries():
    p = ParameterRegistry()
    rate = p.declare("gamma", "rate")
    delta = p.declare("Delta", "detuning")
    eta = p.declare("eta", "efficiency")
    phi = p.declare("phi", "phase")
    omega = p.declare("Omega", "amplitude")
    assert delta.is_real and delta.is_positive is None
    assert p.substitute(delta, {delta: angular_frequency(-2)}) == -4 * sp.pi
    assert p.substitute(omega, {omega: 2 + 3 * sp.I}) == 2 + 3 * sp.I
    assert p.substitute(sp.sqrt(rate), {rate: 0}) == 0
    for value in (0, 1, sp.Rational(1, 4)):
        coeff = sp.sqrt(eta) * sp.exp(sp.I * phi)
        assert p.substitute(coeff, {eta: value, phi: sp.pi / 2}) == sp.sqrt(value) * sp.I
    for symbol, invalid in [(rate, -1), (eta, -0.2), (eta, 1.01), (phi, sp.I),
                            (p.t, sp.I), (delta, sp.I), (omega, sp.nan),
                            (omega, sp.zoo), (rate, float("inf"))]:
        with pytest.raises(ValueError):
            p.substitute(symbol, {symbol: invalid})
    for invalid in (True, None, "1+2", sp.Matrix([[2]])):
        with pytest.raises(TypeError):
            p.substitute(omega, {omega: invalid})
    with pytest.raises(ValueError, match="units"):
        p.substitute(delta, {delta: rate})
    with pytest.raises(ValueError, match="real"):
        angular_frequency(sp.I)


def test_dependencies_and_cycles():
    p = ParameterRegistry()
    r1, r2, r3 = [p.declare(name, "rate") for name in ("r1", "r2", "r3")]
    assert p.substitute(r1, {r1: r2, r2: r3, r3: 7}) == 7
    assert p.substitute(r1, {r3: 7, r2: r3, r1: r2}) == 7
    assert p.substitute(r1, {r1: r1}) == r1
    with pytest.raises(ValueError, match="Cyclic"):
        p.substitute(r1, {r1: r2, r2: r1})
    eta = p.declare("eta", "efficiency")
    with pytest.raises(ValueError, match="0, 1"):
        p.substitute(eta, {eta: 2 * r1, r1: 1})


def test_time_envelope_and_conjugate_are_evaluated_together():
    p, sites = ParameterRegistry(), SpaceRegistry()
    a = sites.add("A", ("g", "e"))
    omega = p.declare("Omega", "amplitude", node=a, time_dependent=True)
    nu = p.declare("nu", "frequency")
    assert p[omega].time_dependent and p[nu].unit == "rad/s"
    sa = a.sigma("g", "e")
    h = (omega * sa.dag() + sp.conjugate(omega) * sa) / 2
    values = {omega: 2 * sp.exp(sp.I * nu * p.t), nu: angular_frequency(1),
              p.t: sp.Rational(1, 4)}
    m = sites.tensor().matrix
    assert p.substitute(omega, values) == sp.I * 2
    assert m(p.substitute(h, values)) == sp.Matrix([[0, -sp.I], [sp.I, 0]])
    assert p.substitute(m(h), values) == m(p.substitute(h, values))
    assert p.t in h.free_symbols


def test_slh_substitutions_preserve_physical_dimensions_and_ports():
    p, sites = ParameterRegistry(), SpaceRegistry()
    a = sites.add("A", ("g", "e"))
    b = sites.add("B", ("g", "e"))
    ab = sites.tensor()
    ga, gb = (p.declare("gamma", "rate", node=site) for site in (a, b))
    shared = p.declare("gamma", "rate")
    phi = p.declare("phi", "phase")
    sa, sb = a.sigma(0, 1), b.sigma(0, 1)
    first = q.SLH([[1]], [[sp.sqrt(ga) * sa]], 0)
    second = q.SLH([[1]], [[sp.sqrt(gb) * sb]], 0)
    net = (second << q.PhaseCC(phase=phi) << first).toSLH()
    one = p.substitute(net, {ga: 0, gb: 4})
    none = p.substitute(net, {ga: shared, gb: shared, shared: 0, phi: 0})
    assert one.space == b.hs and one.H == q.ZeroOperator
    assert ab.matrix(one.Ls[0]) == 2 * sp.kronecker_product(sp.eye(2), sp.Matrix([[0, 1], [0, 0]]))
    assert none.space == q.TrivialSpace and none.cdim == 1
    assert ab.matrix(none.H) == ab.matrix(none.Ls[0]) == sp.zeros(4)
    assert ab.matrix(none.S[0, 0]) == sp.eye(4)
    assert net.space == ab.full_space and ga in net.free_symbols
