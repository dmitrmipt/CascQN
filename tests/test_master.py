"""Analytic edits, native Liouville propagation and physical consistency."""

import numpy as np
import pytest
import sympy as sp

from cascqn import (Node, ParameterRegistry, QuantumNetwork, SpaceRegistry, cascade,
                    master_equation, qnet as q, simulate, to_qutip)

qt = pytest.importorskip("qutip")


def atom():
    site = SpaceRegistry().add("Q", ("g", "e"))
    return site, Node(site, ports=("out",)).add_decay("out", source=1, target=0, rate=1)


def test_the_edited_equation_is_the_only_generator():
    a, node = atom()
    n, s = a.projector("e"), a.sigma(0, 1)
    original = master_equation(node)
    corrected = original.add_term(q.lindblad(s.dag()), label="incoherent pump")
    assert not original.history and corrected.history == ("incoherent pump",)
    assert original.rhs(n) == node.compile().slh.symbolic_master_equation(n).expand().simplify_scalar()
    t = np.linspace(0, 4, 61)
    kwargs = dict(initial={"Q": 0}, times=t, observables={"P": n}, outputs="out")
    ref = simulate(original, **kwargs)
    run = simulate(corrected, **kwargs)
    np.testing.assert_allclose(ref["P"], 0, atol=1e-12)
    np.testing.assert_allclose(run["P"], (1 - np.exp(-2*t))/2, atol=1e-7)
    np.testing.assert_allclose(run["out"], run["P"])
    assert run.diagnostics["generator_checks"] == 1
    assert run.solver == "qutip.liouvillian"
    frozen = original.with_generator(q.ZeroSuperOperator, label="switch off", outputs={})
    np.testing.assert_allclose(simulate(frozen, {"Q": 1}, t, observables={"n": n})["n"], 1)
    with pytest.raises(KeyError):
        simulate(frozen, **kwargs)


def test_replacing_terms_and_output_map_does_not_need_unused_parameter():
    site, _ = atom()
    g = sp.Symbol("g", nonnegative=True)
    source = Node(site, ports=("out",)).add_decay("out", source=1, target=0, rate=g)
    s = site.sigma(0, 1)
    eq = master_equation(source).with_generator(
        -sp.I * q.commutator(s + s.dag()), label="Hamiltonian only", outputs={"probe": s})
    t = np.linspace(0, np.pi, 121)
    out = simulate(eq, {"Q": 0}, t, outputs="probe")
    np.testing.assert_allclose(out["probe"], np.sin(t)**2, atol=3e-7)


def test_multiport_subsystem_terms_are_embedded_before_vectorization():
    sites = SpaceRegistry()
    a = sites.add("A", ("g", "e"))
    b = sites.add("B", ("g", "m", "e"))
    x = Node(a, ports=("a",)).add_decay("a", source=1, target=0, rate=1)
    y = Node(b, ports=("b",)).add_decay("b", source=2, target=0, rate=2)
    model = QuantumNetwork(y, x).connect("A.a", "B.b").compile(inputs={"A.a": 1j})
    ref = to_qutip(model)
    eq = master_equation(model)
    numeric = to_qutip(eq)
    assert numeric.validate() == 1
    assert numeric.generator == qt.liouvillian(ref.H, ref.c_ops)
    extra = q.lindblad(b.sigma(1, 2))
    edited = to_qutip(eq.add_term(extra, label="side decay"))
    assert edited.generator == numeric.generator + qt.lindblad_dissipator(ref.operator(b.sigma(1, 2)))


def test_dynamic_generator_reuses_the_same_envelope_and_outputs():
    site, node = atom()
    p = ParameterRegistry()
    w = p.declare("Omega", "amplitude", time_dependent=True)
    node.add_drive(lower="g", upper="e", amplitude=w)
    base = master_equation(node)
    t = np.linspace(0, 4, 41)
    kwargs = dict(initial={"Q": 0}, times=t, outputs="out", values={w: lambda t: (1+1j)*np.cos(t)},
                  registry=p)
    qobj = simulate(node, **kwargs)
    direct = simulate(base, **kwargs)
    np.testing.assert_allclose(direct["out"], qobj["out"], atol=1e-8)
    assert direct.diagnostics["generator_checks"] == len(t)
    time_rate = (1 + sp.cos(p.t)) * q.lindblad(site.sigma(0, 1))
    corrected = base.add_term(time_rate, label="time-dependent loss")
    numeric = to_qutip(corrected, values={w: 0}, registry=p, dynamic=True)
    assert isinstance(numeric.generator, qt.QobjEvo)
    run = simulate(numeric, {"Q": 1}, t, outputs="out")
    np.testing.assert_allclose(run["out"], np.exp(-2*t - np.sin(t)), atol=1e-7)


def test_invalid_edits_are_reported_before_solving():
    site, node = atom()
    n = site.projector(1)
    base = master_equation(node)
    for label, term in [("trace", q.SPre(n)), ("Hermiticity", q.commutator(n)),
                        ("positivity", -q.lindblad(site.sigma(0, 1)))]:
        eq = base.with_generator(term, label=label)
        with pytest.raises(ValueError, match=label):
            simulate(eq, {"Q": 1}, [0, 1])
    with pytest.raises(TypeError, match="superoperator"):
        base.with_generator(n, label="not super")
    with pytest.raises(ValueError, match="outside"):
        other = SpaceRegistry().add("B", ("g", "e"))
        base.add_term(q.lindblad(other.sigma(0, 1)), label="wrong site")
    with pytest.raises(ValueError, match="label"):
        base.add_term(q.lindblad(n), label="")


def test_two_qubit_cascade_against_both_other_methods():
    from cascqn import close_moments
    reg = SpaceRegistry()
    a, b = [reg.add(k, ("g", "e")) for k in "AB"]
    model = cascade(*(Node(site, ports=("line",)).add_decay("line", source=1, target=0, rate=1)
                      for site in (a, b)), phase=sp.pi/3, efficiency=sp.Rational(1, 2))
    eq = master_equation(model)
    closure = close_moments(model, b.projector(1), outputs=model.output_ports)
    kwargs = dict(initial={"A": "e", "B": "g"}, times=np.linspace(0, 4, 31),
                  observables={"B": b.projector(1)}, outputs=model.output_ports)
    runs = [simulate(x, **kwargs) for x in (model, closure, eq)]
    for key in ("B", *model.output_ports):
        for res in runs[1:]:
            np.testing.assert_allclose(res[key], runs[0][key], atol=1e-7)
