"""Independent matrix and physics checks for the local-node compiler."""

import pytest
import sympy as sp

from cascqn import Node, ParameterRegistry, SpaceRegistry, qnet as q


@pytest.fixture
def site():
    return SpaceRegistry().add("Q", ("g", "e"))


def clean(op):
    return op.expand().simplify_scalar()


def matrix(model, op):
    return q.convert_to_sympy_matrix(op, full_space=model.basis.hs)


def test_qubit_matches_manual_slh_and_snapshots_preserve_ports(site):
    g = sp.Symbol("gamma", nonnegative=True)
    det, phase = sp.symbols("Delta phi", real=True)
    node = Node(site, energies={"e": det}, ports=("line",))
    empty = node.compile()
    node.add_decay("line", source=1, target=0, rate=g, phase=phase)
    model = node.compile()
    expected = sp.sqrt(g) * sp.exp(sp.I * phase) * q.LocalSigma("g", "e", hs=site.hs)
    assert model.slh == q.SLH([[1]], [[expected]], det * site.projector("e"))
    assert empty.coupling("line") == q.ZeroOperator
    assert empty.slh.cdim == 1
    assert model.slh.Ls[0] == model.coupling("line")
    assert model.scattering_verified
    assert model.slh.substitute({g: 0}).cdim == 1
    with pytest.raises(KeyError):
        model.coupling("typo")


def test_loss_and_dephasing_have_different_effects(site):
    g, loss, deph = sp.symbols("gamma k gamma_phi", nonnegative=True)
    delta = sp.Symbol("Delta", real=True)
    node = Node(site, energies={"e": delta}, ports=("line", "loss", "phi"))
    node.add_decay("line", source="e", target="g", rate=g)
    node.add_decay("loss", source="e", target="g", rate=loss)
    node.add_dephasing("phi", lower="g", upper="e", rate=deph)
    model = node.compile()
    n, s = site.projector("e"), site.sigma("g", "e")
    assert model.ports == ("line", "loss", "phi")
    assert model.slh.S.shape == (3, 3)
    drift = model.slh.symbolic_heisenberg_eom
    assert clean(drift(n) + (g + loss) * n) == q.ZeroOperator
    assert clean(drift(s) + ((g + loss)/2 + deph + sp.I * delta) * s) == q.ZeroOperator


def test_shared_bath_creates_interference_between_decay_paths():
    site = SpaceRegistry().add("C", ("g", "e", "s"))
    alpha, beta = sp.symbols("alpha beta", complex=True)
    def derivative(shared):
        node = Node(site, ports=("a",) if shared else ("a", "b"))
        node.add_coupling("a", source="e", target="g", amplitude=alpha)
        node.add_coupling("a" if shared else "b", source="e", target="s", amplitude=beta)
        model = node.compile()
        rhs = model.slh.symbolic_master_equation(site.projector("e"))
        return matrix(model, clean(rhs))

    separate, shared = derivative(False), derivative(True)
    assert separate[0, 2] == 0
    assert sp.simplify(shared[0, 2] - alpha * sp.conjugate(beta)) == 0
    assert sp.simplify(shared[1, 1] - separate[1, 1]) == 0
    assert sp.simplify(shared.trace()) == sp.simplify(separate.trace()) == 0
    assert shared.H == shared


def test_complex_envelope_without_carrier_is_not_doubled(site):
    p = ParameterRegistry()
    omega = p.declare("Omega", "amplitude", node=site, time_dependent=True)
    phase = p.declare("phi", "phase")
    node = Node(site, time=p.t)
    node.add_drive(lower=0, upper=1, amplitude=omega, phase=phase)
    model = node.compile()
    assert model.slh.S.shape == (0, 0) and model.slh.L.shape == (0, 1)
    coeff = omega * sp.exp(-sp.I * phase) / 2
    assert matrix(model, model.slh.H) == sp.Matrix([[0, sp.conjugate(coeff)], [coeff, 0]])
    assert model.harmonics[0].frequency == 0
    assert p.t in model.slh.free_symbols


def test_exact_frame_matches_unitary_matrix_and_rwa_reconstructs_original(site):
    t, w, nu, phase = sp.symbols("t w nu phi", real=True)
    omega = sp.Symbol("Omega", complex=True)
    node = Node(site, energies={"e": w}, ports=("line",), time=t)
    node.add_decay("line", source="e", target="g", rate=4)
    node.add_drive(lower="g", upper="e", amplitude=omega, frequency=nu, phase=phase)
    lab = node.compile()
    rot = lab.in_frame({"e": nu}, fields={"line": nu})
    u = sp.diag(1, sp.exp(sp.I * nu * t))
    c = omega * sp.exp(-sp.I * (nu*t + phase))
    dipole = (c + sp.conjugate(c)) / 2
    h_lab = sp.Matrix([[0, dipole], [dipole, w]])
    h_rot = u * h_lab * u.H + sp.I * u.diff(t) * u.H
    assert (matrix(lab, lab.slh.H) - h_lab).applyfunc(sp.simplify) == sp.zeros(2)
    assert (matrix(rot, rot.slh.H) - h_rot).applyfunc(sp.simplify) == sp.zeros(2)
    assert lab.in_frame({1: nu}).coupling("line") == 2 * sp.exp(-sp.I*nu*t) * site.sigma(0, 1)
    assert rot.coupling("line") == lab.coupling("line")
    assert rot.level_frequencies == (0, nu) and rot.field_frequencies == (nu,)
    inverse = rot.in_frame({"e": -nu}, fields={"line": -nu})
    assert clean(inverse.slh.H - lab.slh.H) == q.ZeroOperator
    assert inverse.couplings == lab.couplings

    approx = rot.rwa(-2 * nu)
    assert not lab.discarded and not rot.discarded
    assert len(approx.discarded) == 1 and approx.discarded[0].frequency == 2 * nu
    omitted = approx.discarded[0].operator(t)
    assert clean(rot.slh.H - approx.slh.H - omitted) == q.ZeroOperator
    assert clean(approx.slh.H - approx.slh.H.dag()) == q.ZeroOperator
    z = omega * sp.exp(-sp.I * phase) / 2
    assert matrix(approx, approx.slh.H) == sp.Matrix([[0, sp.conjugate(z)], [z, w - nu]])
    assert approx.slh.L == rot.slh.L and approx.slh.S == rot.slh.S


def test_two_tones_retain_beat_and_record_drive_origin(site):
    nu, delta = sp.symbols("nu delta", real=True)
    node = Node(site)
    for amplitude, freq in [(2, nu), (4, nu + delta)]:
        node.add_drive(lower=0, upper=1, amplitude=amplitude, frequency=freq)
    rot = node.compile().in_frame({"e": nu})
    slow = rot.rwa(2*nu, 2*nu + delta)
    assert [term.drive_index for term in slow.discarded] == [0, 1]
    assert [term.frequency for term in slow.harmonics] == [0, -delta]
    assert matrix(slow, slow.slh.H)[1, 0] == 1 + 2*sp.exp(-sp.I*delta*node.time)
    for args in [(), (0,), (3*nu,), (2*nu, 3*nu)]:
        with pytest.raises(ValueError):
            rot.rwa(*args)


def test_scattering_operator_and_reference_frequencies(site):
    w, v = sp.symbols("w v", real=True)
    x = site.sigma("g", "e") + site.sigma("e", "g")
    node = Node(site, ports=("a", "b"), scattering=[[0, x], [1, 0]])
    model = node.compile().in_frame({"e": w}, fields={"a": v})
    assert model.scattering_verified
    t = node.time
    u = sp.diag(1, sp.exp(sp.I*w*t))
    target = sp.exp(sp.I*v*t) * u * sp.Matrix([[0, 1], [1, 0]]) * u.H
    assert (matrix(model, model.slh.S[0, 1]) - target).applyfunc(sp.simplify) == sp.zeros(2)
    assert matrix(model, model.slh.S[1, 0]) == sp.exp(-sp.I*v*t) * sp.eye(2)
    unknown = Node(site, ports=("line",), scattering=[[sp.Symbol("z")]]).compile()
    assert not unknown.scattering_verified


def test_invalid_declarations_do_not_modify_builder(site):
    node = Node(site, ports=("a",))
    for kwargs in [
        dict(ports=("a", "a")), dict(ports=("a",), scattering=sp.eye(2)),
        dict(ports=("a",), scattering=[[sp.Rational(1, 2)]]),
        dict(energies={"e": sp.I}), dict(energies={"x": 0}),
        dict(energies={1: 1, "e": 2}), dict(time=sp.Symbol("t")),
    ]:
        with pytest.raises(ValueError):
            Node(site, **kwargs)
    with pytest.raises(KeyError):
        node.add_decay("b", source=1, target=0, rate=1)
    with pytest.raises(ValueError):
        node.add_decay("a", source=1, target=0, rate=-1)
    with pytest.raises(ValueError):
        node.add_drive(lower=0, upper=0, amplitude=1)
    with pytest.raises(ValueError):
        node.add_dephasing("a", lower=0, upper=0, rate=1)
    with pytest.raises(ValueError):
        node.compile().in_frame({"e": node.time})
    with pytest.raises(KeyError):
        node.compile().in_frame({}, fields={"missing": 1})
    assert node.compile().couplings == (q.ZeroOperator,)
    assert node.compile().slh.H == q.ZeroOperator
