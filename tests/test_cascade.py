"""Checks of the two-node series connection against independent identities."""

import pytest
import sympy as sp

from cascqn import Node, ParameterRegistry, SpaceRegistry, cascade, qnet as q


sites = SpaceRegistry()
a, b = (sites.add(name, ("g", "e")) for name in ("A", "B"))
sa, sb = (site.sigma("g", "e") for site in (a, b))
na, nb = (site.projector("e") for site in (a, b))
ga, gb, ka, kb, eta = sp.symbols("ga gb ka kb eta", nonnegative=True)
da, db, phi = sp.symbols("da db phi", real=True)
oa, ob, beta = sp.symbols("oa ob beta", complex=True)
tau = sp.sqrt(eta) * sp.exp(sp.I * phi)
r = sp.sqrt(1 - eta)


def qubit(site, gamma, kappa, delta, omega):
    atom = Node(site, energies={"e": delta}, ports=("line", "loss"))
    atom.add_decay("line", source="e", target="g", rate=gamma)
    atom.add_decay("loss", source="e", target="g", rate=kappa)
    atom.add_drive(lower="g", upper="e", amplitude=omega)
    return atom.compile()


A = qubit(a, ga, ka, da, oa)
B = qubit(b, gb, kb, db, ob)


@pytest.fixture(scope="module")
def model():
    return cascade(A, B, phase=phi, efficiency=eta)


def test_one_channel_matches_manual_series_product_and_snapshots_nodes():
    first = Node(a, ports=("line",)).add_decay("line", source=1, target=0, rate=ga)
    second = Node(b, ports=("line",)).add_decay("line", source=1, target=0, rate=gb)
    net = cascade(first, second.compile(), phase=phi)
    manual = (second.compile().slh << q.PhaseCC(phase=phi) << first.compile().slh).toSLH()
    first.add_drive(lower=0, upper=1, amplitude=oa)
    assert net.slh == manual
    assert net.H_drive == q.ZeroOperator
    assert net.input_ports == ("A.line",)
    assert net.output_ports == ("B.line",)
    assert net.scattering_verified


def test_lossy_cascade_against_two_qubit_matrices(model):
    assert model.space.ids == ("A", "B")
    assert model.input_ports == ("A.line", "vacuum", "A.loss", "B.loss")
    assert model.output_ports == ("B.line", "link_loss", "A.loss", "B.loss")
    s = model.slh.S
    for product in (s.H * s, s * s.H):
        assert model.simplify(product) == q.identity_matrix(4) * q.IdentityOperator
    # Independent representation in the order gg, ge, eg, ee.
    sm = sp.Matrix([[0, 1], [0, 0]])
    u = sp.kronecker_product(sm, sp.eye(2))
    v = sp.kronecker_product(sp.eye(2), sm)
    ca, cb = sp.sqrt(ga) * u, sp.sqrt(gb) * v
    jumps = (tau * ca + cb, r * ca, sp.sqrt(ka) * u, sp.sqrt(kb) * v)
    for port, expected in zip(model.output_ports, jumps):
        assert model.space.matrix(model.coupling(port)) == expected
    x = cb.H * tau * ca
    h0 = da * u.H * u + db * v.H * v
    drive = (oa * u.H + ob * v.H) / 2
    expected = h0 + drive + drive.H + (x - x.H) / (2 * sp.I)
    assert sp.simplify(model.space.matrix(model.slh.H) - expected) == sp.zeros(4)
    assert model.simplify(model.slh.H - model.slh.H.dag()) == q.ZeroOperator


def test_upstream_autonomy_and_downstream_sign(model):
    for i in a.levels:
        for j in a.levels:
            op = a.sigma(i, j)
            local = A.slh.symbolic_heisenberg_eom(op)
            assert model.simplify(model.drift(op) - local) == q.ZeroOperator
    x = sp.sqrt(gb) * sb.dag() * tau * sp.sqrt(ga) * sa
    correction = model.drift(nb) - B.slh.symbolic_heisenberg_eom(nb)
    assert model.simplify(correction + x + x.dag()) == q.ZeroOperator


@pytest.mark.parametrize("amplitude", [0, beta])
def test_excitation_balance_including_all_reservoirs(amplitude):
    net = cascade(A, B, phase=phi, efficiency=eta, input_amplitude=amplitude)
    n = na + nb
    outflow = sum(net.flux(name) for name in net.output_ports)
    local = sp.I * (net.H_drive * n - n * net.H_drive)
    inflow = amplitude * sp.conjugate(amplitude) * q.IdentityOperator
    assert net.simplify(net.drift(n) + outflow - local - inflow) == q.ZeroOperator


def test_coherent_displacement_and_driven_upstream():
    net = cascade(A, B, phase=phi, efficiency=eta, input_amplitude=beta)
    ca, cb = A.coupling("line"), B.coupling("line")
    shifted = ca + beta * q.IdentityOperator
    assert net.simplify(net.coupling("B.line") - cb - tau * shifted) == q.ZeroOperator
    assert net.simplify(net.coupling("link_loss") - r * shifted) == q.ZeroOperator
    x = (ca.dag() + tau * cb.dag()) * beta
    assert net.simplify(net.H_input - (x - x.dag()) / (2 * sp.I)) == q.ZeroOperator
    local = A.slh.coherent_input(beta, 0)
    assert net.simplify(net.drift(sa) - local.symbolic_heisenberg_eom(sa)) == q.ZeroOperator


def test_loss_limits_and_fixed_basis():
    blocked = cascade(A, B, efficiency=0, phase=phi)
    assert blocked.H_cascade == q.ZeroOperator
    assert blocked.coupling("link_loss") == A.coupling("line")
    assert blocked.coupling("B.line") == B.coupling("line")
    assert blocked.simplify(blocked.drift(nb) - B.slh.symbolic_heisenberg_eom(nb)) == q.ZeroOperator
    direct = cascade(A, B, phase=phi)
    open_line = cascade(A, B, efficiency=1, phase=phi)
    assert open_line.H_cascade == direct.H_cascade
    assert open_line.coupling("B.line") == direct.coupling("B.line")
    assert open_line.space.matrix(open_line.coupling("link_loss")) == sp.zeros(4)
    assert cascade(B, A).space.ids == ("A", "B")


def test_named_port_routing_with_downstream_scattering():
    # B sends its second input into its first output and vice versa.
    first = Node(a, ports=("aux", "send"))
    first.add_decay("send", source=1, target=0, rate=1)
    second = Node(b, ports=("other", "receive"), scattering=[[0, 1], [1, 0]])
    second.add_decay("other", source=1, target=0, rate=1)
    net = cascade(first, second, out_port="send", in_port="receive", phase=sp.pi / 2)
    assert net.output_ports == ("B.receive", "A.aux", "B.other")
    assert net.slh.S == q.Matrix([[0, 0, 1], [0, 1, 0], [sp.I, 0, 0]]) * q.IdentityOperator
    assert net.coupling("B.receive") == q.ZeroOperator
    assert net.coupling("B.other") == sb + sp.I * sa
    exchange = (sb.dag() * sa + sa.dag() * sb) / 2
    assert net.simplify(net.H_cascade - exchange) == q.ZeroOperator


def test_field_units_and_time_dependent_input():
    p = ParameterRegistry()
    field = p.declare("beta", "field_amplitude", time_dependent=True)
    rabi = p.declare("Omega", "amplitude")
    assert p[field].unit == "1/sqrt(s)"
    with pytest.raises(ValueError, match="units"):
        p.substitute(field, {field: rabi})
    net = cascade(A, B, input_amplitude=field)
    unshifted = cascade(A, B)
    assert p.substitute(net.slh.L, {field: 0}) == unshifted.slh.L
    assert p.substitute(net.slh.H, {field: 0}) == unshifted.slh.H


def test_frames_and_unconnected_references():
    left = A.in_frame({}, fields={"line": 5, "loss": 3})
    with pytest.raises(ValueError, match="reference frequencies"):
        cascade(left, B)
    right = B.in_frame({}, fields={"line": 5, "loss": 2})
    net = cascade(left, right, efficiency=eta)
    assert net.field_frequencies == (5, 5, 3, 2)


@pytest.mark.parametrize("value", [-1, 1.1, sp.I, sp.oo, eta + 2])
def test_invalid_transmission(value):
    with pytest.raises(ValueError):
        cascade(A, B, efficiency=value)


def test_invalid_connection(model):
    with pytest.raises(ValueError, match="distinct"):
        cascade(A, A)
    with pytest.raises(ValueError, match="time"):
        cascade(A, Node(b, ports=("line",), time=sp.Symbol("s", real=True)))
    with pytest.raises(ValueError, match="real"):
        cascade(A, B, phase=sp.I)
    with pytest.raises(KeyError, match="unknown port"):
        cascade(A, B, in_port="typo")
    with pytest.raises(KeyError, match="Unknown output"):
        model.flux("vacuum")
