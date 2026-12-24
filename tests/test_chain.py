"""Independent checks of directed SLH chains, causal prefixes and reservoirs."""

import pytest
import sympy as sp

from cascqn import Link, Node, SpaceRegistry, cascade, chain, close_moments, qnet as q


def sites(count):
    registry = SpaceRegistry()
    return [registry.add(f"Q{k}", ("g", "e")) for k in range(1, count + 1)]


def atom(site, *, rate=1, loss=0, drive=0):
    ports = ("line", "loss") if loss else ("line",)
    node = Node(site, ports=ports)
    node.add_decay("line", source=1, target=0, rate=rate)
    if loss:
        node.add_decay("loss", source=1, target=0, rate=loss)
    if drive:
        node.add_drive(lower=0, upper=1, amplitude=drive)
    return node


def test_single_site_and_two_node_compatibility():
    a, b = sites(2)
    first, second = atom(a, loss=1), atom(b, drive=2).compile()
    single = chain([first])
    assert single.slh == first.compile().slh
    assert single.space.dimension == 2
    assert single.H_cascade == q.ZeroOperator
    assert single.links == single.link_loss_ports == ()
    link = Link(phase=sp.pi / 2, efficiency=sp.Rational(1, 4))
    net = chain([first, second], links=[link], input_amplitude=sp.I)
    old = cascade(first, second, phase=link.phase, efficiency=link.efficiency,
                  input_amplitude=sp.I)
    assert net.slh == old.slh
    assert net.phase == link.phase and net.efficiency == link.efficiency
    assert net.upstream is net.nodes[0] and net.downstream is second
    assert net.output_ports == ("Q2.line", "link_loss", "Q1.loss")
    assert net.link_loss_ports == ("link_loss",)
    first.add_drive(lower=0, upper=1, amplitude=3)
    assert net.prefix(1).H_drive == q.ZeroOperator
    assert net.prefix(2) is net


def test_two_symbolic_links_have_independent_vacua_and_a_long_range_term():
    a, b, c = sites(3)
    sa, sb, sc = (site.sigma(0, 1) for site in (a, b, c))
    p, qphase = sp.symbols("phi_1 phi_2", real=True)
    e, f = sp.symbols("eta_1 eta_2", nonnegative=True)
    net = chain(map(atom, (a, b, c)), links=[Link(p, e), Link(qphase, f)])
    assert net.input_ports == ("Q1.line", "vacuum_1", "vacuum_2")
    assert net.output_ports == ("Q3.line", "link_loss_1", "link_loss_2")
    assert net.link_loss_ports == net.output_ports[1:]
    u, v = sp.sqrt(e) * sp.exp(sp.I * p), sp.sqrt(f) * sp.exp(sp.I * qphase)
    assert net.links[0].transmission == u
    expected = [sc + v * sb + u * v * sa, sp.sqrt(1 - e) * sa,
                sp.sqrt(1 - f) * (sb + u * sa)]
    for name, op in zip(net.output_ports, expected):
        assert net.simplify(net.coupling(name) - op) == q.ZeroOperator
    x = sb.dag() * u * sa + sc.dag() * v * sb + sc.dag() * u * v * sa
    assert net.simplify(net.H_cascade - (x - x.dag()) / (2 * sp.I)) == q.ZeroOperator
    for s in (net.slh.S.H * net.slh.S, net.slh.S * net.slh.S.H):
        assert net.simplify(s) == q.identity_matrix(3) * q.IdentityOperator


def test_associativity_against_independent_groupings():
    # Group four components from the right and in pairs instead of a left fold.
    nodes = [atom(site, rate=k*k, drive=k).compile() for k, site in enumerate(sites(4), 1)]
    angles = (sp.pi / 2, sp.pi, -sp.pi / 2)
    model = chain(nodes, links=[Link(angle) for angle in angles])
    a, b, c, d = (node.slh for node in nodes)
    p, r, s = (q.PhaseCC(phase=angle).toSLH() for angle in angles)
    ab = b.series_with_slh(p.series_with_slh(a))
    cd = d.series_with_slh(s.series_with_slh(c))
    paired = cd.series_with_slh(r.series_with_slh(ab))
    right = d
    for component in (s, c, r, b, p, a):
        right = right.series_with_slh(component)
    for ref in (paired, right):
        assert model.simplify(model.slh.S[0, 0] - ref.S[0, 0]) == q.ZeroOperator
        assert model.simplify(model.slh.Ls[0] - ref.Ls[0]) == q.ZeroOperator
        assert model.simplify(model.slh.H - ref.H) == q.ZeroOperator


def matrix_drift(net):
    """Matrix adjoint Lindblad generator, independent of symbolic_heisenberg_eom."""
    matrix = net.space.matrix
    h = matrix(net.slh.H.expand())
    jumps = [matrix(jump.expand()) for jump in net.slh.Ls]
    damping = sum((j.H * j for j in jumps), sp.zeros(h.rows))

    def apply(op):
        result = sp.I * (h * op - op * h) - (damping * op + op * damping) / 2
        for j in jumps:
            result += j.H * op * j
        return result.applyfunc(sp.expand)

    return apply


@pytest.fixture(scope="module")
def driven():
    a, b, c = sites(3)
    return chain([atom(a, loss=1, drive=1 + sp.I), atom(b, loss=4, drive=-2),
                  atom(c, loss=9, drive=sp.I)],
                 links=[Link(sp.pi / 2, sp.Rational(9, 25)),
                        Link(sp.pi, sp.Rational(16, 25))], input_amplitude=1 - sp.I)


def test_every_operator_of_every_proper_prefix_is_autonomous(driven):
    full = matrix_drift(driven)
    for k in (1, 2):
        prefix = driven.prefix(k)
        assert prefix.input_amplitude == driven.input_amplitude
        restrict = matrix_drift(prefix)
        size = prefix.space.dimension
        unused = sp.eye(driven.space.dimension // size)
        for i in range(size):
            for j in range(size):
                op = sp.zeros(size)
                op[i, j] = 1
                assert full(sp.kronecker_product(op, unused)) == sp.kronecker_product(
                    restrict(op), unused)


def test_independent_local_losses_and_coherent_input_balance(driven):
    assert driven.output_ports[3:] == ("Q1.loss", "Q2.loss", "Q3.loss")
    for k, node in enumerate(driven.nodes, 1):
        assert driven.coupling(f"Q{k}.loss") == k * node.basis.sigma(0, 1)
    n = sum(node.basis.projector(1) for node in driven.nodes)
    pump = sp.I * (driven.H_drive * n - n * driven.H_drive)
    out = sum(driven.flux(name) for name in driven.output_ports)
    assert driven.simplify(driven.drift(n) + out - pump - 2 * q.IdentityOperator) == q.ZeroOperator
    pieces = driven.H0 + driven.H_drive + driven.H_cascade + driven.H_input
    assert driven.simplify(driven.slh.H - pieces) == q.ZeroOperator


def test_five_nodes_mixed_links_and_blocked_path():
    group = sites(5)
    sa, sb, sc, sd, se = (s.sigma(0, 1) for s in group)
    model = chain(map(atom, group), links=[Link(), Link(efficiency=0), Link(sp.pi),
                                           Link(efficiency=1)])
    assert model.link_loss_ports == (None, "link_loss_2", None, "link_loss_4")
    assert model.space.dimension == 32
    assert model.simplify(model.coupling("Q5.line") - (se + sd - sc)) == q.ZeroOperator
    assert model.coupling("link_loss_2") == sa + sb
    assert model.coupling("link_loss_4") == q.ZeroOperator
    assert model.drift(group[2].projector(1)) == -group[2].projector(1)


def test_selected_ports_scattering_reordered_basis_and_qutrit():
    registry = SpaceRegistry()
    c = registry.add("C", ("0", "1"))
    a = registry.add("A", ("0", "1"))
    b = registry.add("B", ("g", "e", "s"))
    first = Node(a, ports=("aux", "send")).add_decay("send", source=1, target=0, rate=1)
    middle = Node(b, ports=("side", "bus"), scattering=[[0, 1], [1, 0]])
    middle.add_decay("bus", source=1, target=2, rate=4)
    last = Node(c, ports=("receive",))
    net = chain([first, middle, last], ports=("send", "bus", "receive"), input_amplitude=3)
    assert net.space.ids == ("C", "A", "B")
    assert net.space.dimension == 12
    assert net.prefix(2).line_ports == ("send", "bus")
    assert net.output_ports == ("C.receive", "A.aux", "B.side")
    assert net.coupling("B.side") == a.sigma(0, 1) + 3 * q.IdentityOperator
    assert net.coupling("C.receive") == 2 * b.sigma(2, 1)
    assert net.scattering_verified


def test_closure_reaches_the_third_site_and_preserves_prefixes():
    group = sites(3)
    model = chain(map(atom, group))
    na, nb, nc = (s.projector(1) for s in group)
    assert close_moments(model, na).operators == (na,)
    pair = close_moments(model, nb)
    short = close_moments(model.prefix(2), nb)
    assert pair.operators == short.operators and pair.A == short.A and pair.b == short.b
    full = close_moments(model, nc)
    assert len(full.operators) == 19 and na * nb * nc in full.operators
    assert sp.simplify(full.derivative(na + nb + nc) + full.flux("Q3.line")) == 0


def test_shared_frame_and_independent_references():
    group = [atom(s, loss=1).compile() for s in sites(3)]
    rotated = [node.in_frame({}, fields={"line": 7, "loss": k})
               for k, node in enumerate(group)]
    with pytest.raises(ValueError, match="reference frequencies"):
        chain([*rotated[:2], group[2]])
    net = chain(rotated, links=[Link(efficiency=1), Link()])
    assert net.field_frequencies == (7, 7, 0, 1, 2)


def test_rejected_configurations():
    a, b, c = sites(3)
    nodes = list(map(atom, (a, b, c)))
    with pytest.raises(ValueError, match="at least one"):
        chain([])
    with pytest.raises(TypeError, match="ordered"):
        chain(set(nodes))
    with pytest.raises(ValueError, match="distinct"):
        chain([*nodes, nodes[0]])
    with pytest.raises(ValueError, match="2 links"):
        chain(nodes, links=[Link()])
    with pytest.raises(TypeError, match="Link"):
        chain(nodes, links=[Link(), 1])
    with pytest.raises(ValueError, match="3 port"):
        chain(nodes, ports=("line",))
    with pytest.raises(KeyError, match="Q3"):
        chain(nodes, ports=("line", "line", "missing"))
    with pytest.raises(ValueError, match="time"):
        chain([*nodes[:2], Node(c, ports=("line",), time=sp.Symbol("s", real=True))])
    net = chain(nodes)
    for invalid in (0, -1, 4, True, 1.5):
        with pytest.raises(ValueError, match="Prefix"):
            net.prefix(invalid)
