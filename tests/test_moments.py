"""Physical and algebraic checks for exact expectation-value closure."""

import pytest
import sympy as sp

from cascqn import Node, ParameterRegistry, SpaceRegistry, cascade, close_moments, qnet as q


sites = SpaceRegistry()
a, b = (sites.add(name, ("g", "e")) for name in ("A", "B"))
sa, sb = (site.sigma(0, 1) for site in (a, b))
na, nb = (site.projector(1) for site in (a, b))
c = sa.dag() * sb
pair = na * nb
ga, gb, eta = sp.symbols("ga gb eta", nonnegative=True)
da, db, phi = sp.symbols("da db phi", real=True)


def qubit(site, gamma, delta=0, drive=0, loss=0):
    node = Node(site, energies={1: delta}, ports=("line", "loss"))
    node.add_decay("line", source=1, target=0, rate=gamma)
    node.add_decay("loss", source=1, target=0, rate=loss)
    if drive != 0:
        node.add_drive(lower=0, upper=1, amplitude=drive)
    return node


@pytest.fixture(scope="module")
def passive():
    return cascade(qubit(a, ga, da), qubit(b, gb, db), efficiency=eta, phase=phi)


def test_only_reachable_moments_and_passive_equations(passive):
    system = close_moments(passive, nb)
    assert list(map(set, system.layers)) == [{nb}, {c, c.dag()}, {na, pair}]
    assert system.A.shape == (5, 5) and system.b == sp.zeros(5, 1)
    assert system.rhs == system.A * system.moments + system.b
    assert len(system.equations) == 5
    m = system.mean
    h = sp.exp(sp.I * phi) * sp.sqrt(ga * gb * eta)
    expected = {
        na: -ga * m(na),
        nb: -gb * m(nb) - h * m(c.dag()) - sp.conjugate(h) * m(c),
        pair: -(ga + gb) * m(pair),
        c: (sp.I * (da - db) - (ga + gb) / 2) * m(c) + h * (2 * m(pair) - m(na)),
    }
    for op, rhs in expected.items():
        assert sp.simplify(system.derivative(op) - rhs) == 0
    for op, eq in zip(system.operators, system.equations):
        assert eq.lhs == m(op).diff(system.time)
        assert eq.rhs == system.derivative(op)


def test_upstream_and_cut_line_do_not_acquire_spurious_correlations(passive):
    upstream = close_moments(passive, [na, na, 3 * na, q.IdentityOperator])
    assert upstream.operators == (na,)
    assert upstream.A == sp.Matrix([[-ga]])
    with pytest.raises(ValueError, match="outside this closure"):
        upstream.mean(nb)
    with pytest.raises(ValueError, match="outside this closure"):
        upstream.flux("B.line")
    blocked = cascade(passive.upstream, passive.downstream, efficiency=0)
    assert close_moments(blocked, nb).operators == (nb,)
    assert close_moments(blocked, outputs="link_loss").operators == (na,)


def test_flux_as_seed_and_balance(passive):
    system = close_moments(passive, outputs=passive.output_ports)
    assert set(system.operators) == {na, nb, pair, c, c.dag()}
    total = sum(system.flux(name) for name in passive.output_ports)
    assert sp.simplify(system.derivative(na + nb) + total) == 0
    assert system.flux("A.loss") == 0
    assert sp.simplify(system.flux("link_loss") - ga * (1 - eta) * system.mean(na)) == 0
    assert system.flux("B.line") == system.mean(passive.flux("B.line"))


def test_full_driven_cascade_against_matrix_lindblad_generator():
    # Exact complex coefficients probe phases, displacement and both local losses.
    net = cascade(qubit(a, 4, 1, 1 + sp.I, 1), qubit(b, 1, -2, 2 - sp.I, 4),
                  phase=sp.pi / 2, efficiency=sp.Rational(9, 25), input_amplitude=1 + sp.I)
    system = close_moments(net, nb)
    assert len(system.operators) == net.space.dimension**2 - 1 == 15
    assert system.b != sp.zeros(15, 1)
    # Compare every matrix element, including the coefficient of the identity.
    matrix = net.space.matrix
    h = matrix(net.slh.H)
    jumps = [matrix(j) for j in net.slh.Ls]
    basis = [matrix(op) for op in system.operators]
    identity = sp.eye(4)
    for i, op in enumerate(basis):
        direct = sp.I * (h * op - op * h)
        for j in jumps:
            jj = j.H * j
            direct += j.H * op * j - (jj * op + op * jj) / 2
        reconstructed = system.b[i] * identity
        for k, term in enumerate(basis):
            reconstructed += system.A[i, k] * term
        assert (direct - reconstructed).applyfunc(sp.expand) == sp.zeros(4)
    out = sum(system.flux(port) for port in net.output_ports)
    n = na + nb
    pumping = system.mean(sp.I * (net.H_drive * n - n * net.H_drive))
    assert sp.simplify(system.derivative(n) + out - pumping - 2) == 0


def test_density_mapping_preserves_correlations_and_complex_phase(passive):
    system = close_moments(passive, nb)
    psi = sp.Matrix([0, sp.I, 1, 0]) / sp.sqrt(2)
    values = system.initial_values(psi * psi.H)
    assert values[system.mean(na)] == values[system.mean(nb)] == sp.Rational(1, 2)
    assert values[system.mean(c)] == sp.I / 2
    assert values[system.mean(c.dag())] == -sp.I / 2
    assert values[system.mean(pair)] == 0
    with pytest.raises(ValueError, match="density matrix"):
        system.initial_values(sp.eye(2))


def test_single_excitation_solution_for_identical_qubits():
    net = cascade(qubit(a, ga), qubit(b, ga), phase=phi, efficiency=eta)
    system = close_moments(net, nb)
    t = system.time
    x = ga * t
    decay = sp.exp(-x)
    cross = -sp.exp(sp.I * phi) * sp.sqrt(eta) * x * decay
    solution = {
        system.mean(na): decay, system.mean(nb): eta * x**2 * decay,
        system.mean(c): cross, system.mean(c.dag()): sp.conjugate(cross),
        system.mean(pair): sp.S.Zero,
    }
    initial = system.initial_values(sp.diag(0, 0, 1, 0))
    for m, rhs in zip(system.moments, system.rhs):
        assert solution[m].subs(t, 0) == initial[m]
        assert sp.simplify(solution[m].diff(t) - rhs.xreplace(solution)) == 0
    flux = system.flux("B.line").xreplace(solution)
    assert sp.simplify(flux - ga * eta * (1 - x)**2 * decay) == 0


def test_time_dependent_observable_and_envelope_use_model_clock():
    clock = sp.Symbol("u", real=True)
    drive = sp.Function("Omega")(clock)
    node = Node(a, time=clock)
    node.add_drive(lower=0, upper=1, amplitude=drive)
    weight = sp.exp(sp.I * clock)
    obs = weight * sa + clock * q.IdentityOperator
    system = close_moments(node, obs)
    assert system.time == clock
    assert set(system.operators) == {sa, sa.dag(), na}
    assert system.mean(obs) == weight * system.mean(sa) + clock
    rate = sp.I * drive * (system.mean(na) - sp.Rational(1, 2))
    assert sp.simplify(system.derivative(obs) - 1 - weight * (
        rate + sp.I * system.mean(sa))) == 0
    assert not system.rhs.has(sp.Derivative)
    assert all(m.args == (clock,) for m in system.moments)


def test_multilevel_reference_projector_and_affine_source():
    site = SpaceRegistry().add("Q", ("ground", "one", "two"))
    atom = Node(site, ports=("pump", "decay"))
    atom.add_decay("pump", source=0, target=1, rate=ga)
    atom.add_decay("decay", source=2, target=0, rate=gb)
    ground, one, two = map(site.projector, range(3))
    system = close_moments(atom.compile(), outputs="pump")
    assert set(system.operators) == {one, two}
    assert system.mean(ground) == 1 - system.mean(one) - system.mean(two)
    assert sp.expand(system.derivative(one) - ga * system.mean(ground)) == 0
    assert system.derivative(two) == -gb * system.mean(two)
    assert system.flux("pump") == system.derivative(one)
    assert system.mean(ground + one + two) == 1


def test_products_of_reference_projectors_and_identity(passive):
    ground = a.projector(0) * b.projector(0)
    system = close_moments(passive, ground)
    assert system.mean(ground) == 1 - system.mean(na) - system.mean(nb) + system.mean(pair)
    assert system.mean(q.ZeroOperator) == 0
    assert system.derivative(q.IdentityOperator) == 0
    trivial = close_moments(passive, [q.ZeroOperator, 2 * q.IdentityOperator])
    assert trivial.equations == trivial.operators == ()
    assert trivial.A.shape == (0, 0)
    assert trivial.rhs.shape == (0, 1)
    assert trivial.mean(q.IdentityOperator) == 1


def test_coherent_input_without_coupled_transitions():
    beta = ParameterRegistry().declare("beta", "field_amplitude")
    line = cascade(Node(a, ports=("line",)), Node(b, ports=("line",)), input_amplitude=beta)
    system = close_moments(line, outputs="B.line")
    assert system.operators == ()
    assert sp.simplify(system.flux("B.line") - beta * sp.conjugate(beta)) == 0


def test_invalid_requests(passive):
    with pytest.raises(ValueError, match="at least one"):
        close_moments(passive)
    with pytest.raises(TypeError, match="operator"):
        close_moments(passive, [sp.Symbol("x")])
    with pytest.raises(TypeError, match="Node"):
        close_moments(passive.slh, nb)
    with pytest.raises(KeyError, match="output"):
        close_moments(passive, outputs="vacuum")
    with pytest.raises(ValueError, match="outside"):
        close_moments(passive, SpaceRegistry().add("C", (0, 1)).projector(1))
    with pytest.raises(ValueError, match="matrix units"):
        close_moments(passive, q.OperatorSymbol("X", hs=a.hs))
