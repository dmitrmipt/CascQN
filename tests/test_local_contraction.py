"""Local matrix-unit expectations without dense operator construction."""

import numpy as np
import pytest

from cascqn import (Node, SpaceRegistry, TensorSpace, cascade, close_moments,
                    mixture, simulate, superposition)

pytest.importorskip("scipy")


@pytest.fixture
def mixed_graph():
    registry = SpaceRegistry()
    trit = registry.add("T", ("g", "e", "f"))
    bit = registry.add("Q", ("g", "e"))
    bit_node = Node(bit, ports=("line",)).add_decay("line", source=1, target=0, rate=1)
    trit_node = Node(trit, ports=("line",)).add_decay("line", source=1, target=0, rate=1)
    # Propagation order Q -> T while the fixed tensor order is registration order T, Q.
    network = cascade(bit_node, trit_node)
    cross = trit.sigma("f", "e") * bit.sigma("e", "g")
    system = close_moments(
        network,
        [trit.projector("f"), bit.projector("e"), trit.sigma("e", "g"),
         bit.sigma("e", "g"), cross, cross.dag()], outputs="T.line",
    )
    return trit, bit, network, system, cross


def sample_states(space):
    psi = np.array([0.2 + 0.1j, 0.3j, -0.4, 0.1 - 0.2j, 0.5 + 0.3j, -0.2j])
    psi /= np.linalg.norm(psi)
    raw = np.arange(1, space.dimension**2 + 1, dtype=complex).reshape(
        space.dimension, space.dimension
    )
    raw = raw + 1j * raw.T / 7
    rho = raw @ raw.conj().T
    rho /= np.trace(rho)
    return psi, rho


def dense_expectation(space, op, state):
    matrix = np.asarray(space.matrix(op), dtype=complex)
    if state.ndim == 1:
        return np.vdot(state, matrix @ state)
    return np.einsum("ij,ji->", matrix, state)


def test_simulate_uses_no_dense_tensor_matrices(mixed_graph, monkeypatch):
    trit, bit, network, system, cross = mixed_graph
    space = network.space
    psi, rho = sample_states(space)
    basis = np.zeros(space.dimension, dtype=complex)
    basis[trit.levels.index("f") * len(bit.levels) + bit.levels.index("e")] = 1

    product = {"T": "f", "Q": "e"}
    mix_ket = mixture((0.4, product), (0.6, psi))
    mix_density = mixture((0.35, psi), (0.65, rho))
    cases = {
        "mapping": (product, basis),
        "ket": (psi, psi),
        "density": (rho, rho),
        "mixture_ket": (
            mix_ket,
            0.4 * np.outer(basis, basis.conj()) + 0.6 * np.outer(psi, psi.conj()),
        ),
        "mixture_density": (
            mix_density,
            0.35 * np.outer(psi, psi.conj()) + 0.65 * rho,
        ),
    }

    expected_moments = {
        name: np.asarray(
            [dense_expectation(space, op, state) for op in system.operators],
            dtype=complex,
        )
        for name, (_, state) in cases.items()
    }
    expected_cross = {
        name: dense_expectation(space, cross, state)
        for name, (_, state) in cases.items()
    }

    matrix_calls = 0
    original_matrix = TensorSpace.matrix

    def counted_matrix(self, op):
        nonlocal matrix_calls
        matrix_calls += 1
        return original_matrix(self, op)

    monkeypatch.setattr(TensorSpace, "matrix", counted_matrix)
    times = np.linspace(0.0, 0.5, 5)
    observables = {
        "Pe": bit.projector("e"),
        "Pf": trit.projector("f"),
        "Cross": cross,
    }
    for name, (spec, _) in cases.items():
        result = simulate(system, spec, times, observables=observables, outputs="T.line")
        np.testing.assert_allclose(
            result.moment_values[:, 0], expected_moments[name], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            result["Cross"][0], expected_cross[name], rtol=1e-12, atol=1e-12
        )

    assert matrix_calls == 0


def test_five_moment_cascade_complex_superposition(monkeypatch):
    reg = SpaceRegistry()
    a, b = [reg.add(name, ("g", "e")) for name in "AB"]
    model = cascade(*(Node(s, ports=("line",)).add_decay("line", source=1, target=0, rate=1)
                      for s in (a, b)))
    system = close_moments(model, [a.projector(1), b.projector(1)])
    assert len(system.operators) == 5
    cross = a.sigma(1, 0)*b.sigma(0, 1)
    ket = superposition((1, {"A": 1, "B": 0}), (1j, {"A": 0, "B": 1}))
    monkeypatch.setattr(TensorSpace, "matrix", lambda *a: pytest.fail("dense conversion"))
    run = simulate(system, ket, [0, 1], observables={"cross": cross})
    assert run["cross"][0] == pytest.approx(0.5j)
