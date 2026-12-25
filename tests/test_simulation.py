"""Experiment API, initial preparations, postprocessing and plotting."""

import numpy as np
import pytest
import sympy as sp

from cascqn import (Node, SpaceRegistry, cascade, mixture, plot_results,
                    simulate, superposition, to_qutip)

qt = pytest.importorskip("qutip")


@pytest.fixture
def pair():
    reg = SpaceRegistry()
    a, b = [reg.add(k, ("g", "e")) for k in "AB"]
    nodes = [Node(site, ports=("line",)).add_decay("line", source=1, target=0, rate=1)
             for site in (a, b)]
    return a, b, cascade(*nodes)


eg = {"A": "e", "B": 0}
ge = {"B": 1, "A": "g"}
times = np.linspace(0, 2, 61)


@pytest.mark.parametrize("state, flux", [
    (superposition((1, eg), (1, ge)), 2),
    (superposition((1, eg), (-1, ge)), 0),
    (mixture((0.5, eg), (0.5, ge)), 1),
])
def test_collective_fields_and_reduced_states(pair, state, flux):
    a, b, network = pair
    result = simulate(network, state, times, observables={"P": a.projector(1)},
                      outputs="B.line", store_states=True)
    assert result.solver == "qutip.mesolve"
    assert result.flux("B.line")[0] == pytest.approx(flux)
    assert result["P"][0] == pytest.approx(0.5)
    assert result.diagnostics["trace_error"] < 1e-9
    assert result.final_state == result.states[-1]
    assert result.reduced("A")[0] == qt.qeye(2) / 2
    np.testing.assert_allclose(result.expect(b.projector(1)),
                               [rho[1, 1] for rho in result.reduced("B")])
    np.testing.assert_allclose(result["P"], result.expect(qt.tensor(qt.num(2), qt.qeye(2))))
    with pytest.raises(KeyError, match="Unknown site"):
        result.reduced("X")


def test_resume_with_final_state_and_no_history(pair):
    a, b, network = pair
    numeric = to_qutip(network)
    whole = simulate(numeric, eg, times, store_states=True)
    left = simulate(numeric, eg, times[:31])
    assert left.states is None
    right = simulate(network, left.final_state, times[30:], observables={"B": b.projector(1)})
    np.testing.assert_allclose(right["B"], whole.expect(b.projector(1))[30:], atol=2e-7)
    np.testing.assert_allclose(whole.flux("B.line"), whole.expect(network.flux("B.line")))
    with pytest.raises(ValueError, match="store_states"):
        left.expect(a.projector(1))
    with pytest.raises(ValueError, match="store_states"):
        left.flux("B.line")
    with pytest.raises(ValueError, match="already bound"):
        simulate(numeric, eg, times, values={})


def test_mixed_and_pure_inputs_preserve_tensor_order(pair):
    a, b, network = pair
    numeric = to_qutip(network)
    assert numeric.state(np.array([0, 0, 1, 0])) == numeric.ket(eg)
    psi = (a.ket(1) * b.ket(0) + sp.I * a.ket(0) * b.ket(1)) / sp.sqrt(2)
    expected = superposition((1, eg), (1j, ge))
    assert numeric.ket(psi) == numeric.ket(expected)
    rho = numeric.state(sp.diag(0, 0, 1, 0))
    assert rho == numeric.ket(eg).proj()
    assert numeric.state(a.projector(1) * b.projector(0)) == rho
    with pytest.raises(ValueError, match="tensor dimensions"):
        numeric.state(qt.basis(4, 2))
    with pytest.raises(ValueError, match="nonzero norm"):
        numeric.state(superposition((1, eg), (-1, eg)))
    with pytest.raises(ValueError, match="pure kets"):
        numeric.state(superposition((1, rho)))
    with pytest.raises(ValueError, match="probabilities"):
        mixture((-1, eg), (2, ge))


@pytest.mark.parametrize("bad", [[1, 1], [1, 0], [np.nan, 1], [], [0], [0, 1j]])
def test_bad_time_grid(pair, bad):
    with pytest.raises(ValueError, match="[Tt]imes"):
        simulate(pair[-1], eg, bad)


@pytest.mark.parametrize("bad, message", [
    (np.zeros(4), "unit norm"), (np.eye(4), "unit trace"),
    (np.diag([1.1, 0, 0, -0.1]), "positive semidefinite"),
    (np.triu(np.ones((4, 4))), "Hermitian"), (np.ones(3), "length-4"),
    (np.full(4, np.nan), "finite"),
])
def test_physical_initial_state(pair, bad, message):
    with pytest.raises(ValueError, match=message):
        simulate(pair[-1], bad, times)


def test_plot_components_and_independent_time_grids(pair):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    a, b, network = pair
    obs = {"C": a.sigma(1, 0) * b.sigma(0, 1)}
    state = superposition((1, eg), (1j, ge))
    runs = {name: simulate(network, state, ts, observables=obs, outputs=["B.line"])
            for name, ts in [("a", times), ("b", times[::2])]}
    run = runs["a"]
    with pytest.raises(ValueError, match="component"):
        run.plot("C")
    ax = plot_results(runs, "C", component="imag", time_unit="ms")
    np.testing.assert_allclose(ax.lines[0].get_ydata(), run["C"].imag)
    np.testing.assert_allclose(ax.lines[1].get_xdata(), times[::2] * 1000)
    assert ax.get_xlabel() == "Время, мс"
    plt.close(ax.figure)
    for part, func in [("real", np.real), ("abs", np.abs), ("phase", np.angle)]:
        ax = run.plot("C", component=part)
        np.testing.assert_allclose(ax.lines[0].get_ydata(), func(run["C"]))
        plt.close(ax.figure)
    with pytest.raises(ValueError, match="unique"):
        simulate(network, state, times, observables={"B.line": a.projector(1)}, outputs="B.line")
    with pytest.raises(KeyError):
        run.plot("missing")
