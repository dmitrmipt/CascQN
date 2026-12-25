"""Transfer, metadata and bound checks for closed moment initial values."""

import numpy as np
import pytest
import sympy as sp

from cascqn import Node, SpaceRegistry, close_moments, simulate
from cascqn.moments import MomentValues

pytest.importorskip("scipy")


def build_atom():
    site = SpaceRegistry().add("Q", ("g", "m", "e"))
    atom = Node(site, ports=("down", "up"))
    atom.add_decay("down", source=1, target=0, rate=1)
    atom.add_decay("up", source=2, target=1, rate=2)
    return site, atom


def make_system(order=("e", "m")):
    site, atom = build_atom()
    seeds = [site.projector(level) for level in order]
    return site, close_moments(atom, seeds)


def test_initial_values_are_mapping_and_sympy_substitutable():
    site, system = make_system()
    pe, pm = site.projector("e"), site.projector("m")
    assert system.operators == (pe, pm)
    values = system.initial_values(sp.diag(0, 1, 0))
    assert isinstance(values, MomentValues)
    assert isinstance(values, dict)
    assert dict(values) == values
    assert values[system.mean(pe)] == 0
    assert values[system.mean(pm)] == 1
    assert system.moments[0].subs(values) == 0
    assert system.moments[1].subs(values) == 1
    assert sp.simplify(system.mean(pm).subs(values)) == 1
    assert sp.simplify(system.mean(pm).subs(dict(values))) == 1


def test_rebuilt_system_accepts_transfer_and_plain_dicts_still_work():
    _, source = make_system()
    target_site, target = make_system()
    values = source.initial_values(sp.diag(0, 1, 0))
    times = np.linspace(0, 2, 21)
    pm = target_site.projector("m")
    expected = np.exp(-times)
    for initial in (values, dict(values), {"Q": "m"}):
        run = simulate(target, initial, times, observables={"m": pm})
        np.testing.assert_allclose(run["m"], expected, atol=1e-9)


def test_transfer_matches_permutations_and_rejects_relabelled_basis():
    _, source = make_system()
    values = source.initial_values(sp.diag(0, 1, 0))
    times = np.linspace(0, 1, 3)

    permuted_site, permuted = make_system(order=("m", "e"))
    run = simulate(permuted, values, times,
                   observables={"m": permuted_site.projector("m")})
    np.testing.assert_allclose(run["m"], np.exp(-times))

    reordered_site = SpaceRegistry().add("Q", ("g", "e", "m"))
    reordered_atom = Node(reordered_site, ports=("down", "up"))
    reordered_atom.add_decay("down", source=2, target=0, rate=1)
    reordered_atom.add_decay("up", source=1, target=0, rate=2)
    reordered = close_moments(
        reordered_atom,
        [reordered_site.projector("e"), reordered_site.projector("m")],
    )
    with pytest.raises(ValueError, match="Different moment basis"):
        simulate(reordered, values, times,
                 observables={"m": reordered_site.projector("m")})


def test_optional_strict_projector_bounds():
    site, system = make_system()
    pm = site.projector("m")
    rho = sp.diag(0, 1, 0)
    values = system.initial_values(rho, strict=True)
    times = np.linspace(0, 1, 3)
    simulate(system, values, times, options={"strict_bounds": True})

    with pytest.raises(ValueError, match="projector"):
        system.initial_values(sp.diag(0, 2, 0), strict=True)

    bad = system.initial_values(rho)
    bad[system.mean(pm)] = 2
    with pytest.raises(ValueError, match="projector"):
        simulate(system, bad, times, options={"strict_bounds": True})

    plain = dict(values)
    plain[system.mean(pm)] = 2
    with pytest.raises(ValueError, match="projector"):
        simulate(system, plain, times, options={"strict_bounds": True})


def test_same_printed_label_cannot_change_projector():
    site = SpaceRegistry().add("Q", ("g", "m", "e"))
    first, second = [close_moments(Node(site), site.projector(i)) for i in (1, 2)]
    assert first.moments == second.moments
    values = first.initial_values(sp.diag(0, 1, 0))
    with pytest.raises(ValueError, match="Different moment"):
        simulate(second, values, [0, 1])


def test_missing_correlation_is_detected():
    from cascqn import cascade

    sites = SpaceRegistry()
    a, b = [sites.add(k, ("g", "e")) for k in "AB"]
    pair = cascade(Node(a, ports=("line",)), Node(b, ports=("line",)))
    both = close_moments(pair, [a.projector(1), a.sigma(1, 0)*b.sigma(0, 1)])
    values = both.initial_values(sp.eye(4)/4)
    del values[both.moments[-1]]
    with pytest.raises(ValueError, match="Missing"):
        simulate(both, values, [0, 1])
