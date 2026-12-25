#!/usr/bin/env python3
"""Deterministic benchmarks for closed-moment setup and repeated propagation."""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import scipy
from cascqn import Node, SpaceRegistry, chain, close_moments, simulate, superposition


def measure(action, repeats):
    action()  # warm imports and symbolic caches
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        action()
        durations.append(time.perf_counter() - start)
    # Measure Python allocations in a separate run so tracing cannot bias timings.
    tracemalloc.start()
    try:
        result = action()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return result, {"median_s": median(durations), "peak_bytes": peak}


def build_fixture(qubits):
    names = ("A", "B", "C")[:qubits]
    registry = SpaceRegistry()
    sites = {name: registry.add(name, ("g", "e")) for name in names}
    nodes = [
        Node(sites[name], ports=("line",)).add_decay(
            "line", source=1, target=0, rate=1
        )
        for name in names
    ]
    model = chain(nodes)

    observables = {f"P{name}": sites[name].projector("e") for name in names}
    system = close_moments(model, list(observables.values()))

    raw = np.asarray([1.0 + 0.0j, 1.0j, -1.0 + 1.0j])[:qubits]
    amplitudes = raw / np.linalg.norm(raw)
    terms = []
    for excited, amplitude in enumerate(amplitudes):
        levels = {
            name: "e" if index == excited else "g"
            for index, name in enumerate(names)
        }
        terms.append((complex(amplitude), levels))
    initial = superposition(*terms)
    return system, initial, observables, amplitudes


def analytic_populations(qubits, amplitudes, times):
    decay = np.exp(-0.5 * times)
    states = [amplitudes[0] * decay]
    if qubits >= 2:
        states.append((amplitudes[1] - amplitudes[0] * times) * decay)
    if qubits >= 3:
        states.append(
            (
                amplitudes[2]
                - (amplitudes[0] + amplitudes[1]) * times
                + 0.5 * amplitudes[0] * times**2
            )
            * decay
        )
    return np.asarray([np.abs(state) ** 2 for state in states])


def benchmark(qubits, repeats, steps):
    fixture, setup = measure(lambda: build_fixture(qubits), repeats)
    system, initial, observables, amplitudes = fixture
    report = {"setup": setup, "moments": len(system.operators)}
    for kind, power in (("uniform", 1), ("uneven", 2)):
        times = 4.0 * np.linspace(0, 1, steps)**power

        def run():
            return simulate(system, initial, times, observables=observables,
                            options={"method": "expm_multiply"})

        result, stats = measure(run, repeats)
        exact = analytic_populations(qubits, amplitudes, times)
        computed = np.array([result[name] for name in observables])
        stats.update(solver=result.solver, max_error=float(np.max(abs(computed - exact))))
        report[kind] = stats
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=101)
    args = parser.parse_args()
    if args.repeats < 1 or args.steps < 2:
        parser.error("Expected at least one repeat and two grid points")
    report = {"python": sys.version.split()[0], "numpy": np.__version__,
              "scipy": scipy.__version__, **vars(args)}
    for n in (2, 3):
        report[f"{n}q"] = benchmark(n, **vars(args))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
