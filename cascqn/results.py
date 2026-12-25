"""Numerical series, saved-state analysis and optional Matplotlib figures."""

from dataclasses import dataclass, field
from collections.abc import Mapping
from types import MappingProxyType
from typing import Callable

import numpy as np


def _time_grid(times):
    if np.iscomplexobj(times):
        raise ValueError("Times must be real")
    grid = np.array(times, dtype=float, copy=True)
    if (grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0)):
        raise ValueError("Provide at least two finite strictly increasing times")
    return grid


def _requests(observables, outputs):
    if observables is not None and not isinstance(observables, Mapping):
        raise TypeError("Observables must map labels to operators")
    obs = dict(observables or {})
    ports = (outputs,) if isinstance(outputs, str) else tuple(outputs)
    if any(not isinstance(k, str) or not k.strip() for k in (*obs, *ports)):
        raise ValueError("Use non-empty names for observables and ports")
    if len(set(ports)) != len(ports) or set(ports).intersection(obs):
        raise ValueError("Observable and output names must be unique")
    return obs, ports


@dataclass(frozen=True)
class SimulationResult:
    """One time grid and its named mean values, fluxes and solver metadata."""

    model: object
    times: np.ndarray
    parameters: Mapping
    expectations: Mapping[str, np.ndarray]
    fluxes: Mapping[str, np.ndarray]
    solver: str
    diagnostics: dict
    raw: object = field(repr=False)
    states: tuple | None = field(default=None, repr=False)
    final_state: object | None = field(default=None, repr=False)
    moment_values: np.ndarray | None = field(default=None, repr=False)
    _evaluate: Callable | None = field(default=None, repr=False)
    raw_segments: tuple = field(default=(), repr=False)

    def __post_init__(self):
        # The arrays are produced internally. Freeze them in place to avoid
        # duplicating a potentially large moment history.
        self.times.flags.writeable = False
        if self.moment_values is not None:
            self.moment_values.flags.writeable = False
        for attr in ("expectations", "fluxes"):
            fields = dict(getattr(self, attr))
            for series in fields.values():
                series.flags.writeable = False
            object.__setattr__(self, attr, MappingProxyType(fields))

    def __getitem__(self, name):
        """Look up a requested observable or flux."""
        if name in self.expectations:
            return self.expectations[name]
        if name in self.fluxes:
            return self.fluxes[name]
        raise KeyError(f"Unknown series {name!r}, available "
                       f"{(*self.expectations, *self.fluxes)}")

    def expect(self, operator):
        """Postprocess an observable without solving again."""
        if isinstance(operator, str):
            return self[operator]
        if self._evaluate is None:
            raise ValueError("Additional observables require store_states=True")
        return self._evaluate(operator, False)

    def flux(self, output):
        if output in self.fluxes:
            return self.fluxes[output]
        if self._evaluate is None:
            raise ValueError("Request this output or use store_states=True")
        return self._evaluate(output, True)

    def reduced(self, site):
        """Reduced density matrices in chronological order, including for saved kets."""
        if self.states is None:
            raise ValueError("Reduced states require a density solver and store_states=True")
        sites = self.diagnostics["sites"]
        if site not in sites:
            raise KeyError(f"Unknown site {site!r}, available {sites}")
        return tuple(state.ptrace(sites.index(site)) for state in self.states)

    def plot(self, *names, **kwargs):
        """Plot selected series. Complex series require an explicit component."""
        names = names or (*self.expectations, *self.fluxes)
        return _plot([(self, key, key) for key in names], **kwargs)


def plot_results(results, name, **kwargs):
    """Compare the same named quantity on the individual grids of several runs."""
    return _plot([(run, name, label) for label, run in results.items()], **kwargs)


def _plot(curves, *, component=None, time_unit="s", ylabel=None, title=None, ax=None):
    import matplotlib.pyplot as plt

    units = {"s": 1, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "ps": 1e-12}
    projections = {"real": np.real, "imag": np.imag, "abs": np.abs, "phase": np.angle}
    if not curves:
        raise ValueError("No series to plot")
    if time_unit not in units:
        raise ValueError(f"Choose a time unit from {tuple(units)}")
    if component is not None and component not in projections:
        raise ValueError(f"Choose a component from {tuple(projections)}")
    series = []
    for run, name, label in curves:
        values = np.real_if_close(run[name], tol=1000)
        if component is not None:
            values = projections[component](values)
        elif np.iscomplexobj(values):
            raise ValueError("Choose component='real', 'imag', 'abs' or 'phase'")
        series.append((run.times / units[time_unit], values, label))

    is_flux = {name in run.fluxes for run, name, _ in curves}
    if len(is_flux) > 1 and ylabel is None:
        raise ValueError("Use separate axes or give a ylabel for different units")
    if ax is None:
        _, ax = plt.subplots(figsize=(8.2, 3.7), dpi=120, layout="constrained")
    for t, y, label in series:
        ax.plot(t, y, label=label, linewidth=2)
    if ylabel is None:
        ylabel = "Поток, фотонов/с" if True in is_flux else "Среднее значение"
        if component == "phase":
            ylabel = "Фаза, рад"
    ax.set(xlabel="Время, " + dict(s="с", ms="мс", us="мкс", ns="нс", ps="пс")[time_unit],
           ylabel=ylabel)
    if title:
        ax.set_title(title, loc="left", fontweight="bold", pad=10)
    ax.grid(axis="y", color="#DFE6ED")
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.01)
    ax.legend(frameon=False)
    return ax
