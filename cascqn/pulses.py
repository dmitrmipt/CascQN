"""Sampled envelopes in physical time units."""

from dataclasses import dataclass

import numpy as np

from .results import _time_grid


def _max_step(times, parameters):
    """Resolve short sampled pulses even if the requested output grid is coarse."""
    step = float(np.max(np.diff(times)))
    for pulse in parameters.values():
        if isinstance(pulse, SampledPulse):
            grid = pulse.times
            overlaps = (grid[:-1] < times[-1]) & (grid[1:] > times[0])
            if overlaps.any():
                step = min(step, float(np.min(np.diff(grid)[overlaps])) / 2)
    return step


@dataclass(frozen=True, eq=False)
class SampledPulse:
    """Linearly interpolated or left-held samples, zero outside the table."""

    times: np.ndarray
    samples: np.ndarray
    kind: str = "linear"

    def __post_init__(self):
        grid = _time_grid(self.times)
        values = np.array(self.samples, dtype=complex, copy=True)
        if values.shape != grid.shape or not np.isfinite(values).all():
            raise ValueError("Provide one finite sample per time")
        if self.kind not in ("linear", "previous"):
            raise ValueError("Choose linear or previous interpolation")
        grid.flags.writeable = values.flags.writeable = False
        object.__setattr__(self, "times", grid)
        object.__setattr__(self, "samples", values)

    def __call__(self, t):
        if self.kind == "linear":
            return np.interp(t, self.times, self.samples, left=0, right=0)
        index = np.searchsorted(self.times, t, side="right") - 1
        return np.where((index < 0) | (t > self.times[-1]), 0, self.samples[index])


def _edges(times, parameters, breakpoints):
    """Keep absolute times. The same list may be reused for partial runs."""
    if isinstance(breakpoints, SampledPulse):
        breakpoints = breakpoints.times
    raw = np.asarray([] if breakpoints is None else breakpoints)
    if raw.ndim != 1 or np.iscomplexobj(raw):
        raise ValueError("Breakpoints must be a sequence of real times")
    points = np.asarray(raw, dtype=float)
    if not np.isfinite(points).all() or np.any(np.diff(points) <= 0):
        raise ValueError("Breakpoints must be finite and strictly increasing")
    tables = [pulse.times for pulse in parameters.values()
              if isinstance(pulse, SampledPulse) and pulse.kind == "previous"]
    knots = np.concatenate([points, *tables])
    interior = knots[(knots > times[0]) & (knots < times[-1])]
    edges = np.unique(np.r_[times[0], interior, times[-1]])
    return edges, bool(len(knots))


def _segments(times, edges):
    """Yield integration grids and slices keeping each requested instant once."""
    if len(edges) == 2:
        yield times, slice(None), np.nextafter(edges, edges[::-1])
        return

    # Independent linspace calls can represent the same instant a few ULPs
    # apart. Avoid a spurious, unintegrable step while keeping the detector
    # grid exact and the generator on the correct side of the original knot.
    aligned = edges.copy()
    idx = np.searchsorted(times, edges)
    for offset in (0, -1):
        near = times[np.maximum(idx + offset, 0)]
        match = np.abs(near - edges) <= 8 * np.abs(np.spacing(edges))
        aligned[match] = near[match]
    if np.any(np.diff(aligned) <= 0):
        raise ValueError("Breakpoints too close to resolve on this time grid")

    for i, (left, right) in enumerate(zip(aligned, aligned[1:])):
        start = np.searchsorted(times, left, side="right")
        stop = np.searchsorted(times, right)
        grid = np.r_[left, times[start:stop], right]
        bounds = edges[i:i+2]
        keep = slice(int(i != 0), None if times[stop] == right else -1)
        yield grid, keep, np.nextafter(bounds, bounds[::-1])
