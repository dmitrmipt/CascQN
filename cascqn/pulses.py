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
