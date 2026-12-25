"""Ordered local bases and fixed tensor products for finite-dimensional models."""

from collections.abc import Sequence
from dataclasses import dataclass

import sympy as sp

from . import qnet as q


@dataclass(frozen=True)
class LocalBasis:
    """A site's display label is independent of its identifier in the algebra."""

    hs: q.LocalSpace
    label: str

    @property
    def id(self) -> str:
        return self.hs.label

    @property
    def levels(self) -> tuple[str, ...]:
        return self.hs.basis_labels

    def _level(self, level: str | int) -> str:
        if type(level) is int and 0 <= level < len(self.levels):
            return self.levels[level]
        if isinstance(level, str) and level in self.levels:
            return level
        raise ValueError(f"{self.id}: unknown level {level!r} in {self.levels}. "
                         "Use zero-based integer positions or string labels")

    def sigma(self, target: str | int, source: str | int) -> q.LocalSigma:
        """Return |target><source|. Integer arguments are zero-based positions."""
        return q.LocalSigma(self._level(target), self._level(source), hs=self.hs)

    def projector(self, level: str | int) -> q.LocalSigma:
        return self.sigma(level, level)

    def ket(self, level: str | int) -> q.BasisKet:
        return self.hs.basis_state(self._level(level))


@dataclass(frozen=True)
class TensorSpace:
    """Snapshot of the physical space, independent of the support of an operator."""

    full_space: q.HilbertSpace

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(hs.label for hs in self.full_space.local_factors)

    @property
    def dimension(self) -> int:
        return self.full_space.dimension

    def matrix(self, op: q.Operator) -> sp.Matrix:
        """Embed a local or global operator in this fixed product basis."""
        if not isinstance(op, q.Operator):
            raise TypeError("Expected a QNET operator")
        return q.convert_to_sympy_matrix(op, full_space=self.full_space)


class SpaceRegistry:
    """Assign a stable tensor position to each unique site in registration order."""

    def __init__(self):
        self._sites: dict[str, LocalBasis] = {}

    def add(self, site_id: str, levels: Sequence[str | int], *,
            label: str | None = None) -> LocalBasis:
        """Register an ordered finite basis. The display label may repeat."""
        if not isinstance(site_id, str) or not site_id or site_id.strip() != site_id:
            raise ValueError("Expected a non-empty site identifier")
        if site_id in self._sites:
            raise ValueError(f"Duplicate site identifier {site_id!r}")
        if label is None:
            label = site_id
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Expected a non-empty display label")
        if isinstance(levels, (str, bytes)) or not isinstance(levels, Sequence):
            raise TypeError("Levels must be an ordered sequence of labels")
        if not levels or any(type(item) not in (str, int) for item in levels):
            raise ValueError("A basis needs one or more string or integer labels")
        basis = tuple(map(str, levels))
        if any(not s or s != s.strip() or "," in s for s in basis):
            raise ValueError("Level labels must be non-empty and contain no commas")
        if len(set(basis)) != len(basis):
            raise ValueError(f"{site_id}: duplicate level labels")
        hs = q.LocalSpace(site_id, basis=basis, order_index=len(self._sites))
        site = LocalBasis(hs=hs, label=label)
        self._sites[site_id] = site
        return site

    def __getitem__(self, site_id: str) -> LocalBasis:
        return self._sites[site_id]

    def tensor(self, *site_ids: str) -> TensorSpace:
        """Select factors by ID, or take all sites registered so far."""
        if not site_ids:
            site_ids = tuple(self._sites)
        if not site_ids:
            raise ValueError("Register a site before building its tensor space")
        if len(set(site_ids)) != len(site_ids):
            raise ValueError("A tensor factor cannot occur twice")
        factors = [self[site_id].hs for site_id in site_ids]
        return TensorSpace(q.ProductSpace.create(*factors))
