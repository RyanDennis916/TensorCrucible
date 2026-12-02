"""Input families."""

from __future__ import annotations

from tensorcrucible.families.base import ConstructionFailed, Generated, Realized, realize
from tensorcrucible.families.dense import BoundedVector
from tensorcrucible.families.spectral import PositiveDefinite
from tensorcrucible.specification import BoundedVectorSpec, InputSpec, PositiveDefiniteSpec

Family = PositiveDefinite | BoundedVector


def family_for(spec: InputSpec) -> Family:
    if isinstance(spec, PositiveDefiniteSpec):
        return PositiveDefinite(spec)
    if isinstance(spec, BoundedVectorSpec):
        return BoundedVector(spec)
    raise TypeError(f"no family for {type(spec).__name__}")


__all__ = [
    "BoundedVector",
    "ConstructionFailed",
    "Family",
    "Generated",
    "PositiveDefinite",
    "Realized",
    "family_for",
    "realize",
]
