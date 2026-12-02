"""Dense bounded vectors."""

from __future__ import annotations

import numpy as np

from tensorcrucible.families.base import ConstructionFailed, Generated, realize
from tensorcrucible.precision import (
    get_format,
    next_representable,
    round_to_format,
    storage_to_float64,
)
from tensorcrucible.specification import BoundedVectorSpec


def representable_bounds(minimum: float, maximum: float, dtype: str) -> tuple[float, float]:
    """Smallest and largest dtype values inside [minimum, maximum]."""
    fmt = get_format(dtype)
    ends = round_to_format(np.array([minimum, maximum], dtype=np.float64), fmt)
    values = storage_to_float64(ends, fmt)
    if not np.all(np.isfinite(values)):
        raise ConstructionFailed(f"bounds [{minimum}, {maximum}] not finite in {dtype}")
    if values[0] < minimum:
        ends[0] = next_representable(ends[0], fmt, 1)
    if values[1] > maximum:
        ends[1] = next_representable(ends[1], fmt, -1)
    low, high = storage_to_float64(ends, fmt)
    if low > high:
        raise ConstructionFailed(f"no {dtype} value in [{minimum}, {maximum}]")
    return float(low), float(high)


class BoundedVector:
    family = "bounded_vector"

    def __init__(self, spec: BoundedVectorSpec) -> None:
        self.spec = spec

    def sample(self, rng: np.random.Generator, dtype: str) -> np.ndarray:
        """Uniform in float64 over the representable bounds, so rounding stays inside them."""
        low, high = representable_bounds(self.spec.minimum, self.spec.maximum, dtype)
        if low == high:
            return np.full(self.spec.length, low)
        return rng.uniform(low, high, self.spec.length)

    def generate(self, rng: np.random.Generator, dtype: str) -> Generated:
        values = self.sample(rng, dtype)
        return Generated(values, values, realize(values, dtype))
