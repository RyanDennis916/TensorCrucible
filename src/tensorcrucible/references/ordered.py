"""Order-declared reductions."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def serial_sum(values: npt.ArrayLike) -> np.floating:
    """Row-major serial sum, rounded to the input dtype each step."""
    a = np.asarray(values)
    if a.dtype.kind != "f":
        raise TypeError(f"expected a float array, got {a.dtype}")
    flat = a.ravel()
    if flat.size == 0:
        return a.dtype.type(0)
    acc = flat[0]
    for v in flat[1:]:
        acc = a.dtype.type(acc + v)
    return acc
