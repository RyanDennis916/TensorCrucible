"""Exact rational references."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import numpy.typing as npt

from tensorcrucible.precision import NonFiniteValue, to_fraction, to_fractions
from tensorcrucible.status import ReferenceLevel


def exact_sum(values: npt.ArrayLike) -> Fraction:

    return sum(to_fractions(values).ravel(), Fraction(0))


def sum_condition(values: npt.ArrayLike) -> Fraction | None:
    """sum |x_i| / |sum x_i|. None if the sum is zero."""
    lifted = to_fractions(values).ravel()
    total = sum(lifted, Fraction(0))
    if total == 0:
        return None
    return sum((abs(v) for v in lifted), Fraction(0)) / abs(total)


@dataclass(frozen=True, slots=True)
class SumCheck:
    exact: Fraction
    computed: float
    computed_finite: bool
    absolute_error: Fraction | None
    relative_error: Fraction | None
    condition: Fraction | None
    level: ReferenceLevel = ReferenceLevel.CERTIFIED


def check_sum(values: npt.ArrayLike, computed: float | np.floating) -> SumCheck:

    exact = exact_sum(values)
    try:
        absolute: Fraction | None = abs(to_fraction(computed) - exact)
    except NonFiniteValue:
        absolute = None
    finite = absolute is not None
    relative = absolute / abs(exact) if absolute is not None and exact != 0 else None
    return SumCheck(
        exact=exact,
        computed=float(computed),
        computed_finite=finite,
        absolute_error=absolute,
        relative_error=relative,
        condition=sum_condition(values),
    )
