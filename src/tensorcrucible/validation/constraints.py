"""Measured constraints on realized inputs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tensorcrucible.families.base import Realized
from tensorcrucible.precision import FLOAT64, to_fractions
from tensorcrucible.specification import BoundedVectorSpec, InputSpec, PositiveDefiniteSpec
from tensorcrucible.status import Evidence

EIGENVALUE_SAFETY = 8.0


@dataclass(frozen=True)
class Measurement:
    """passed is None when the method cannot decide."""

    name: str
    passed: bool | None
    evidence: Evidence
    method: str
    value: float | None = None
    lower: float | None = None
    upper: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class ValidationReport:
    measurements: tuple[Measurement, ...]

    @property
    def admitted(self) -> bool:
        return all(m.passed is True for m in self.measurements)

    @property
    def reason(self) -> str:
        parts = []
        for m in self.measurements:
            if m.passed is not True:
                state = "failed" if m.passed is False else "undetermined"
                parts.append(f"{m.name} {state}" + (f": {m.detail}" if m.detail else ""))
        return "; ".join(parts)

    def get(self, name: str) -> Measurement:
        for m in self.measurements:
            if m.name == name:
                return m
        raise KeyError(name)


def validate(realized: Realized, spec: InputSpec, *, exact: bool = False) -> ValidationReport:
    """exact=True adds verified checks where available. Intended for retained candidates."""
    if isinstance(spec, PositiveDefiniteSpec):
        return _validate_positive_definite(realized, spec, exact)
    if isinstance(spec, BoundedVectorSpec):
        return _validate_bounded_vector(realized, spec)
    raise TypeError(f"no validator for {type(spec).__name__}")


# Shared checks


def _shape(values: np.ndarray, expected: tuple[int, ...]) -> Measurement:
    ok = values.shape == expected
    return Measurement(
        "shape",
        ok,
        Evidence.VERIFIED,
        "compare",
        detail="" if ok else f"expected {expected}, got {values.shape}",
    )


def _finite(values: np.ndarray) -> Measurement:
    bad = int(np.count_nonzero(~np.isfinite(values)))
    return Measurement(
        "finite",
        bad == 0,
        Evidence.VERIFIED,
        "isfinite",
        value=float(bad),
        detail="" if bad == 0 else f"{bad} non-finite entries",
    )


def _range(values: np.ndarray, lower: float, upper: float) -> Measurement:
    low, high = float(values.min()), float(values.max())
    ok = lower <= low and high <= upper
    return Measurement(
        "range",
        ok,
        Evidence.VERIFIED,
        "compare",
        value=high if high > upper else low,
        lower=lower,
        upper=upper,
        detail="" if ok else f"values span [{low!r}, {high!r}]",
    )


# Bounded vector


def _validate_bounded_vector(realized: Realized, spec: BoundedVectorSpec) -> ValidationReport:
    values = realized.to_float64()
    checks = [_shape(values, (spec.length,)), _finite(values)]
    if all(m.passed for m in checks):
        checks.append(_range(values, spec.minimum, spec.maximum))
    return ValidationReport(tuple(checks))


# Positive definite


def eigenvalue_margin(a: np.ndarray) -> float:
    """Heuristic bound on float64 eigvalsh error. Not rigorous."""
    return EIGENVALUE_SAFETY * a.shape[0] * FLOAT64.unit_roundoff * float(np.linalg.norm(a))


def leading_minors_positive(a: np.ndarray) -> tuple[bool, int]:
    """Exact Sylvester test via Bareiss on the integer-scaled matrix.

    Returns (all positive, index of first non-positive leading minor or -1).
    """
    fractions = to_fractions(a)
    scale = max(f.denominator for f in fractions.flat)  # powers of two, so this is the lcm
    m = [[int(f * scale) for f in row] for row in fractions]
    n = len(m)
    previous = 1
    for k in range(n):
        pivot = m[k][k]
        if pivot <= 0:
            return False, k
        row_k = m[k]
        for i in range(k + 1, n):
            row_i = m[i]
            factor = row_i[k]
            for j in range(k + 1, n):
                row_i[j] = (row_i[j] * pivot - factor * row_k[j]) // previous
        previous = pivot
    return True, -1


def _validate_positive_definite(
    realized: Realized, spec: PositiveDefiniteSpec, exact: bool
) -> ValidationReport:
    a = realized.to_float64()
    checks = [_shape(a, (spec.size, spec.size)), _finite(a)]
    if not all(m.passed for m in checks):
        return ValidationReport(tuple(checks))

    asymmetry = float(np.max(np.abs(a - a.T)))
    symmetric = asymmetry == 0.0
    checks.append(
        Measurement(
            "symmetric",
            symmetric,
            Evidence.VERIFIED,
            "exact_compare",
            value=asymmetry,
            detail="" if symmetric else f"max |A - A^T| = {asymmetry!r}",
        )
    )
    if not symmetric:
        return ValidationReport(tuple(checks))

    eigenvalues = np.linalg.eigvalsh(a)
    margin = eigenvalue_margin(a)
    smallest, largest = float(eigenvalues[0]), float(eigenvalues[-1])

    if exact:
        positive, index = leading_minors_positive(a)
        definite = Measurement(
            "positive_definite",
            positive,
            Evidence.VERIFIED,
            "bareiss_leading_minors",
            value=smallest,
            detail="" if positive else f"leading minor {index + 1} not positive",
        )
    else:
        if smallest > margin:
            verdict, detail = True, ""
        elif smallest < -margin:
            verdict, detail = False, f"smallest eigenvalue {smallest!r}"
        else:
            verdict, detail = None, f"smallest eigenvalue {smallest!r} within margin {margin!r}"
        definite = Measurement(
            "positive_definite",
            verdict,
            Evidence.ESTIMATED,
            "eigvalsh_float64",
            value=smallest,
            lower=margin,
            detail=detail,
        )
    checks.append(definite)

    if spec.condition_2 is not None:
        checks.append(_condition(smallest, largest, margin, definite.passed, spec))
    return ValidationReport(tuple(checks))


def _condition(
    smallest: float,
    largest: float,
    margin: float,
    definite: bool | None,
    spec: PositiveDefiniteSpec,
) -> Measurement:
    interval = spec.condition_2
    lower = interval.minimum if interval.minimum is not None else 1.0
    upper = interval.maximum if interval.maximum is not None else math.inf
    if definite is not True:
        return Measurement(
            "condition_2",
            None,
            Evidence.ESTIMATED,
            "eigvalsh_float64",
            lower=lower,
            upper=upper,
            detail="requires positive definite",
        )
    estimate = largest / smallest
    low_bound = max(max(largest - margin, 0.0) / (smallest + margin), 1.0)  # kappa >= 1
    high_bound = (largest + margin) / (smallest - margin) if smallest > margin else math.inf
    if lower <= low_bound and high_bound <= upper:
        verdict, detail = True, ""
    elif high_bound < lower or low_bound > upper:
        verdict, detail = False, f"condition {estimate!r} outside [{lower!r}, {upper!r}]"
    else:
        verdict = None
        detail = f"condition in [{low_bound!r}, {high_bound!r}] straddles [{lower!r}, {upper!r}]"
    return Measurement(
        "condition_2",
        verdict,
        Evidence.ESTIMATED,
        "eigvalsh_float64",
        value=estimate,
        lower=lower,
        upper=upper,
        detail=detail,
    )
