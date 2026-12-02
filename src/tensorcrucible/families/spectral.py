"""Positive-definite matrices with a fixed spectrum: A = Q diag(lambda) Q^T."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tensorcrucible.families.base import Generated, realize
from tensorcrucible.specification import PositiveDefiniteSpec, Spectrum


def spectrum_values(spectrum: Spectrum, size: int) -> np.ndarray:
    if spectrum.kind == "explicit":
        values = np.array(spectrum.values, dtype=np.float64)
    elif spectrum.kind == "geometric":
        values = np.geomspace(spectrum.minimum, spectrum.maximum, size)
    elif spectrum.kind == "linear":
        values = np.linspace(spectrum.minimum, spectrum.maximum, size)
    else:
        raise ValueError(f"unknown spectrum kind {spectrum.kind!r}")
    if values.shape != (size,) or not np.all(values > 0):
        raise ValueError("spectrum must have size positive values")
    return values


def haar_orthogonal(size: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-distributed orthogonal matrix: QR of a Gaussian matrix with diag(R) made positive."""
    q, r = np.linalg.qr(rng.standard_normal((size, size)))
    return q * np.where(np.diag(r) < 0, -1.0, 1.0)


@dataclass(frozen=True, eq=False)
class SpectralParameters:
    basis: np.ndarray
    eigenvalues: np.ndarray


class PositiveDefinite:
    family = "positive_definite"

    def __init__(self, spec: PositiveDefiniteSpec) -> None:
        self.spec = spec
        self.eigenvalues = spectrum_values(spec.spectrum, spec.size)
        self.eigenvalues.setflags(write=False)

    def sample(self, rng: np.random.Generator) -> SpectralParameters:
        return SpectralParameters(haar_orthogonal(self.spec.size, rng), self.eigenvalues)

    def construct(self, parameters: SpectralParameters) -> np.ndarray:
        """float64, exactly symmetric."""
        q, lam = parameters.basis, parameters.eigenvalues
        a = (q * lam) @ q.T
        return (a + a.T) / 2.0

    def generate(self, rng: np.random.Generator, dtype: str) -> Generated:
        parameters = self.sample(rng)
        constructed = self.construct(parameters)
        return Generated(parameters, constructed, realize(constructed, dtype))
