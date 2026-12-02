"""Shared family types and realization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from tensorcrucible.precision import (
    FloatFormat,
    digest,
    get_format,
    round_to_format,
    storage_to_float64,
)
from tensorcrucible.status import SupportStatus


class ConstructionFailed(Exception):
    status = SupportStatus.CONSTRUCTION_FAILED


@dataclass(frozen=True, eq=False)
class Realized:
    """Values as supplied to the target. bfloat16 is stored as uint16 bits. Read-only."""

    storage: np.ndarray
    dtype: str

    def __post_init__(self) -> None:
        if self.storage.dtype != self.format.storage_dtype:
            raise TypeError(f"storage {self.storage.dtype} does not match {self.dtype}")
        self.storage.setflags(write=False)

    @property
    def format(self) -> FloatFormat:
        return get_format(self.dtype)

    def to_float64(self) -> np.ndarray:
        return storage_to_float64(self.storage, self.format)

    def digest(self) -> str:
        return digest(self.storage, self.dtype)


@dataclass(frozen=True, eq=False)
class Generated:
    parameters: Any
    constructed: np.ndarray
    realized: Realized


def realize(constructed: np.ndarray, dtype: str) -> Realized:
    storage = round_to_format(constructed, get_format(dtype))
    return Realized(np.ascontiguousarray(storage), dtype)
