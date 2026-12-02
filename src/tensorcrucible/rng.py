"""Reproducible random streams."""

from __future__ import annotations

import numpy as np


def candidate_rng(seed: int, index: int, slot: int = 0) -> np.random.Generator:
    """Independent PCG64 stream per (seed, candidate index, input slot)."""
    for name, value in (("seed", seed), ("index", index), ("slot", slot)):
        if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    sequence = np.random.SeedSequence(int(seed), spawn_key=(int(index), int(slot)))
    return np.random.Generator(np.random.PCG64(sequence))
