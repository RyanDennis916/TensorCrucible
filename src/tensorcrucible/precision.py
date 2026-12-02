"""Float formats, exact lifting, bfloat16, digests."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from fractions import Fraction

import mpmath
import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class FloatFormat:
    """precision includes the implicit bit."""

    name: str
    bits: int
    precision: int
    min_exponent: int
    max_exponent: int
    storage_dtype: np.dtype

    @property
    def unit_roundoff(self) -> float:
        return 2.0**-self.precision

    @property
    def eps(self) -> float:
        return 2.0 ** (1 - self.precision)

    @property
    def smallest_normal(self) -> float:
        return 2.0**self.min_exponent

    @property
    def smallest_subnormal(self) -> float:
        return 2.0 ** (self.min_exponent - self.precision + 1)

    @property
    def max_finite(self) -> float:
        return (2.0 - 2.0 ** (1 - self.precision)) * 2.0**self.max_exponent


FLOAT16 = FloatFormat("float16", 16, 11, -14, 15, np.dtype(np.float16))
BFLOAT16 = FloatFormat("bfloat16", 16, 8, -126, 127, np.dtype(np.uint16))
FLOAT32 = FloatFormat("float32", 32, 24, -126, 127, np.dtype(np.float32))
FLOAT64 = FloatFormat("float64", 64, 53, -1022, 1023, np.dtype(np.float64))

FORMATS: dict[str, FloatFormat] = {f.name: f for f in (FLOAT16, BFLOAT16, FLOAT32, FLOAT64)}


def get_format(dtype: str | np.dtype | type) -> FloatFormat:
    name = dtype if isinstance(dtype, str) else np.dtype(dtype).name
    try:
        return FORMATS[name]
    except KeyError:
        raise ValueError(f"unsupported float format: {name}") from None


def products_exact_in_float64(fmt: FloatFormat) -> bool:
    """Products of two fmt values are exact in float64."""
    fits_precision = 2 * fmt.precision <= FLOAT64.precision
    smallest = 2 * (fmt.min_exponent - fmt.precision + 1)
    no_underflow = smallest >= FLOAT64.min_exponent - FLOAT64.precision + 1
    no_overflow = 2 * (fmt.max_exponent + 1) <= FLOAT64.max_exponent + 1
    return fits_precision and no_underflow and no_overflow


class NonFiniteValue(ValueError):
    pass


_LIFTABLE_DTYPES = frozenset({np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.float64)})
_LIFTABLE_TYPES = (float, np.float16, np.float32)  # np.float64 subclasses float


def _finite_float(x: float | np.floating) -> float:
    if not isinstance(x, _LIFTABLE_TYPES):
        raise TypeError(f"cannot lift {type(x).__name__} exactly; decode bfloat16 first")
    v = float(x)  # exact widening
    if not math.isfinite(v):
        raise NonFiniteValue(v)
    return v


def to_fraction(x: float | np.floating) -> Fraction:
    """Signed zero maps to 0."""
    return Fraction(_finite_float(x))


def to_fractions(array: npt.ArrayLike) -> npt.NDArray[np.object_]:
    a = np.asarray(array)
    if a.dtype not in _LIFTABLE_DTYPES:
        raise TypeError(f"cannot lift {a.dtype} exactly; decode bfloat16 first")
    out = np.empty(a.shape, dtype=object)
    for index, value in np.ndenumerate(a):
        out[index] = to_fraction(value)
    return out


def to_mpf(x: float | np.floating) -> mpmath.mpf:
    """Exact at any context precision."""
    v = _finite_float(x)
    with mpmath.workprec(max(mpmath.mp.prec, FLOAT64.precision)):
        return mpmath.mpf(v)


def bfloat16_to_float32(bits: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """Exact."""
    b = np.asarray(bits)
    if b.dtype != np.uint16:
        raise TypeError(f"expected uint16 bits, got {b.dtype}")
    return (b.astype(np.uint32) << np.uint32(16)).view(np.float32)


def float32_to_bfloat16(values: npt.ArrayLike) -> npt.NDArray[np.uint16]:
    """Round to nearest even. float32 only, to avoid double rounding."""
    x = np.asarray(values)
    if x.dtype != np.float32:
        raise TypeError(f"expected float32, got {x.dtype}")
    bits = x.view(np.uint32)
    nan = np.isnan(x)
    safe = np.where(nan, np.uint32(0), bits)
    lsb = (safe >> np.uint32(16)) & np.uint32(1)
    rounded = ((safe + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    quiet = ((bits >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(nan, quiet, rounded)


def float64_to_bfloat16(values: npt.ArrayLike) -> npt.NDArray[np.uint16]:
    """Round to nearest even, via round-to-odd float32 to avoid double rounding."""
    x = np.asarray(values)
    if x.dtype != np.float64:
        raise TypeError(f"expected float64, got {x.dtype}")
    with np.errstate(over="ignore"):
        t = x.astype(np.float32)
    bits = t.view(np.uint32).copy()
    back = t.astype(np.float64)
    inexact = np.isfinite(x) & (back != x)
    bits[inexact & (np.abs(back) > np.abs(x))] -= np.uint32(1)  # truncate toward zero
    bits[inexact] |= np.uint32(1)
    return float32_to_bfloat16(bits.view(np.float32))


_UINT = {16: np.uint16, 32: np.uint32, 64: np.uint64}


def round_to_format(values: npt.ArrayLike, fmt: FloatFormat) -> np.ndarray:
    """Round float64 values to fmt storage, nearest even. bfloat16 returns uint16 bits."""
    x = np.asarray(values)
    if x.dtype != np.float64:
        raise TypeError(f"expected float64, got {x.dtype}")
    if fmt is BFLOAT16:
        return float64_to_bfloat16(x)
    with np.errstate(over="ignore"):
        return x.astype(fmt.storage_dtype)


def storage_to_float64(storage: npt.ArrayLike, fmt: FloatFormat) -> npt.NDArray[np.float64]:
    """Exact."""
    a = np.asarray(storage)
    if a.dtype != fmt.storage_dtype:
        raise TypeError(f"expected {fmt.storage_dtype} storage for {fmt.name}, got {a.dtype}")
    if fmt is BFLOAT16:
        return bfloat16_to_float32(a).astype(np.float64)
    return a.astype(np.float64)


def next_representable(storage: npt.ArrayLike, fmt: FloatFormat, direction: int) -> np.ndarray:
    """Adjacent fmt value toward +inf (direction 1) or -inf (direction -1). Finite input only."""
    if direction not in (1, -1):
        raise ValueError("direction must be 1 or -1")
    a = np.asarray(storage)
    if not np.all(np.isfinite(storage_to_float64(a, fmt))):
        raise ValueError("finite values only")
    uint = _UINT[fmt.bits]
    sign = uint(1 << (fmt.bits - 1))
    b = a.view(uint)
    magnitude = (b & ~sign).astype(np.int64)
    ordered = np.where((b & sign) != 0, -magnitude, magnitude) + direction
    stepped = np.abs(ordered).astype(uint)
    stepped = np.where(ordered < 0, stepped | sign, stepped).astype(uint)
    return stepped.view(fmt.storage_dtype)


def digest(array: npt.ArrayLike, logical_dtype: str | None = None) -> str:
    """SHA-256 of values, independent of layout and byte order."""
    a = np.asarray(array)
    if a.dtype.kind not in "biuf":
        raise TypeError(f"cannot digest dtype {a.dtype}")
    name = logical_dtype or a.dtype.name
    if name == "bfloat16":
        if a.dtype != np.uint16:
            raise TypeError("bfloat16 arrays must be stored as uint16 bits")
    elif name != a.dtype.name:
        raise ValueError(f"logical dtype {name} does not match storage {a.dtype.name}")
    canonical = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
    header = f"{name}|{','.join(map(str, a.shape))}|<".encode()
    h = hashlib.sha256()
    h.update(header)
    h.update(b"\0")
    h.update(canonical.tobytes())
    return h.hexdigest()
