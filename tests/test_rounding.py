import bisect
from fractions import Fraction
from functools import cache

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from tensorcrucible.precision import (
    BFLOAT16,
    FLOAT16,
    FLOAT32,
    FLOAT64,
    bfloat16_to_float32,
    float32_to_bfloat16,
    float64_to_bfloat16,
    next_representable,
    round_to_format,
    storage_to_float64,
)

finite_doubles = st.floats(allow_nan=False, allow_infinity=False)


def decode16(bits, fmt):
    b = np.array(bits, dtype=np.uint16)
    with np.errstate(invalid="ignore"):
        return bfloat16_to_float32(b).astype(np.float64) if fmt is BFLOAT16 else b.view(np.float16)


@cache
def table(fmt):
    """Sorted finite non-zero values of a 16-bit format, as exact fractions, with their bits."""
    bits = np.arange(2**16, dtype=np.uint32).astype(np.uint16)
    values = np.asarray(decode16(bits, fmt), dtype=np.float64)
    keep = np.isfinite(values) & (values != 0)
    pairs = sorted(
        (Fraction(float(v)), int(b)) for v, b in zip(values[keep], bits[keep], strict=True)
    )
    return [p[0] for p in pairs], [p[1] for p in pairs]


def nearest_bits(x, fmt):
    """Reference round-to-nearest-even of float64 x into a 16-bit format."""
    sign = 0x8000 if np.signbit(x) else 0
    v = Fraction(x)
    overflow = Fraction(2) ** (fmt.max_exponent + 1) - Fraction(2) ** (
        fmt.max_exponent - fmt.precision
    )
    if abs(v) >= overflow:
        return sign | (0x7F80 if fmt is BFLOAT16 else 0x7C00)
    values, bits = table(fmt)
    smallest = Fraction(fmt.smallest_subnormal)
    if abs(v) <= smallest / 2:
        return sign  # rounds to zero, tie at half goes to even (zero)
    i = bisect.bisect_left(values, v)
    candidates = []
    for j in (i - 1, i):
        if 0 <= j < len(values):
            candidates.append((abs(values[j] - v), bits[j] & 1, bits[j]))
    if (v > 0 and i == 0) or (v < 0 and i == len(values)):
        candidates.append((abs(v), 0, sign))
    candidates.sort()
    return candidates[0][2]


# float64 to bfloat16


@given(finite_doubles)
@example(1.0 + 2.0**-8 + 2.0**-40)  # above a bfloat16 tie by less than float32 can hold
@example(-(1.0 + 2.0**-8 + 2.0**-40))
@example(1.0 + 2.0**-8)  # exact tie, stays even
@example(3.3961e38)
@example(2.0**-134)
@example(2.0**-134 + 2.0**-160)
@example(-0.0)
def test_float64_to_bfloat16_matches_reference(x):
    got = int(float64_to_bfloat16(np.array(x, dtype=np.float64)))
    assert got == nearest_bits(x, BFLOAT16)


def test_double_rounding_counterexample():
    x = np.array([1.0 + 2.0**-8 + 2.0**-40])
    naive = float32_to_bfloat16(x.astype(np.float32))
    correct = float64_to_bfloat16(x)
    assert int(naive[0]) == 0x3F80
    assert int(correct[0]) == 0x3F81


def test_float64_to_bfloat16_non_finite_and_shape():
    x = np.array([[np.inf, -np.inf], [np.nan, 1e300]])
    out = float64_to_bfloat16(x)
    assert out.shape == (2, 2)
    assert out.dtype == np.uint16
    assert int(out[0, 0]) == 0x7F80
    assert int(out[0, 1]) == 0xFF80
    assert np.isnan(bfloat16_to_float32(out[1, 0]))
    assert int(out[1, 1]) == 0x7F80
    with pytest.raises(TypeError):
        float64_to_bfloat16(np.zeros(2, np.float32))


def test_float64_to_bfloat16_zero_dim():
    assert int(float64_to_bfloat16(np.float64(1.0 + 2.0**-8 + 2.0**-40))) == 0x3F81


# NumPy float64 to float16 is a single correct rounding


@given(finite_doubles)
@example(1.0 + 2.0**-11 + 2.0**-40)
@example(65520.0)
@example(65519.99)
@example(2.0**-25)
@example(2.0**-25 + 2.0**-60)
def test_numpy_float64_to_float16_matches_reference(x):
    with np.errstate(over="ignore"):
        got = int(np.array(x, dtype=np.float64).astype(np.float16).view(np.uint16))
    assert got == nearest_bits(x, FLOAT16)


# round_to_format and storage_to_float64


@pytest.mark.parametrize("fmt", [FLOAT16, BFLOAT16, FLOAT32, FLOAT64])
def test_round_trip_through_storage(fmt):
    x = np.array([0.0, -0.0, 1.0, -2.5, 1e-3, 1e4])
    storage = round_to_format(x, fmt)
    assert storage.dtype == fmt.storage_dtype
    back = storage_to_float64(storage, fmt)
    assert np.array_equal(storage_to_float64(round_to_format(back, fmt), fmt), back)
    assert np.array_equal(np.signbit(back), np.signbit(x))


def test_round_to_format_type_checks():
    with pytest.raises(TypeError):
        round_to_format(np.zeros(2, np.float32), FLOAT16)
    with pytest.raises(TypeError):
        storage_to_float64(np.zeros(2, np.float32), BFLOAT16)


# next_representable


@pytest.mark.parametrize("fmt", [FLOAT16, FLOAT32, FLOAT64])
@pytest.mark.parametrize("direction", [1, -1])
def test_next_matches_numpy_nextafter(fmt, direction):
    t = fmt.storage_dtype.type
    xs = np.array([0.0, 1.0, -1.0, fmt.smallest_subnormal, -fmt.max_finite, 3.5, -7.25], dtype=t)
    target = t(np.inf) if direction == 1 else t(-np.inf)
    with np.errstate(over="ignore"):
        expected = np.nextafter(xs, target)
    got = next_representable(xs, fmt, direction)
    assert got.tobytes() == expected.tobytes()


def test_next_from_signed_zero():
    for z in (0.0, -0.0):
        up = next_representable(np.array([z], np.float32), FLOAT32, 1)
        down = next_representable(np.array([z], np.float32), FLOAT32, -1)
        assert up[0] == FLOAT32.smallest_subnormal
        assert down[0] == -FLOAT32.smallest_subnormal


def test_next_bfloat16_matches_table():
    _values, bits = table(BFLOAT16)
    for i in range(0, len(bits) - 1, 997):
        up = int(next_representable(np.array([bits[i]], np.uint16), BFLOAT16, 1)[0])
        assert up == bits[i + 1]
        down = int(next_representable(np.array([bits[i + 1]], np.uint16), BFLOAT16, -1)[0])
        assert down == bits[i]


def test_next_max_finite_up_is_inf():
    up = next_representable(np.array([FLOAT16.max_finite], np.float16), FLOAT16, 1)
    assert np.isposinf(up[0])


def test_next_rejects_non_finite_and_bad_direction():
    with pytest.raises(ValueError):
        next_representable(np.array([np.inf], np.float32), FLOAT32, 1)
    with pytest.raises(ValueError):
        next_representable(np.array([1.0], np.float32), FLOAT32, 2)
