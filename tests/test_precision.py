import math
from fractions import Fraction

import mpmath
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tensorcrucible.precision import (
    BFLOAT16,
    FLOAT16,
    FLOAT32,
    FLOAT64,
    FORMATS,
    NonFiniteValue,
    bfloat16_to_float32,
    digest,
    float32_to_bfloat16,
    get_format,
    products_exact_in_float64,
    to_fraction,
    to_fractions,
    to_mpf,
)

NUMPY_FORMATS = [FLOAT16, FLOAT32, FLOAT64]


def from_bits(value, uint, flt):
    return np.array([value], dtype=uint).view(flt)[0]


def mpf_to_fraction(x):
    sign, man, exp, _ = x._mpf_  # man_exp drops the sign
    return (-1) ** sign * Fraction(man) * Fraction(2) ** exp


def bits_of(fmt):
    """Finite values from raw bits, sign drawn separately."""
    uint = {16: np.uint16, 32: np.uint32, 64: np.uint64}[fmt.bits]
    flt = fmt.storage_dtype.type
    sign_bit = 1 << (fmt.bits - 1)
    return (
        st.tuples(st.booleans(), st.integers(0, sign_bit - 1))
        .map(lambda t: from_bits(t[1] | (sign_bit if t[0] else 0), uint, flt))
        .filter(lambda x: math.isfinite(float(x)))
    )


# Format table


@pytest.mark.parametrize("fmt", NUMPY_FORMATS)
def test_format_matches_finfo(fmt):
    info = np.finfo(fmt.storage_dtype)
    assert fmt.eps == float(info.eps)
    assert fmt.max_finite == float(info.max)
    assert fmt.smallest_normal == float(info.smallest_normal)
    assert fmt.smallest_subnormal == float(info.smallest_subnormal)
    assert fmt.precision == info.nmant + 1


def test_unit_roundoffs():
    assert FLOAT16.unit_roundoff == 2.0**-11
    assert BFLOAT16.unit_roundoff == 2.0**-8
    assert FLOAT32.unit_roundoff == 2.0**-24
    assert FLOAT64.unit_roundoff == 2.0**-53
    for fmt in FORMATS.values():
        assert fmt.eps == 2 * fmt.unit_roundoff


def test_bfloat16_limits_match_decoded_bits():
    decode = bfloat16_to_float32
    assert BFLOAT16.max_finite == float(decode(np.array([0x7F7F], np.uint16))[0])
    assert BFLOAT16.smallest_normal == float(decode(np.array([0x0080], np.uint16))[0])
    assert BFLOAT16.smallest_subnormal == float(decode(np.array([0x0001], np.uint16))[0])


def test_get_format():
    assert get_format("float32") is FLOAT32
    assert get_format(np.float16) is FLOAT16
    assert get_format(np.dtype("float64")) is FLOAT64
    assert get_format("bfloat16") is BFLOAT16
    with pytest.raises(ValueError):
        get_format("int32")


def test_products_exact_predicate():
    assert products_exact_in_float64(FLOAT16)
    assert products_exact_in_float64(BFLOAT16)
    assert products_exact_in_float64(FLOAT32)
    assert not products_exact_in_float64(FLOAT64)


@given(bits_of(FLOAT32), bits_of(FLOAT32))
def test_float32_products_exact_in_float64(a, b):
    assert Fraction(float(a) * float(b)) == to_fraction(a) * to_fraction(b)


def test_float64_product_counterexample():
    x = 1.0 + 2.0**-52
    assert Fraction(x * x) != Fraction(x) * Fraction(x)


# Exact lifting


@given(st.sampled_from(NUMPY_FORMATS).flatmap(lambda f: st.tuples(st.just(f), bits_of(f))))
def test_lift_round_trip(fmt_and_value):
    fmt, x = fmt_and_value
    f = to_fraction(x)
    back = fmt.storage_dtype.type(float(f))
    if x == 0:
        assert f == 0
    else:
        assert back.tobytes() == x.tobytes()


def test_lift_specific_values():
    assert to_fraction(np.float32(2.0**-149)) == Fraction(1, 2**149)
    assert to_fraction(np.float16(2.0**-24)) == Fraction(1, 2**24)
    assert to_fraction(-0.0) == 0
    assert to_fraction(np.float32(16777216.0)) == 2**24
    assert to_fraction(np.float32(0.1)) == Fraction(13421773, 2**27)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_lift_non_finite_raises(value):
    with pytest.raises(NonFiniteValue):
        to_fraction(value)
    with pytest.raises(NonFiniteValue):
        to_mpf(np.float32(value))


@pytest.mark.parametrize(
    "value",
    ["0.1", 2**60 + 1, np.int64(3), np.longdouble(0.1), Fraction(1, 3), True],
)
def test_lift_rejects_inexact_types(value):
    with pytest.raises(TypeError):
        to_fraction(value)
    with pytest.raises(TypeError):
        to_mpf(value)


@pytest.mark.parametrize("dtype", [np.uint16, np.int32, np.longdouble, object])
def test_to_fractions_rejects_dtypes(dtype):
    with pytest.raises(TypeError):
        to_fractions(np.zeros(2, dtype=dtype))


def test_to_fractions_preserves_shape():
    a = np.arange(6, dtype=np.float32).reshape(2, 3) / np.float32(3)
    out = to_fractions(a)
    assert out.shape == (2, 3)
    assert out[1, 2] == to_fraction(a[1, 2])


@given(bits_of(FLOAT64))
def test_mpf_exact_under_low_context_precision(x):
    with mpmath.workprec(10):
        y = to_mpf(x)
    assert mpf_to_fraction(y) == to_fraction(x)


def test_mpf_keeps_higher_context_precision():
    with mpmath.workprec(200):
        y = to_mpf(1.0 + 2.0**-52)
        assert y + mpmath.mpf(2) ** -150 != y


# bfloat16


def bf16_reference(x):
    """Exact-rational bfloat16 rounding."""
    bits = int(np.array([x], np.float32).view(np.uint32)[0])
    low = bits >> 16
    high = low + 1
    value = to_fraction(x)

    def val(b):
        if (b & 0x7FFF) == 0x7F80:
            sign = -1 if b & 0x8000 else 1
            return Fraction(sign * 2**128)
        return to_fraction(bfloat16_to_float32(np.array([b], np.uint16))[0])

    d_low, d_high = abs(value - val(low)), abs(val(high) - value)
    if d_low < d_high:
        return low
    if d_high < d_low:
        return high
    return low if low % 2 == 0 else high


def test_bfloat16_round_trip_exhaustive():
    bits = np.arange(2**16, dtype=np.uint32).astype(np.uint16)
    decoded = bfloat16_to_float32(bits)
    encoded = float32_to_bfloat16(decoded)
    nan = np.isnan(decoded)
    assert np.array_equal(encoded[~nan], bits[~nan])
    assert np.all(np.isnan(bfloat16_to_float32(encoded[nan])))
    assert np.array_equal(encoded[nan] & 0x8000, bits[nan] & 0x8000)


@given(bits_of(FLOAT32))
def test_bfloat16_rounding_matches_reference(x):
    got = int(float32_to_bfloat16(np.array([x], np.float32))[0])
    assert got == bf16_reference(x)


@pytest.mark.parametrize(
    ("value_bits", "expected"),
    [
        (0x3F808000, 0x3F80),  # tie, even stays
        (0x3F818000, 0x3F82),  # tie, odd rounds up
        (0x3F808001, 0x3F81),  # above tie
        (0x7F7FFFFF, 0x7F80),  # overflow to inf
        (0xFF7FFFFF, 0xFF80),  # overflow to -inf
        (0x00008000, 0x0000),  # subnormal tie to zero
        (0x80000000, 0x8000),  # negative zero
    ],
)
def test_bfloat16_rounding_cases(value_bits, expected):
    x = np.array([value_bits], np.uint32).view(np.float32)
    assert int(float32_to_bfloat16(x)[0]) == expected


def test_bfloat16_non_contiguous_and_type_checks():
    x = np.arange(12, dtype=np.float32).reshape(3, 4).T
    assert np.array_equal(float32_to_bfloat16(x), float32_to_bfloat16(x.copy()))
    with pytest.raises(TypeError):
        float32_to_bfloat16(np.zeros(2, np.float64))
    with pytest.raises(TypeError):
        bfloat16_to_float32(np.zeros(2, np.int32))


# Digest


def test_digest_ignores_layout_and_byte_order():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    ref = digest(a)
    assert digest(np.asfortranarray(a)) == ref
    assert digest(a.astype(">f4")) == ref
    assert digest(a.T.T) == ref
    wide = np.zeros((3, 8), np.float32)
    wide[:, ::2] = a
    assert digest(wide[:, ::2]) == ref


def test_digest_sensitive_to_values_dtype_shape():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    ref = digest(a)
    b = a.copy()
    b[2, 3] = np.nextafter(b[2, 3], np.float32(np.inf))
    assert digest(b) != ref
    assert digest(a.reshape(4, 3)) != ref
    assert digest(a.astype(np.float64)) != ref
    assert digest(np.float32(-0.0)) != digest(np.float32(0.0))


def test_digest_bfloat16_label():
    bits = np.array([0x3F80, 0x4000], np.uint16)
    assert digest(bits, "bfloat16") != digest(bits)
    with pytest.raises(TypeError):
        digest(np.zeros(2, np.float32), "bfloat16")
    with pytest.raises(ValueError):
        digest(np.zeros(2, np.float32), "float64")


@pytest.mark.parametrize("dtype", [object, np.complex64, "U3", "datetime64[s]"])
def test_digest_rejects_non_numeric(dtype):
    with pytest.raises(TypeError):
        digest(np.zeros(2, dtype=dtype))
