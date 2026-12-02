import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tensorcrucible.precision import NonFiniteValue
from tensorcrucible.references.exact_small import check_sum, exact_sum, sum_condition
from tensorcrucible.references.ordered import serial_sum
from tensorcrucible.status import ReferenceLevel

CANCELLATION = np.array([2.0**24, 1.0, -(2.0**24)], dtype=np.float32)


# Section 13.1


def test_cancellation_serial_float32_loses_the_one():
    assert exact_sum(CANCELLATION) == 1
    computed = serial_sum(CANCELLATION)
    assert computed.dtype == np.float32
    assert computed == 0.0


def test_cancellation_check():
    check = check_sum(CANCELLATION, serial_sum(CANCELLATION))
    assert check.exact == 1
    assert check.computed == 0.0
    assert check.computed_finite
    assert check.absolute_error == 1
    assert check.relative_error == 1
    assert check.condition == 2**25 + 1
    assert check.level is ReferenceLevel.CERTIFIED


def test_reordering_recovers_exact_sum():
    reordered = CANCELLATION[[0, 2, 1]]
    assert serial_sum(reordered) == 1.0
    assert check_sum(reordered, serial_sum(reordered)).absolute_error == 0


def test_numpy_sum_observed_not_asserted():
    check = check_sum(CANCELLATION, np.sum(CANCELLATION))
    assert check.absolute_error in (0, 1)


def test_float16_analog():
    values = np.array([2.0**11, 1.0, -(2.0**11)], dtype=np.float16)
    assert serial_sum(values) == 0.0
    assert serial_sum(values).dtype == np.float16
    assert exact_sum(values) == 1


# Properties


finite_doubles = st.floats(allow_nan=False, allow_infinity=False, min_value=-1e300, max_value=1e300)


@given(st.lists(finite_doubles, max_size=50))
def test_exact_sum_rounds_to_fsum(xs):
    assert float(exact_sum(np.array(xs, dtype=np.float64))) == math.fsum(xs)


@given(st.lists(finite_doubles, min_size=1, max_size=50))
def test_condition_at_least_one(xs):
    c = sum_condition(np.array(xs, dtype=np.float64))
    assert c is None or c >= 1


def test_serial_sum_matches_python_loop_float64():
    xs = [0.1, 0.2, 0.3, -0.6, 1e16, 1.0, -1e16]
    acc = xs[0]
    for v in xs[1:]:
        acc += v
    assert serial_sum(np.array(xs)) == acc


def test_serial_sum_row_major_order():
    a = np.array([[2.0**24, -(2.0**24)], [1.0, 0.0]], dtype=np.float32)
    assert serial_sum(a) == 1.0
    assert serial_sum(a.T) == 0.0


# Edge cases


def test_zero_exact_sum():
    values = np.array([1.5, -1.5], dtype=np.float32)
    check = check_sum(values, serial_sum(values))
    assert check.exact == 0
    assert check.absolute_error == 0
    assert check.relative_error is None
    assert check.condition is None


def test_empty():
    empty = np.array([], dtype=np.float32)
    assert exact_sum(empty) == 0
    assert serial_sum(empty) == 0.0
    assert not np.signbit(serial_sum(empty))


def test_single_negative_zero_kept():
    assert np.signbit(serial_sum(np.array([-0.0], dtype=np.float32)))


def test_non_finite_computed_recorded():
    check = check_sum(CANCELLATION, np.float32(np.inf))
    assert not check.computed_finite
    assert check.absolute_error is None
    assert check.relative_error is None
    assert check.exact == 1


def test_non_finite_input_raises():
    with pytest.raises(NonFiniteValue):
        exact_sum(np.array([1.0, np.nan], dtype=np.float32))


def test_type_checks():
    with pytest.raises(TypeError):
        check_sum(CANCELLATION, "nan")
    with pytest.raises(TypeError):
        serial_sum(np.array([1, 2], dtype=np.int32))
    with pytest.raises(TypeError):
        exact_sum(np.array([1, 2], dtype=np.int32))


def test_overflow_in_serial_sum_is_visible():
    big = np.array([60000.0, 60000.0, -60000.0], dtype=np.float16)
    with np.errstate(over="ignore"):
        computed = serial_sum(big)
    check = check_sum(big, computed)
    assert not check.computed_finite
    assert check.exact == 60000
