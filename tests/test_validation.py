from fractions import Fraction

import numpy as np
import pytest

from tensorcrucible.families import Realized, family_for
from tensorcrucible.precision import FORMATS, get_format, round_to_format
from tensorcrucible.rng import candidate_rng
from tensorcrucible.specification import (
    BoundedVectorSpec,
    Interval,
    PositiveDefiniteSpec,
    Spectrum,
)
from tensorcrucible.status import Evidence
from tensorcrucible.validation import leading_minors_positive, validate

DTYPES = list(FORMATS)


def pd_spec(size=16, minimum=1.0, maximum=100.0, condition=(30.0, 120.0)):
    interval = Interval(*condition) if condition else None
    return PositiveDefiniteSpec(size, Spectrum("geometric", minimum, maximum), interval)


def realized_of(matrix, dtype="float64"):
    return Realized(round_to_format(np.asarray(matrix, dtype=np.float64), get_format(dtype)), dtype)


def exact_leading_minors(a):
    """Independent reference: determinants of leading blocks by Fraction elimination."""
    n = len(a)
    result = []
    for k in range(1, n + 1):
        m = [[Fraction(float(a[i][j])) for j in range(k)] for i in range(k)]
        det = Fraction(1)
        for c in range(k):
            pivot_row = next((r for r in range(c, k) if m[r][c] != 0), None)
            if pivot_row is None:
                det = Fraction(0)
                break
            if pivot_row != c:
                m[c], m[pivot_row] = m[pivot_row], m[c]
                det = -det
            det *= m[c][c]
            for r in range(c + 1, k):
                f = m[r][c] / m[c][c]
                for j in range(c, k):
                    m[r][j] -= f * m[c][j]
        result.append(det)
    return result


# Generated matrices


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("exact", [False, True])
def test_generated_matrix_admitted(dtype, exact):
    spec = pd_spec()
    realized = family_for(spec).generate(candidate_rng(11, 0), dtype).realized
    report = validate(realized, spec, exact=exact)
    assert report.admitted, report.reason
    assert report.reason == ""
    assert report.get("symmetric").evidence is Evidence.VERIFIED
    definite = report.get("positive_definite")
    assert definite.evidence is (Evidence.VERIFIED if exact else Evidence.ESTIMATED)
    condition = report.get("condition_2")
    assert condition.evidence is Evidence.ESTIMATED
    assert 95.0 < condition.value < 105.0


def test_float16_tiny_eigenvalue_rejected():
    spec = pd_spec(16, 1e-9, 1.0, condition=None)
    realized = family_for(spec).generate(candidate_rng(3, 0), "float16").realized
    estimated = validate(realized, spec)
    verified = validate(realized, spec, exact=True)
    assert not estimated.admitted
    assert not verified.admitted
    assert verified.get("positive_definite").passed is False
    assert estimated.get("positive_definite").passed in (False, None)


def test_condition_outside_range_fails():
    spec = pd_spec(condition=(1.0, 50.0))
    realized = family_for(spec).generate(candidate_rng(1, 0), "float32").realized
    report = validate(realized, spec)
    assert report.get("condition_2").passed is False
    assert "outside" in report.reason


def test_condition_only_upper_or_lower():
    for condition, expected in (((None, 150.0), True), ((150.0, None), False)):
        spec = pd_spec(condition=condition)
        realized = family_for(spec).generate(candidate_rng(1, 0), "float64").realized
        assert validate(realized, spec).get("condition_2").passed is expected


def test_no_condition_constraint_no_measurement():
    spec = pd_spec(condition=None)
    realized = family_for(spec).generate(candidate_rng(1, 0), "float32").realized
    report = validate(realized, spec)
    assert report.admitted
    with pytest.raises(KeyError):
        report.get("condition_2")


# Hand-made matrices


def test_identity():
    spec = pd_spec(2, 1.0, 1.0, condition=(1.0, 1.5))
    for exact in (False, True):
        report = validate(realized_of(np.eye(2)), spec, exact=exact)
        assert report.admitted, report.reason


def test_exact_condition_request_cannot_be_confirmed_by_estimate():
    report = validate(realized_of(np.eye(2)), pd_spec(2, 1.0, 1.0, condition=(1.0, 1.0)))
    condition = report.get("condition_2")
    assert condition.passed is None
    assert condition.value == 1.0
    assert "straddles" in report.reason


@pytest.mark.parametrize("exact", [False, True])
def test_indefinite(exact):
    report = validate(
        realized_of([[1.0, 2.0], [2.0, 1.0]]), pd_spec(2, condition=None), exact=exact
    )
    assert report.get("positive_definite").passed is False
    assert not report.admitted


def test_singular_psd_is_undetermined_estimated_and_false_exact():
    a = [[1.0, 1.0], [1.0, 1.0]]
    spec = pd_spec(2, condition=None)
    estimated = validate(realized_of(a), spec)
    assert estimated.get("positive_definite").passed is None
    assert "undetermined" in estimated.reason
    assert not estimated.admitted
    verified = validate(realized_of(a), spec, exact=True)
    assert verified.get("positive_definite").passed is False
    assert "leading minor 2" in verified.reason


def test_singular_psd_condition_undetermined():
    report = validate(realized_of([[1.0, 1.0], [1.0, 1.0]]), pd_spec(2))
    assert report.get("condition_2").passed is None
    assert "requires positive definite" in report.reason


def test_asymmetric_stops_before_definiteness():
    report = validate(realized_of([[2.0, 1.0], [0.0, 2.0]]), pd_spec(2))
    assert report.get("symmetric").passed is False
    assert report.get("symmetric").value == 1.0
    with pytest.raises(KeyError):
        report.get("positive_definite")
    assert not report.admitted


def test_one_ulp_asymmetry_detected():
    a = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float32)
    a[0, 1] = np.nextafter(a[0, 1], np.float32(2))
    report = validate(Realized(a, "float32"), pd_spec(2))
    assert report.get("symmetric").passed is False


def test_non_finite():
    report = validate(realized_of([[1.0, np.nan], [np.nan, 1.0]]), pd_spec(2))
    assert report.get("finite").passed is False
    assert report.get("finite").value == 2.0
    assert not report.admitted
    with pytest.raises(KeyError):
        report.get("symmetric")


def test_wrong_shape():
    report = validate(realized_of(np.eye(3)), pd_spec(2))
    assert report.get("shape").passed is False
    assert not report.admitted


def test_zero_matrix():
    spec = pd_spec(3, condition=None)
    assert (
        validate(realized_of(np.zeros((3, 3))), spec, exact=True).get("positive_definite").passed
        is False
    )
    assert validate(realized_of(np.zeros((3, 3))), spec).get("positive_definite").passed is None


# Exact test against an independent reference


def test_bareiss_matches_fraction_elimination():
    rng = np.random.default_rng(0)
    seen = {True: 0, False: 0}
    for _ in range(300):
        n = int(rng.integers(1, 6))
        b = rng.standard_normal((n, n)).astype(np.float32).astype(np.float64)
        shift = float(rng.uniform(-2.0, 2.0))
        a = (b @ b.T / n + shift * np.eye(n)).astype(np.float32).astype(np.float64)
        a = (a + a.T) / 2
        minors = exact_leading_minors(a)
        expected = all(m > 0 for m in minors)
        first_bad = next((i for i, m in enumerate(minors) if m <= 0), -1)
        assert leading_minors_positive(a) == (expected, first_bad)
        seen[expected] += 1
    assert seen[True] > 20 and seen[False] > 20


def test_bareiss_on_tiny_and_huge_scales():
    for scale in (2.0**-1000, 2.0**-1070, 2.0**900):
        a = np.array([[2.0, 1.0], [1.0, 2.0]]) * scale
        assert leading_minors_positive(a) == (True, -1)
        assert leading_minors_positive(-a) == (False, 0)


NEARLY_SINGULAR = np.array(
    [
        [1.4503026346311128, -0.8122500896643595, 1.0738252709133569],
        [-0.8122500896643595, 0.6101343831389606, -1.0571580899584805],
        [1.0738252709133569, -1.0571580899584805, 2.1331861571622697],
    ]
)


def test_exact_where_floating_point_gets_the_sign_wrong():
    assert all(m > 0 for m in exact_leading_minors(NEARLY_SINGULAR))
    assert np.linalg.det(NEARLY_SINGULAR) <= 0.0
    assert leading_minors_positive(NEARLY_SINGULAR) == (True, -1)
    spec = pd_spec(3, condition=None)
    assert validate(realized_of(NEARLY_SINGULAR), spec).get("positive_definite").passed is None
    assert validate(realized_of(NEARLY_SINGULAR), spec, exact=True).admitted


def test_bareiss_detects_one_ulp_from_singular():
    a = np.array([[1.0, 1.0], [1.0, np.nextafter(1.0, 2.0)]])
    assert leading_minors_positive(a) == (True, -1)
    a[1, 1] = np.nextafter(1.0, 0.0)
    assert leading_minors_positive(a) == (False, 1)


def test_estimated_and_exact_agree_when_estimate_decides():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = int(rng.integers(2, 8))
        b = rng.standard_normal((n, n))
        a = b @ b.T / n + float(rng.uniform(-1.5, 1.5)) * np.eye(n)
        a = (a + a.T) / 2
        spec = pd_spec(n, condition=None)
        estimated = validate(realized_of(a), spec).get("positive_definite").passed
        exact = validate(realized_of(a), spec, exact=True).get("positive_definite").passed
        if estimated is not None:
            assert estimated == exact


# Bounded vector


@pytest.mark.parametrize("dtype", DTYPES)
def test_generated_vector_admitted(dtype):
    spec = BoundedVectorSpec(64, -1.0, 1.0)
    realized = family_for(spec).generate(candidate_rng(0, 0), dtype).realized
    report = validate(realized, spec)
    assert report.admitted, report.reason
    assert all(m.evidence is Evidence.VERIFIED for m in report.measurements)


def test_vector_out_of_range():
    spec = BoundedVectorSpec(3, -1.0, 1.0)
    report = validate(realized_of([0.0, 1.5, -0.5]), spec)
    assert report.get("range").passed is False
    assert report.get("range").value == 1.5
    assert "1.5" in report.reason


def test_vector_just_outside_range():
    spec = BoundedVectorSpec(1, 0.0, 0.3)
    report = validate(Realized(np.array([0.3], dtype=np.float32), "float32"), spec)
    assert report.get("range").passed is False


def test_vector_non_finite_and_shape():
    spec = BoundedVectorSpec(2, -1.0, 1.0)
    assert validate(realized_of([0.0, np.inf]), spec).get("finite").passed is False
    assert validate(realized_of([0.0, 0.0, 0.0]), spec).get("shape").passed is False


def test_unknown_spec_type():
    with pytest.raises(TypeError):
        validate(realized_of([0.0]), object())
