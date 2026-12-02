import numpy as np
import pytest

from tensorcrucible.families import (
    BoundedVector,
    ConstructionFailed,
    PositiveDefinite,
    Realized,
    family_for,
    realize,
)
from tensorcrucible.families.dense import representable_bounds
from tensorcrucible.families.spectral import haar_orthogonal, spectrum_values
from tensorcrucible.precision import (
    FORMATS,
    get_format,
    next_representable,
    round_to_format,
    storage_to_float64,
)
from tensorcrucible.rng import candidate_rng
from tensorcrucible.specification import BoundedVectorSpec, PositiveDefiniteSpec, Spectrum

DTYPES = list(FORMATS)


def pd(size=16, kind="geometric", minimum=1.0, maximum=100.0, values=None):
    spectrum = (
        Spectrum(kind, values=values) if kind == "explicit" else Spectrum(kind, minimum, maximum)
    )
    return PositiveDefinite(PositiveDefiniteSpec(size, spectrum))


# rng


def test_candidate_rng_reproducible_and_independent():
    a = candidate_rng(11, 5, 0).standard_normal(4)
    assert np.array_equal(a, candidate_rng(11, 5, 0).standard_normal(4))
    assert not np.array_equal(a, candidate_rng(11, 6, 0).standard_normal(4))
    assert not np.array_equal(a, candidate_rng(11, 5, 1).standard_normal(4))
    assert not np.array_equal(a, candidate_rng(12, 5, 0).standard_normal(4))


def test_candidate_rng_order_independent():
    forward = [candidate_rng(3, i).random() for i in range(5)]
    backward = [candidate_rng(3, i).random() for i in reversed(range(5))]
    assert forward == backward[::-1]


def test_candidate_rng_is_pcg64():
    assert isinstance(candidate_rng(0, 0).bit_generator, np.random.PCG64)


@pytest.mark.parametrize("bad", [-1, 1.5, True, "1"])
def test_candidate_rng_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        candidate_rng(bad, 0)


# spectrum and orthogonal factor


def test_spectrum_values():
    g = spectrum_values(Spectrum("geometric", 1.0, 100.0), 5)
    assert g[0] == 1.0 and g[-1] == 100.0
    assert np.allclose(g[1:] / g[:-1], 100.0**0.25)
    lin = spectrum_values(Spectrum("linear", 2.0, 10.0), 5)
    assert np.array_equal(lin, [2.0, 4.0, 6.0, 8.0, 10.0])
    ex = spectrum_values(Spectrum("explicit", values=(3.0, 1.0)), 2)
    assert np.array_equal(ex, [3.0, 1.0])
    assert np.array_equal(spectrum_values(Spectrum("geometric", 2.0, 2.0), 1), [2.0])


@pytest.mark.parametrize("size", [1, 2, 16, 64])
def test_haar_orthogonal(size):
    q = haar_orthogonal(size, candidate_rng(1, 0))
    assert np.linalg.norm(q.T @ q - np.eye(size)) < 1e-13 * max(size, 1)


def test_haar_sign_convention_gives_positive_r_diagonal():
    rng = candidate_rng(2, 0)
    q = haar_orthogonal(8, rng)
    g = candidate_rng(2, 0).standard_normal((8, 8))
    r = q.T @ g
    assert np.all(np.diag(r) > 0)


# positive definite


def test_constructed_exactly_symmetric_with_requested_spectrum():
    family = pd(64)
    params = family.sample(candidate_rng(11, 0))
    a = family.construct(params)
    assert a.dtype == np.float64
    assert np.array_equal(a, a.T)
    eig = np.linalg.eigvalsh(a)
    assert np.allclose(eig, np.sort(family.eigenvalues), rtol=0, atol=1e-11)


@pytest.mark.parametrize("dtype", DTYPES)
def test_realized_exactly_symmetric_in_every_dtype(dtype):
    generated = pd(32).generate(candidate_rng(11, 0), dtype)
    realized = generated.realized
    assert realized.dtype == dtype
    assert realized.storage.dtype == get_format(dtype).storage_dtype
    assert np.array_equal(realized.storage, realized.storage.T)
    values = realized.to_float64()
    assert np.all(np.isfinite(values))


@pytest.mark.parametrize("dtype", DTYPES)
def test_realized_is_rounding_of_constructed(dtype):
    generated = pd(8).generate(candidate_rng(4, 0), dtype)
    fmt = get_format(dtype)
    error = np.abs(generated.realized.to_float64() - generated.constructed)
    bound = np.abs(generated.constructed) * fmt.unit_roundoff + fmt.smallest_subnormal
    assert np.all(error <= bound)


def test_generate_reproducible():
    family = pd(16)
    a = family.generate(candidate_rng(11, 3), "float32").realized
    b = family.generate(candidate_rng(11, 3), "float32").realized
    c = family.generate(candidate_rng(11, 4), "float32").realized
    assert a.digest() == b.digest()
    assert a.digest() != c.digest()


def test_realized_read_only():
    realized = pd(4).generate(candidate_rng(0, 0), "float32").realized
    with pytest.raises(ValueError):
        realized.storage[0, 0] = 1.0
    with pytest.raises(ValueError):
        pd(4).eigenvalues[0] = 5.0


def test_size_one():
    generated = pd(1, minimum=3.0, maximum=3.0).generate(candidate_rng(0, 0), "float32")
    assert generated.realized.storage.shape == (1, 1)
    assert generated.realized.to_float64()[0, 0] == 3.0


def test_explicit_spectrum_kept():
    family = pd(3, kind="explicit", values=(1.0, 4.0, 9.0))
    a = family.construct(family.sample(candidate_rng(0, 0)))
    assert np.allclose(np.linalg.eigvalsh(a), [1.0, 4.0, 9.0], rtol=0, atol=1e-13)


# bounded vector


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    ("lo", "hi"), [(-1.0, 1.0), (0.1, 0.3), (-0.3, -0.1), (1e-3, 1e-3 * (1 + 1e-2))]
)
def test_bounded_vector_stays_inside_bounds(dtype, lo, hi):
    family = BoundedVector(BoundedVectorSpec(4096, lo, hi))
    for index in range(3):
        values = family.generate(candidate_rng(9, index), dtype).realized.to_float64()
        assert values.min() >= lo
        assert values.max() <= hi


def test_naive_rounding_escapes_bounds():
    inside = 0.3 - 1e-12
    assert float(np.float32(inside)) > 0.3
    _low, high = representable_bounds(0.1, 0.3, "float32")
    assert float(np.float32(high)) <= 0.3


@pytest.mark.parametrize("dtype", DTYPES)
def test_representable_bounds_are_tight(dtype):
    fmt = get_format(dtype)
    low, high = representable_bounds(0.1, 0.3, dtype)
    assert 0.1 <= low <= high <= 0.3
    below = storage_to_float64(
        next_representable(round_to_format(np.array([low]), fmt), fmt, -1), fmt
    )
    above = storage_to_float64(
        next_representable(round_to_format(np.array([high]), fmt), fmt, 1), fmt
    )
    assert below[0] < 0.1
    assert above[0] > 0.3


def test_bounded_vector_empty_representable_interval():
    family = BoundedVector(BoundedVectorSpec(4, 0.1, 0.1))
    with pytest.raises(ConstructionFailed) as info:
        family.generate(candidate_rng(0, 0), "float32")
    assert info.value.status == "construction_failed"
    exact = BoundedVector(BoundedVectorSpec(4, 0.5, 0.5)).generate(candidate_rng(0, 0), "float16")
    assert np.all(exact.realized.to_float64() == 0.5)


def test_bounded_vector_spread():
    values = BoundedVector(BoundedVectorSpec(10000, -1.0, 1.0)).generate(
        candidate_rng(1, 0), "float64"
    )
    v = values.realized.to_float64()
    assert -0.05 < v.mean() < 0.05
    assert v.min() < -0.99 and v.max() > 0.99


# realize and factory


def test_realize_rejects_wrong_storage():
    with pytest.raises(TypeError):
        Realized(np.zeros(2, np.float32), "float16")
    with pytest.raises(TypeError):
        realize(np.zeros(2, np.float32), "float16")


def test_family_for():
    assert isinstance(
        family_for(PositiveDefiniteSpec(2, Spectrum("linear", 1.0, 2.0))), PositiveDefinite
    )
    assert isinstance(family_for(BoundedVectorSpec(2, 0.0, 1.0)), BoundedVector)
    with pytest.raises(TypeError):
        family_for(object())
