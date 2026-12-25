import math
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from snuffled._core.analysis import FunctionSampler
from snuffled._core.utils.constants import EPS, SMALLEST_NORMAL_FLOAT
from snuffled._core.utils.rng_seed import RngSeed


# ==================================================================================================
#  FunctionSampler - Basics
# ==================================================================================================
def test_function_sampler_f(test_fun_quad):
    # --- arrange ----------------------
    x_min, x_max = -2.0, 1.0
    sampler = FunctionSampler(
        test_fun_quad, x_min, x_max, dx=1e-9, rng_seed=RngSeed(42), n_fun_samples=1000, n_roots=100
    )

    # --- act / assert -----------------
    assert sampler.f(-1.0) == test_fun_quad(-1.0)
    assert sampler.f(-1.0) == test_fun_quad(-1.0)  # check if cached version also works
    assert sampler.f(0.8) == test_fun_quad(0.8)
    assert sampler.f(1.0) == test_fun_quad(1.0)


def test_function_sampler_f_out_of_range(test_fun_quad):
    # --- arrange ----------------------
    x_min, x_max = -2.0, 1.0
    sampler = FunctionSampler(
        test_fun_quad, x_min, x_max, dx=1e-9, rng_seed=RngSeed(42), n_fun_samples=1000, n_roots=100
    )

    # --- act / assert -----------------
    with pytest.raises(ValueError):
        _ = sampler.f(x_min - 1e-6)

    with pytest.raises(ValueError):
        _ = sampler.f(x_max + 1e-6)


@pytest.mark.parametrize(
    "x_values",
    [
        [],
        [0.123],
        [-0.1, 0.2345, 0.5234],
    ],
)
def test_function_sampler_f_list(test_fun_quad, x_values: list[float]):
    # --- arrange ----------------------
    sampler = FunctionSampler(
        test_fun_quad, x_min=-2.0, x_max=1.0, dx=1e-10, rng_seed=RngSeed(42), n_fun_samples=10, n_roots=100
    )
    expected_result = [test_fun_quad(x) for x in x_values]

    # --- act --------------------------
    result = sampler.f(x_values)

    # --- assert -----------------------
    assert isinstance(result, list)
    assert len(result) == len(x_values)
    assert np.array_equal(result, expected_result)


def test_function_sampler_f_list_out_of_range(test_fun_quad):
    # --- arrange ----------------------
    sampler = FunctionSampler(
        test_fun_quad, x_min=-2.0, x_max=1.0, dx=1e-10, rng_seed=RngSeed(42), n_fun_samples=10, n_roots=100
    )
    # --- act / assert -----------------
    with pytest.raises(ValueError):
        # out of bounds left
        _ = sampler.f([0.0, -0.5, 0.5, -2.345, 0.8])

    with pytest.raises(ValueError):
        # out of bounds right
        _ = sampler.f([0.0, -0.5, 0.5, 2.345, 0.8])


@pytest.mark.parametrize("dx", [1e-3, 1e-6, 1e-9, 1e-12])
def test_function_sampler_x_values(test_fun_quad, dx: float):
    # --- arrange ----------------------
    x_min, x_max = -2.0, 1.0
    n = 1000
    sampler = FunctionSampler(test_fun_quad, x_min, x_max, dx=dx, rng_seed=RngSeed(42), n_fun_samples=n, n_roots=100)
    sampler_2 = FunctionSampler(test_fun_quad, x_min, x_max, dx=dx, rng_seed=RngSeed(42), n_fun_samples=n, n_roots=100)

    # --- act --------------------------
    x_values = sampler.x_values
    x_values_2 = sampler.x_values
    x_values_3 = sampler_2.x_values  # a new sampler with the same seed draws the same grid

    # --- assert -----------------------
    assert np.array_equal(x_values, x_values_2)
    assert np.array_equal(x_values, x_values_3)
    assert len(x_values) == n
    assert np.allclose(x_values[0], x_min)
    assert np.allclose(x_values[-1], x_max)
    assert np.all(np.diff(x_values) > 0)  # values are sorted & strictly different


@pytest.mark.parametrize("warmup_cache", [False, True])
def test_function_sampler_fx_values(test_fun_quad, warmup_cache: bool):
    # --- arrange ----------------------
    x_min, x_max = -2.0, 1.0
    n = 1000
    dx = 1e-6
    sampler = FunctionSampler(test_fun_quad, x_min, x_max, dx=dx, rng_seed=RngSeed(42), n_fun_samples=n, n_roots=100)

    if warmup_cache:
        _ = sampler.f(x_min)
        _ = sampler.f(0.123456)

    # --- act --------------------------
    x_values = sampler.x_values
    fx_values = sampler.fx_values

    # --- assert -----------------------
    for x, fx in zip(x_values, fx_values):
        assert np.isclose(test_fun_quad(x), fx), (
            f"Function value mismatch at x={x}: expected {test_fun_quad(x)}, got {fx}"
        )


@pytest.mark.parametrize(
    "x_before, x_after",
    [
        ([], []),
        ([0.12345], []),
        ([], [0.12345]),
        ([0.12345], [0.12345]),
        ([1.0], []),
        ([], [1.0]),
        ([-2.0, -1.25437], [0.3579, 1.0]),
    ],
)
def test_function_sampler_function_cache(test_fun_quad, x_before: list[float], x_after: list[float]):
    """Check that .function_cache() holds every (x, f(x)) pair from .fx_values and from the .f(.) calls around it."""

    # --- arrange ----------------------
    sampler = FunctionSampler(
        test_fun_quad, x_min=-2.0, x_max=1.0, dx=1e-10, rng_seed=RngSeed(42), n_fun_samples=10, n_roots=100
    )

    # --- act --------------------------
    # fetch data before reading x_values, fx_values
    x_fx_before = [(x, sampler.f(x)) for x in x_before]

    x_values = sampler.x_values
    fx_values = sampler.fx_values

    # fetch data after reading x_values, fx_values
    x_fx_after = [(x, sampler.f(x)) for x in x_after]

    # get cache contents
    cache_contents = sampler.function_cache()

    # --- assert -----------------------
    assert set(cache_contents) == {(x, test_fun_quad(x)) for x in x_before + list(x_values) + x_after}
    assert set(cache_contents) == {(x, fx) for x, fx in zip(x_values, fx_values)} | set(x_fx_before) | set(x_fx_after)


# ==================================================================================================
#  FunctionSampler - Rounding errors
# ==================================================================================================
def test_function_sampler_fx_rounding_tolerances():
    """A tolerance is 10 * EPS * |f(x)|, and at least 10 * EPS * SMALLEST_NORMAL_FLOAT."""
    # --- arrange ----------------------
    sampler = FunctionSampler(lambda x: x, -2.0, 1.0, dx=1e-6, rng_seed=RngSeed(42), n_fun_samples=1000, n_roots=100)
    sampler.fx_values = np.array([-2.0, 0.0, 1e-310, 3.0])

    # --- act --------------------------
    tolerances = sampler.fx_rounding_tolerances

    # --- assert -----------------------
    min_tolerance = 10 * EPS * SMALLEST_NORMAL_FLOAT
    assert tolerances.tolist() == [20 * EPS, min_tolerance, min_tolerance, 30 * EPS]


@pytest.mark.parametrize("scale", [1.0, -1.0, 2.0**900, 2.0**-900])
def test_function_sampler_is_fx_indistinguishable_from_next(scale: float):
    """Consecutive values can't be told apart if they differ by no more than the sum of their tolerances."""
    # --- arrange ----------------------
    sampler = FunctionSampler(lambda x: x, -2.0, 1.0, dx=1e-6, rng_seed=RngSeed(42), n_fun_samples=1000, n_roots=100)
    sampler.fx_values = scale * np.array([1.0, 1.0, 1.0 + 19 * EPS, 1.0 + 60 * EPS, 0.0, 0.0])

    # --- act --------------------------
    is_indistinguishable = sampler.is_fx_indistinguishable_from_next

    # --- assert -----------------------
    assert is_indistinguishable.tolist() == [True, True, False, False, True]


# ==================================================================================================
#  FunctionSampler - Roots
# ==================================================================================================
def f_roots_linear(x: float) -> float:
    return x - 0.1


def f_roots_step(x: float) -> float:
    if x >= 0.1232465789:
        return 1.0
    else:
        return -1.0


def f_roots_sine(x: float, c: float) -> float:
    return math.sin(c * x)


def f_near_underflow(x: float) -> float:
    # function that does _not_ suffer from underflow itself, but _will_ cause underflow when computing f(x)*f(y)
    # for x & y inside [-1, 1]
    return (1e-200) * (x - 0.1)


@pytest.mark.parametrize("n_roots", [10, 100])
@pytest.mark.parametrize(
    "fun",
    [
        f_roots_linear,
        f_roots_step,
        partial(f_roots_sine, c=1.0),
        partial(f_roots_sine, c=10.0),
        partial(f_roots_sine, c=1e3),
        f_near_underflow,
    ],
)
def test_function_sampler_roots(fun: Callable[[float], float], n_roots: int):
    # --- arrange ----------------------
    sampler = FunctionSampler(
        fun, x_min=-1, x_max=1, dx=1e-10, rng_seed=RngSeed(42), n_fun_samples=1000, n_roots=n_roots
    )
    candidate_root_intervals = sampler.candidate_root_intervals

    # --- act --------------------------
    roots = sampler.roots

    # --- assert -----------------------
    assert len(roots) == min(n_roots, len(candidate_root_intervals))
    for root in roots:
        fx_min, fx_max = fun(root.x_min), fun(root.x_max)
        assert fx_min == root.fx_min
        assert fx_max == root.fx_max
        assert -1.0 <= root.x_min <= root.x_max <= 1.0
        assert root.x_max - root.x_min < (4 * EPS)  # all roots are expected to be sharp
        assert np.sign(fx_min) * np.sign(fx_max) == -1


@pytest.mark.parametrize("is_sampled_before_search", [False, True])
def test_function_sampler_grid_and_root_search_samples(is_sampled_before_search: bool):
    """The samples are those of the grid and the root search, without samples taken before or after the search."""
    # --- arrange ----------------------
    sampler, reference_sampler = [
        FunctionSampler(
            f_roots_linear, x_min=-1, x_max=1, dx=1e-10, rng_seed=RngSeed(42), n_fun_samples=1000, n_roots=100
        )
        for _ in range(2)
    ]
    _ = reference_sampler.roots
    samples_by_end_of_root_search = reference_sampler.function_cache()

    # --- act --------------------------
    if is_sampled_before_search:
        _ = sampler.f(0.123456)
    _ = sampler.roots
    _ = sampler.f(0.654321)
    samples = sampler.grid_and_root_search_samples

    # --- assert -----------------------
    assert samples == samples_by_end_of_root_search
    assert set(samples) > set(zip(sampler.x_values, sampler.fx_values))


# ==================================================================================================
#  FunctionSampler - Distances to other sign changes
# ==================================================================================================
@pytest.mark.parametrize(
    "root_positions, expected_distances",
    [
        ([0.1], [(math.inf, math.inf)]),
        ([-0.4, 0.2, 0.6], [(math.inf, 0.6), (0.6, 0.4), (0.4, math.inf)]),
        ([0.2, 0.2 + 1e-7], [(math.inf, 1e-7), (1e-7, math.inf)]),  # these 2 roots are very close together
    ],
)
def test_function_sampler_compute_nearest_sign_change_distances(
    root_positions: list[float], expected_distances: list[tuple[float, float]]
):
    """The distances run from a root to the next root on each side, and are inf if there is none."""
    # --- arrange ----------------------
    sampler = FunctionSampler(
        lambda x: math.prod(x - r for r in root_positions),
        x_min=-1.0,
        x_max=1.0,
        dx=1e-10,
        rng_seed=RngSeed(42),
        n_fun_samples=1000,
        n_roots=100,
    )
    # add a sample between the 2 close roots, because the grid would miss these roots
    sampler.x_values = np.unique([*sampler.x_values, *[r + 5e-8 for r in root_positions]])

    # --- act --------------------------
    distances = [sampler.compute_nearest_sign_change_distances(root) for root in sampler.roots]

    # --- assert -----------------------
    assert np.array(distances) == pytest.approx(np.array(expected_distances), abs=1e-12)


def test_function_sampler_compute_nearest_sign_change_distances_uses_all_sign_changes():
    """The distances also take into account a sign change where `roots` did not search for a root."""
    # --- arrange ----------------------
    # there are 32 roots, 1/16 apart, of which only 10 are analyzed
    sampler = FunctionSampler(
        lambda x: math.sin(16 * math.pi * (x - 0.01)),
        x_min=-1.0,
        x_max=1.0,
        dx=1e-10,
        rng_seed=RngSeed(42),
        n_fun_samples=5000,
        n_roots=10,
    )
    inner_roots = [root for root in sampler.roots if abs(root.x) < 0.9]

    # --- act --------------------------
    distances = [sampler.compute_nearest_sign_change_distances(root) for root in inner_roots]

    # --- assert -----------------------
    assert len(sampler.candidate_root_intervals) > len(sampler.roots) == 10
    assert np.array(distances) == pytest.approx(np.full((len(inner_roots), 2), 1 / 16), abs=1e-2)
