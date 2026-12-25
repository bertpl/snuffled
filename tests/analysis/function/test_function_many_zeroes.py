import math
from collections.abc import Callable
from functools import partial

import pytest

from snuffled._core.analysis.sampling import FunctionSampler
from snuffled._core.models import FunctionProperty
from snuffled._core.utils.rng_seed import RngSeed
from tests.analysis.helpers import new_function_analyser
from tests.helpers import noise_from_float

_DX = 1e-6


def _extract_many_zeroes(fun: Callable[[float], float], *, seed: int = 42, n_roots: int = 100) -> float:
    """Return the many zeroes score of `fun` on [-1, 1]."""
    function_sampler = FunctionSampler(
        n_roots=n_roots, fun=fun, x_min=-1.0, x_max=1.0, dx=_DX, rng_seed=RngSeed(seed), n_fun_samples=10_000
    )
    return new_function_analyser(function_sampler).extract_property(FunctionProperty.MANY_ZEROES)


# ==================================================================================================
#  Test functions      (for range [-1,1])
# ==================================================================================================
def f_linear(x: float) -> float:
    """Return a line with 1 root."""
    return x - 0.123456789


def f_noisy_linear(x: float) -> float:
    """Return a line with noise that adds sign changes within about 1e-12 of its root."""
    return (x - 0.123456789) + 1e-12 * noise_from_float(x)


def f_zero_on_stretch(x: float) -> float:
    """Return a function that is exactly 0 from its only root on."""
    return min(x - 0.123456789, 0.0)


def f_underflowing(x: float) -> float:
    """Return a function that underflows to exactly 0 around its only sign change."""
    if abs(x) < 0.01:
        return 0.0
    else:
        return x * math.exp(-1 / (x * x))


def f_sine(x: float, n_function_roots: int) -> float:
    """Return a sine with `n_function_roots` evenly spread roots."""
    return math.sin(1.0 + x * n_function_roots * 0.5 * math.pi)


def f_cluster(x: float, n_function_roots: int, width: float) -> float:
    """Return a function with `n_function_roots` roots, evenly spread within `width` around x = 0.1."""
    x_in_cluster = (x - 0.1) / width
    if abs(x_in_cluster) < 0.5:
        return math.sin(n_function_roots * math.pi * (x_in_cluster + 0.5) - 0.5 * math.pi)
    else:
        return math.copysign(1.0, x_in_cluster)


# ==================================================================================================
#  Tests
# ==================================================================================================
@pytest.mark.parametrize("fun", [lambda x: 1 + x * x, f_linear, f_noisy_linear, f_zero_on_stretch, f_underflowing])
def test_function_analyser_many_zeroes_at_most_1_root(fun: Callable[[float], float]):
    """The score is exactly 0 for a function with at most 1 sign change on the sample grid."""
    # --- act / assert -----------------
    assert _extract_many_zeroes(fun) == 0.0


@pytest.mark.parametrize("n_function_roots", [2, 3, 10, 100, 1000])
@pytest.mark.parametrize("n_roots", [10, 100])
def test_function_analyser_many_zeroes_evenly_spread_roots(n_function_roots: int, n_roots: int):
    """The score of n evenly spread roots is log(n) / log(width / dx), also if only some of them are analyzed."""
    # --- act --------------------------
    score = _extract_many_zeroes(partial(f_sine, n_function_roots=n_function_roots), n_roots=n_roots)

    # --- assert -----------------------
    assert score == pytest.approx(math.log(n_function_roots) / math.log(2.0 / _DX), abs=0.02)


@pytest.mark.parametrize("n_function_roots, width", [(11, 0.1), (101, 0.1), (1001, 0.1), (101, 0.03)])
def test_function_analyser_many_zeroes_clustered_roots(n_function_roots: int, width: float):
    """Roots that are clustered score higher than equally many roots that are evenly spread."""
    # --- act --------------------------
    score_of_cluster = _extract_many_zeroes(partial(f_cluster, n_function_roots=n_function_roots, width=width))
    score_of_evenly_spread_roots = _extract_many_zeroes(partial(f_sine, n_function_roots=n_function_roots))

    # --- assert -----------------------
    # max_score is the score of a function whose roots fill the whole interval, as close together as in the cluster
    max_score = math.log(n_function_roots * 2.0 / width) / math.log(2.0 / _DX)
    assert score_of_evenly_spread_roots + 0.05 < score_of_cluster < max_score


def test_function_analyser_many_zeroes_more_roots_than_grid_resolves():
    """The score keeps rising with the number of roots when the sample grid can no longer resolve them."""
    # --- act --------------------------
    scores = [
        _extract_many_zeroes(partial(f_sine, n_function_roots=n_function_roots))
        for n_function_roots in [10**3, 10**4, 10**5, 10**7]
    ]

    # --- assert -----------------------
    assert all(score_2 > score_1 + 0.1 for score_1, score_2 in zip(scores[:-1], scores[1:]))
    assert 0.9 < scores[-1] <= 1.0
