import math
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from snuffled._core.models import FunctionProperty
from tests.analysis.helpers import compute_function_score
from tests.helpers import noise_from_float

_compute_score = partial(compute_function_score, prop=FunctionProperty.MANY_ZEROES)


# ==================================================================================================
#  Test functions      (for range [-1,1])
# ==================================================================================================
def f_zero_on_stretch(x: float) -> float:
    """Return a function that is exactly 0 from its only root on."""
    return min(x - 0.123456789, 0.0)


def f_underflowing(x: float) -> float:
    """Return a function that underflows to exactly 0 around its only sign change."""
    if abs(x) < 0.01:
        return 0.0
    else:
        return x * math.exp(-1 / (x * x))


def f_sine(x: float, *, n_function_roots: int) -> float:
    """Return a sine with `n_function_roots` evenly spread roots."""
    return math.sin(1.0 + x * n_function_roots * 0.5 * math.pi)


def f_cluster(x: float, *, n_function_roots: int, width: float) -> float:
    """Return a line with waves that give it about `n_function_roots` roots, all within `width` around x = 0.1."""
    return (x - 0.1) + 0.5 * width * math.sin(n_function_roots * math.pi * (x - 0.1) / width)


# ==================================================================================================
#  Functions with a known answer
# ==================================================================================================
# the coarsest dx only allows 100 samples
@pytest.mark.parametrize("dx, n_fun_samples", [(1e-14, 10_000), (1e-9, 10_000), (1e-4, 10_000), (1e-2, 100)])
@pytest.mark.parametrize(
    "fun",
    [
        # f never changes sign
        lambda x: 0.0,
        lambda x: 1 + x * x,
        # f has 1 root, at different places
        lambda x: x + 0.99,
        lambda x: x,
        lambda x: x - 0.3,
        # f has a jump or a pole, or is exactly 0 on a stretch
        lambda x: math.copysign(1.0, x - 0.1),
        lambda x: 1 / (x - 0.123456789),
        f_zero_on_stretch,
        f_underflowing,
    ],
)
def test_function_analyser_many_zeroes_is_zero(fun: Callable[[float], float], dx: float, n_fun_samples: int):
    """The score is exactly 0 for a function with at most 1 sign change, wherever that is, also at a coarse `dx`."""
    # --- act / assert -----------------
    assert _compute_score(fun, dx=dx, n_fun_samples=n_fun_samples) == 0.0


@pytest.mark.parametrize(
    "fun, expected_score",
    [
        (partial(f_sine, n_function_roots=11), 0.20),
        (partial(f_sine, n_function_roots=101), 0.46),
        (partial(f_sine, n_function_roots=1001), 0.77),
        (partial(f_sine, n_function_roots=10_001), 0.98),
        (noise_from_float, 0.98),
        # f has 1 sign on most of the interval
        (lambda x: math.sin(1e4 * x) + 0.9, 0.29),
    ],
)
def test_function_analyser_many_zeroes_known_answers(fun: Callable[[float], float], expected_score: float):
    """The score matches its known value, also for random signs and if f has the same sign on most of the interval."""
    # --- act / assert -----------------
    assert _compute_score(fun) == pytest.approx(expected_score, abs=0.05)


# ==================================================================================================
#  Trends
# ==================================================================================================
def test_function_analyser_many_zeroes_rises_with_number_of_roots():
    """The score rises gradually with the number of evenly spread roots."""
    # --- act --------------------------
    scores = [_compute_score(partial(f_sine, n_function_roots=n)) for n in [3, 10, 30, 100, 300, 1000, 3000]]

    # --- assert -----------------------
    assert 0.0 <= scores[0] < 0.1
    assert np.all(np.diff(scores) > 0.02)
    assert np.all(np.diff(scores) < 0.25)


def test_function_analyser_many_zeroes_falls_as_roots_cluster():
    """The score falls to about 0 as the same number of roots gets concentrated in a smaller part of the interval."""
    # --- act --------------------------
    scores = [_compute_score(partial(f_cluster, n_function_roots=101, width=width)) for width in [1.2, 0.4, 0.05]]

    # --- assert -----------------------
    assert scores[0] > 0.2
    assert scores[0] > scores[1] + 0.05 > scores[2] + 0.1
    assert scores[2] < 0.02


# ==================================================================================================
#  Invariances
# ==================================================================================================
# negating f(x), or multiplying it by a power of 2, adds no rounding errors to f(x)
@pytest.mark.parametrize("scale", [-1.0, 2.0**-900, 2.0**900])
def test_function_analyser_many_zeroes_unchanged_by_scaling(scale: float):
    """The score is the same if f is negated, or multiplied by a power of 2."""
    # --- act --------------------------
    score = _compute_score(partial(f_sine, n_function_roots=30))
    score_of_scaled_f = _compute_score(lambda x: scale * f_sine(x, n_function_roots=30))

    # --- assert -----------------------
    assert score_of_scaled_f == score
