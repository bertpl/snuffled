import math
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from snuffled._core.models import FunctionProperty
from tests.analysis.helpers import compute_function_score
from tests.helpers import is_sorted_with_tolerance, noise_from_float

_compute_score = partial(compute_function_score, prop=FunctionProperty.FLAT_INTERVALS)


# ==================================================================================================
#  Test functions     (for x-range [-1,1])
# ==================================================================================================
def f_step(x: float) -> float:
    """Return a step from -0.5 to 0.5."""
    return math.copysign(0.5, x - 0.1)


def f_step_with_rounding_errors(x: float) -> float:
    """Return a step between 2 plateaus that vary only by rounding errors."""
    return f_step(x) * (math.sin(1000 * x) ** 2 + math.cos(1000 * x) ** 2)


def f_constant_far_from_root(x: float, *, distance: float) -> float:
    """Return a function that is a line within `distance` of its root at x = 0.1, and constant farther away."""
    return max(-distance, min(distance, x - 0.1))


def f_mostly_zero(x: float) -> float:
    """Return a function that is 0 outside a very narrow range."""
    if x > 0.995:
        return 1e6 + x
    else:
        return 0.0


# ==================================================================================================
#  Functions with a known answer
# ==================================================================================================
@pytest.mark.parametrize("dx", [1e-14, 1e-9, 1e-4])
@pytest.mark.parametrize(
    "fun, expected_score",
    [
        # f changes everywhere
        (lambda x: x - 0.1, 0.0),
        (lambda x: 10 ** (15 * x), 0.0),  # the values at the 2 ends can be told apart, even where f is nearly 0
        (lambda x: math.sinh(80 * x), 0.0),  # most values are nearly 0 compared to the largest one
        (lambda x: 2e-309 * x, 0.0),  # all values are subnormal
        # f is constant, or a pure step from a negative to a positive value; rounding errors don't change the score
        (lambda x: 0.0, 1.0),
        (lambda x: 3.0, 1.0),
        (lambda x: math.sin(1000 * x) ** 2 + math.cos(1000 * x) ** 2, 1.0),
        (lambda x: 5e-324 * round(4 * x), 1.0),  # the values differ by less than the tolerance for rounding errors
        (f_step, 1.0),
        (f_step_with_rounding_errors, 1.0),
    ],
)
def test_function_analyser_flat_intervals_is_zero_or_one(
    fun: Callable[[float], float], expected_score: float, dx: float
):
    """The score is 0 if f changes everywhere, and 1 if f is constant or a pure step from below 0 to above 0."""
    # --- act / assert -----------------
    assert _compute_score(fun, dx=dx) == expected_score


@pytest.mark.parametrize(
    "fun, expected_score",
    [
        (partial(f_constant_far_from_root, distance=0.5), 0.47),
        (partial(f_constant_far_from_root, distance=0.1), 0.89),
        (partial(f_constant_far_from_root, distance=0.01), 0.99),
        (lambda x: math.exp(100 * (x - 0.1)) - 1, 0.37),
        # constant between its jumps, but f differs at the 2 ends of most parts that contain a jump
        (lambda x: math.floor(100 * x) + 0.5, 0.48),
        (f_mostly_zero, 0.99),
    ],
)
def test_function_analyser_flat_intervals_known_answers(fun: Callable[[float], float], expected_score: float):
    """The score matches its known value for functions that are partly constant."""
    # --- act / assert -----------------
    assert _compute_score(fun) == pytest.approx(expected_score, abs=0.03)


# ==================================================================================================
#  Trends
# ==================================================================================================
def test_function_analyser_flat_intervals_rises_with_width_of_constant_part():
    """The score rises gradually from about 0 to about 1 as the constant part gets wider."""

    # --- arrange ----------------------
    def f_constant_up_to(x: float, *, x0: float) -> float:
        """Return a function that is constant up to x0, and a line from there on."""
        return max(0.0, x - x0) - 0.5

    # --- act --------------------------
    scores = [_compute_score(partial(f_constant_up_to, x0=x0)) for x0 in np.linspace(-0.95, 0.95, 50)]

    # --- assert -----------------------
    assert is_sorted_with_tolerance(scores, abs_tol=1e-3)
    assert 0.0 < min(scores) < 0.1
    assert 0.8 < max(scores) < 1.0
    assert max(np.diff(scores)) < 0.05


def test_function_analyser_flat_intervals_falls_with_noise():
    """The score falls gradually to 0 as increasing noise makes more end values differ by more than rounding errors."""

    # --- arrange ----------------------
    def f_noisy_exp(x: float, *, noise_size: float) -> float:
        """Return the sum of noise and an exponential that equals -1 up to rounding errors on a part of the interval."""
        return 10 ** (50 * (x - 0.1)) - 1.0 + noise_size * noise_from_float(x)

    # --- act --------------------------
    scores = [_compute_score(partial(f_noisy_exp, noise_size=10.0**e)) for e in np.linspace(-20, -10, 40)]

    # --- assert -----------------------
    assert is_sorted_with_tolerance(scores[::-1], abs_tol=1e-3)
    assert min(scores) < 1e-2
    assert max(scores) > 0.3
    assert max(np.abs(np.diff(scores))) < 0.2


# ==================================================================================================
#  Invariances
# ==================================================================================================
# negating f(x), or multiplying it by a power of 2, adds no rounding errors to f(x)
@pytest.mark.parametrize("scale", [-1.0, 2.0**-900, 2.0**900])
def test_function_analyser_flat_intervals_unchanged_by_scaling(scale: float):
    """The score is the same if f is negated, or multiplied by a power of 2."""
    # --- act --------------------------
    score = _compute_score(partial(f_constant_far_from_root, distance=0.3))
    score_of_scaled_f = _compute_score(lambda x: scale * f_constant_far_from_root(x, distance=0.3))

    # --- assert -----------------------
    assert score_of_scaled_f == score
