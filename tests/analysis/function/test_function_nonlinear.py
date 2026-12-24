import math
from collections.abc import Callable

import numpy as np
import pytest

from snuffled._core.analysis import FunctionSampler
from snuffled._core.models import FunctionProperty
from snuffled._core.utils.rng_seed import RngSeed
from tests.analysis.helpers import new_function_analyser


def _new_function_sampler(fun: Callable[[float], float]) -> FunctionSampler:
    """Return a function sampler of `fun` on [-1, 1]."""
    return FunctionSampler(
        n_roots=100, fun=fun, x_min=-1.0, x_max=1.0, dx=1e-9, rng_seed=RngSeed(42), n_fun_samples=10_000
    )


# ==================================================================================================
#  Test functions     (for x-range [-1,1])
# ==================================================================================================
def f_exp(x: float) -> float:
    """Return exp(20*x) - 0.5, whose |f| is much larger on the right of its root than on the left."""
    return math.exp(20 * x) - 0.5


def f_exp_with_zero_region(x: float) -> float:
    """Return exp(20*x) - 1, but 0 for x between 0.1 and 0.9."""
    if 0.1 < x < 0.9:
        return 0.0
    else:
        return math.exp(20 * x) - 1


# ==================================================================================================
#  Tests - Known answers
# ==================================================================================================
@pytest.mark.parametrize(
    "fun, expected_score",
    [
        (lambda x: x, 0.0),
        (lambda x: 7 * (x - 0.3), 0.0),
        (lambda x: 0.01 * (x + 0.999), 0.0),
        (lambda x: -1.0 if x < 0 else 1.0, 0.0),  # |f| is the same at both ends of every bracket
        # log2(|f|) differs by log2(1000) = 9.97 between the 2 ends of every bracket, and by 1.44 on average for a line.
        # The excess is about 8.53, and the score is about excess / (excess + _EXCESS_LOG2_RATIO_AT_HALF_STRENGTH).
        (lambda x: -1.0 if x < 0 else 1000.0, 0.345),
        (lambda x: 1 + x * x, 0.0),  # f has no roots
        (lambda x: 0.0, 0.0),  # f has no roots, because it never changes sign
        # the score rises gradually as f gets more strongly nonlinear
        (lambda x: math.exp(x) - 1, 0.04),
        (lambda x: math.exp(3 * x) - 1, 0.13),
        (lambda x: math.exp(10 * x) - 1, 0.35),
        (lambda x: math.exp(30 * x) - 1, 0.60),
        (lambda x: math.exp(100 * x) - 1, 0.81),
        (lambda x: math.exp(300 * x) - 1, 0.92),
        # brackets with an end at which f is exactly 0 are skipped
        (lambda x: (x * x - 1) * x, 0.0),  # f is 0 at both interval ends, so no bracket is left
        (lambda x: (x + 1) * (math.exp(20 * x) - 1), 0.65),  # f is 0 at 1 end, so half of the brackets are left
        (f_exp_with_zero_region, 0.58),
    ],
)
def test_function_analyser_nonlinear(fun: Callable[[float], float], expected_score: float):
    """The score matches its known value, also if f is exactly 0 at some samples or interval ends."""
    # --- act --------------------------
    score = new_function_analyser(_new_function_sampler(fun)).extract_property(FunctionProperty.NONLINEAR)

    # --- assert -----------------------
    assert score == pytest.approx(expected_score, abs=0.01)


# ==================================================================================================
#  Tests - Invariances
# ==================================================================================================
# the factors are powers of 2, because multiplying by them adds no rounding errors to f(x)
@pytest.mark.parametrize("scale", [-1.0, 2.0**-200, 2.0**200])
def test_function_analyser_nonlinear_unchanged_by_scaling(scale: float):
    """The score is the same if f is negated, or multiplied by a power of 2."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(f_exp)
    scaled_function_sampler = _new_function_sampler(lambda x: scale * f_exp(x))

    # --- act --------------------------
    score = new_function_analyser(function_sampler).extract_property(FunctionProperty.NONLINEAR)
    score_of_scaled_f = new_function_analyser(scaled_function_sampler).extract_property(FunctionProperty.NONLINEAR)

    # --- assert -----------------------
    assert score_of_scaled_f == pytest.approx(score, rel=1e-12)


def test_function_analyser_nonlinear_unchanged_by_mirroring():
    """The score is the same if x is mirrored."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(f_exp)
    mirrored_function_sampler = _new_function_sampler(lambda x: f_exp(-x))
    # sample both functions at the same places
    mirrored_function_sampler.x_values = np.flip(-function_sampler.x_values).copy()

    # --- act --------------------------
    score = new_function_analyser(function_sampler).extract_property(FunctionProperty.NONLINEAR)
    score_of_mirrored_f = new_function_analyser(mirrored_function_sampler).extract_property(FunctionProperty.NONLINEAR)

    # --- assert -----------------------
    assert score_of_mirrored_f == pytest.approx(score, rel=1e-9)
