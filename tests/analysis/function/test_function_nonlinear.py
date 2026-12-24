import math
from collections.abc import Callable

import numpy as np
import pytest

from snuffled._core.analysis import FunctionSampler
from snuffled._core.analysis.function import FunctionAnalyser
from snuffled._core.models import FunctionProperty
from snuffled._core.utils.rng_seed import RngSeed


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


def f_exp_with_zeros(x: float) -> float:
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
        # |f| differs by log2(1000), about 10 factors of 2, of which a line explains 1.4 on average; 8.5/(8.5+16) = 0.35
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
    ],
)
def test_function_analyser_nonlinear(fun: Callable[[float], float], expected_score: float):
    """The score is 0 for a line, a step from -1 to 1 and a function without roots, and rises with the nonlinearity."""
    # --- act --------------------------
    score = FunctionAnalyser(_new_function_sampler(fun)).extract_property(FunctionProperty.NONLINEAR)

    # --- assert -----------------------
    assert score == pytest.approx(expected_score, abs=0.01)


# ==================================================================================================
#  Tests - Samples at which f is 0
# ==================================================================================================
@pytest.mark.parametrize(
    "fun, min_score, max_score",
    [
        (lambda x: (x * x - 1) * x, 0.0, 0.0),  # f is 0 at both interval ends, so no bracket is left
        (lambda x: (x + 1) * (math.exp(20 * x) - 1), 0.2, 0.8),  # f is 0 at 1 end, so half of the brackets are left
        (f_exp_with_zeros, 0.2, 0.8),
    ],
)
def test_function_analyser_nonlinear_skips_zeros(fun: Callable[[float], float], min_score: float, max_score: float):
    """The score skips interval ends and samples at which f is exactly 0, and uses the others."""
    # --- act --------------------------
    score = FunctionAnalyser(_new_function_sampler(fun)).extract_property(FunctionProperty.NONLINEAR)

    # --- assert -----------------------
    assert min_score <= score <= max_score


# ==================================================================================================
#  Tests - Invariances
# ==================================================================================================
@pytest.mark.parametrize("scale", [-1.0, 2.0**-200, 2.0**200])
def test_function_analyser_nonlinear_unchanged_by_scaling(scale: float):
    """The score is the same if f is negated, or multiplied by a power of 2."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(f_exp)
    scaled_function_sampler = _new_function_sampler(lambda x: scale * f_exp(x))

    # --- act --------------------------
    score = FunctionAnalyser(function_sampler).extract_property(FunctionProperty.NONLINEAR)
    score_of_scaled_f = FunctionAnalyser(scaled_function_sampler).extract_property(FunctionProperty.NONLINEAR)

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
    score = FunctionAnalyser(function_sampler).extract_property(FunctionProperty.NONLINEAR)
    score_of_mirrored_f = FunctionAnalyser(mirrored_function_sampler).extract_property(FunctionProperty.NONLINEAR)

    # --- assert -----------------------
    assert score_of_mirrored_f == pytest.approx(score, rel=1e-9)
