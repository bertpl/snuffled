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


def _extract_nonlinear(function_sampler: FunctionSampler) -> float:
    """Return the nonlinearity score of the function that `function_sampler` samples."""
    return FunctionAnalyser(function_sampler).extract_property(FunctionProperty.NONLINEAR)


# ==================================================================================================
#  Test functions     (for x-range [-1,1])
# ==================================================================================================
def f_step(x: float) -> float:
    """Return a step from -1 to 1 at x = 0."""
    if x < 0:
        return -1.0
    else:
        return 1.0


def f_unequal_step(x: float) -> float:
    """Return a step from -1 to 1000 at x = 0."""
    if x < 0:
        return -1.0
    else:
        return 1000.0


def f_exp(x: float) -> float:
    """Return exp(20*x) - 0.5, whose |f| is much larger on the right of its root than on the left."""
    return math.exp(20 * x) - 0.5


# ==================================================================================================
#  Tests - Known answers
# ==================================================================================================
@pytest.mark.parametrize(
    "fun, expected_score",
    [
        (lambda x: x, 0.0),
        (lambda x: 7 * (x - 0.3), 0.0),
        (lambda x: 0.01 * (x + 0.999), 0.0),
        (f_step, 0.0),  # |f| is the same at both ends of every bracket
        (f_unequal_step, 0.345),
        (lambda x: 1 + x * x, 0.0),  # no roots
        (lambda x: 0.0, 0.0),  # no roots, because f never changes sign
    ],
)
def test_function_analyser_nonlinear(fun: Callable[[float], float], expected_score: float):
    """The score is 0 for a line and for equal |f| on both sides, and positive if |f| differs between the sides."""
    # --- act --------------------------
    score = _extract_nonlinear(_new_function_sampler(fun))

    # --- assert -----------------------
    assert score == pytest.approx(expected_score, abs=0.005)


def test_function_analyser_nonlinear_rises_gradually():
    """The score of exp(k*x) - 1 rises from almost 0 to almost 1 as k grows, without a sudden jump."""
    # --- act --------------------------
    scores = [
        _extract_nonlinear(_new_function_sampler(lambda x, k=k: math.exp(k * x) - 1)) for k in [1, 3, 10, 30, 100, 300]
    ]

    # --- assert -----------------------
    assert scores == pytest.approx([0.04, 0.12, 0.35, 0.60, 0.81, 0.91], abs=0.01)


# ==================================================================================================
#  Tests - Samples at which f is 0
# ==================================================================================================
@pytest.mark.parametrize(
    "fun, min_score, max_score",
    [
        (lambda x: (x * x - 1) * x, 0.0, 0.0),  # f is 0 at both interval ends, so no bracket is left
        (lambda x: (x + 1) * (math.exp(20 * x) - 1), 0.2, 0.8),  # f is 0 at 1 end, so half of the brackets are left
        (lambda x: 0.0 if 0.1 < x < 0.9 else math.exp(20 * x) - 1, 0.2, 0.8),
    ],
)
def test_function_analyser_nonlinear_skips_zeros(fun: Callable[[float], float], min_score: float, max_score: float):
    """The score skips interval ends and samples at which f is exactly 0, and uses the others."""
    # --- act --------------------------
    score = _extract_nonlinear(_new_function_sampler(fun))

    # --- assert -----------------------
    assert min_score <= score <= max_score


# ==================================================================================================
#  Tests - Invariances
# ==================================================================================================
@pytest.mark.parametrize("scale", [-1.0, 2.0**-200, 2.0**200])
def test_function_analyser_nonlinear_unchanged_by_scaling(scale: float):
    """The score is the same if f is negated, or multiplied by a power of 2."""
    # --- act --------------------------
    score = _extract_nonlinear(_new_function_sampler(f_exp))
    scaled_score = _extract_nonlinear(_new_function_sampler(lambda x: scale * f_exp(x)))

    # --- assert -----------------------
    assert scaled_score == pytest.approx(score, rel=1e-12)


def test_function_analyser_nonlinear_unchanged_by_mirroring():
    """The score is the same if x is mirrored."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(f_exp)
    mirrored_function_sampler = _new_function_sampler(lambda x: f_exp(-x))
    # sample both functions at the same places
    mirrored_function_sampler.x_values = np.flip(-function_sampler.x_values).copy()

    # --- act --------------------------
    score = _extract_nonlinear(function_sampler)
    mirrored_score = _extract_nonlinear(mirrored_function_sampler)

    # --- assert -----------------------
    assert mirrored_score == pytest.approx(score, rel=1e-9)
