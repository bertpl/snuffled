import math
from collections.abc import Callable

import pytest

from snuffled import FunctionProperty, RootProperty, Snuffler
from snuffled._core.utils.constants import LARGEST_FLOAT


# ==================================================================================================
#  Test functions
# ==================================================================================================
def _f_cubic(x: float) -> float:
    """Return x**3 - 0.3, which has 1 root, at x = 0.3**(1/3)."""
    return x**3 - 0.3


def _f_nearly_flat(x: float) -> float:
    """Return 1 + 3e-15*x, which varies by only a few float spacings over [-1, 1]."""
    return 1 + 3e-15 * x


def _f_oscillating(x: float) -> float:
    """Return sin(20*x), which changes direction several times over [-1, 1]."""
    return math.sin(20 * x)


# ==================================================================================================
#  Differences between neighboring samples
# ==================================================================================================
@pytest.mark.parametrize(
    "fun, x_min, x_max, dx",
    [
        (lambda x: 2e-309 * x, -1.0, 1.0, 1e-14),  # the values are subnormal
        (lambda x: math.exp(-abs(x)), -1e5, 1.1e5, 1e-4),  # the slope in the tails is too small for a float
    ],
)
def test_extract_all_completes_for_tiny_values_or_slopes(
    fun: Callable[[float], float], x_min: float, x_max: float, dx: float
):
    """extract_all() returns finite values for functions whose values or slopes are tiny."""
    # --- arrange ----------------------
    snuffler = Snuffler(fun, x_min=x_min, x_max=x_max, dx=dx, seed=0)

    # --- act --------------------------
    props = snuffler.extract_all()

    # --- assert -----------------------
    assert all(math.isfinite(value) for value in props.as_array())


@pytest.mark.parametrize("k", [-900, -600, 600, 1023])
@pytest.mark.parametrize("fun", [_f_cubic, _f_nearly_flat, _f_oscillating])
def test_properties_unchanged_by_scaling(fun: Callable[[float], float], k: int):
    """Every property is the same for 2**k*f as for f, except for rounding errors."""
    # --- arrange ----------------------
    scale = 2.0**k

    # --- act --------------------------
    props = Snuffler(fun, x_min=-1.0, x_max=1.0, dx=1e-10, seed=0).extract_all()
    props_scaled = Snuffler(lambda x: scale * fun(x), x_min=-1.0, x_max=1.0, dx=1e-10, seed=0).extract_all()

    # --- assert -----------------------
    assert props_scaled.as_array() == pytest.approx(props.as_array(), abs=1e-12)


@pytest.mark.filterwarnings("error:overflow encountered in subtract:RuntimeWarning")
def test_differences_larger_than_the_largest_float():
    """A step from the most negative to the largest float is scored as a pure step, without an overflow warning."""

    # --- arrange ----------------------
    def step(x: float) -> float:
        return math.copysign(LARGEST_FLOAT, x - 0.3)

    # --- act --------------------------
    props = Snuffler(step, x_min=-1.0, x_max=1.0, dx=1e-9, seed=0).extract_all()

    # --- assert -----------------------
    assert props[FunctionProperty.DISCONTINUOUS] == pytest.approx(1.0)
    assert props[FunctionProperty.NON_MONOTONIC] == 0.0
    assert props[FunctionProperty.FLAT_INTERVALS] > 0.99


# ==================================================================================================
#  Samples around each root
# ==================================================================================================
def test_root_properties_of_subnormal_function_are_finite():
    """Every root property is finite for 2**-1040 * _f_oscillating, whose values near each root are subnormal."""
    # --- arrange ----------------------
    snuffler = Snuffler(lambda x: 2.0**-1040 * _f_oscillating(x), x_min=-1.0, x_max=1.0, dx=1e-14, seed=0)

    # --- act --------------------------
    props = snuffler.extract_all()

    # --- assert -----------------------
    assert all(math.isfinite(props[prop]) for prop in RootProperty)
