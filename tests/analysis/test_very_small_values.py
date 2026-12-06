import math
from collections.abc import Callable

import pytest

from snuffled import FunctionProperty, RootProperty, Snuffler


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
#  Smooth sign of the differences between samples
# ==================================================================================================
def test_extract_all_subnormal_line_completes():
    """extract_all() returns finite values for the linear function 2e-309*x, whose values on [-1, 1] are subnormal."""
    # --- arrange ----------------------
    snuffler = Snuffler(lambda x: 2e-309 * x, x_min=-1.0, x_max=1.0, dx=1e-14, seed=0)

    # --- act --------------------------
    props = snuffler.extract_all()

    # --- assert -----------------------
    assert all(math.isfinite(value) for value in props.as_array())


@pytest.mark.parametrize("k", [600, 900])
@pytest.mark.parametrize("fun", [_f_cubic, _f_nearly_flat, _f_oscillating])
@pytest.mark.parametrize("prop", [FunctionProperty.NON_MONOTONIC, FunctionProperty.FLAT_INTERVALS])
def test_function_properties_unchanged_by_scaling_down(prop: FunctionProperty, fun: Callable[[float], float], k: int):
    """A property computed from the smooth sign of the differences between samples is the same for 2**-k*f as for f."""
    # --- arrange ----------------------
    scale = 2.0**-k

    # --- act --------------------------
    value = Snuffler(fun, x_min=-1.0, x_max=1.0, dx=1e-10, seed=0).extract(prop)
    value_scaled = Snuffler(lambda x: scale * fun(x), x_min=-1.0, x_max=1.0, dx=1e-10, seed=0).extract(prop)

    # --- assert -----------------------
    assert value_scaled == value


# ==================================================================================================
#  Curve fit around each root
# ==================================================================================================
@pytest.mark.parametrize("prop", list(RootProperty))
def test_root_properties_of_subnormal_function_are_finite(prop: RootProperty):
    """Every root property is finite for 2**-1040*sin(20*x), a function whose values near each root are subnormal."""
    # --- arrange ----------------------
    snuffler = Snuffler(lambda x: 2.0**-1040 * _f_oscillating(x), x_min=-1.0, x_max=1.0, dx=1e-14, seed=0)

    # --- act --------------------------
    value = snuffler.extract(prop)

    # --- assert -----------------------
    assert math.isfinite(value)
