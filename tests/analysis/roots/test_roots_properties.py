import math
from collections.abc import Callable

import numpy as np
import pytest

from snuffled._core.analysis import FunctionSampler
from snuffled._core.models import RootProperty, SnuffledRootProperties
from snuffled._core.utils.rng_seed import RngSeed
from tests.analysis.helpers import new_roots_analyser


# ==================================================================================================
#  Test functions, each with a root at 0
# ==================================================================================================
def _power(p: float) -> Callable[[float], float]:
    """Return the function sign(x) * |x|**p, with the value 0 at x = 0 even for a negative p."""

    def fun(x: float) -> float:
        """Return sign(x) * |x|**p, or 0 at x = 0."""
        if x == 0.0:
            return 0.0
        else:
            return math.copysign(abs(x) ** p, x)

    return fun


def _log_periodic_wave(x: float) -> float:
    """Return a line multiplied by a wave that repeats each time that x grows by a factor 10."""
    if x == 0.0:
        return 0.0
    else:
        return x * (1 + 0.5 * math.sin(2 * math.pi * math.log10(abs(x))))


# ==================================================================================================
#  Helpers
# ==================================================================================================
def _extract_root_props(
    fun: Callable[[float], float], *, seed: int = 0, dx: float = 1e-9, x_min: float = -1.0, x_max: float = 1.0
) -> SnuffledRootProperties:
    """Return the root properties of `fun` on [x_min, x_max]."""
    sampler = FunctionSampler(
        n_fun_samples=1000, n_roots=100, fun=fun, x_min=x_min, x_max=x_max, dx=dx, rng_seed=RngSeed(seed)
    )
    return new_roots_analyser(sampler, seed=seed).extract_all()


# ==================================================================================================
#  Known answers
# ==================================================================================================
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(
    "fun, expected_nonzero_scores",
    [
        # these functions have at most 1 property
        (lambda x: x, {}),
        (_power(1.5), {RootProperty.DERIVATIVE_ZERO: 1 - 1 / 1.5}),
        (_power(2), {RootProperty.DERIVATIVE_ZERO: 1 - 1 / 2}),
        (_power(9), {RootProperty.DERIVATIVE_ZERO: 1 - 1 / 9}),
        (_power(1 / 2), {RootProperty.DERIVATIVE_INFINITE: 1 - 1 / 2}),
        (_power(1 / 30), {RootProperty.DERIVATIVE_INFINITE: 1 - 1 / 30}),
        (_power(1 / 1001), {RootProperty.DISCONTINUOUS: 0.5}),  # this root can't be told apart from a step
        (lambda x: math.copysign(1.0, x), {RootProperty.DISCONTINUOUS: 0.5}),
        (_power(-1), {RootProperty.DISCONTINUOUS: 1 - 1 / 3}),
        (_power(-8), {RootProperty.DISCONTINUOUS: 1 - 1 / 10}),
        # log2(1e8) = 26.6 is the difference in log2(|f|) between the sides; a difference of 8 scores half the maximum
        (lambda x: x if x < 0 else 1e8 * x, {RootProperty.ASYMMETRIC: 26.6 / (26.6 + 8)}),
        # these functions mix 2 behaviors; their scores depend on dx = 1e-9, because each behavior adds to a score
        # only at the distances where that behavior dominates
        (
            lambda x: x + math.copysign(1e-6, x),
            {RootProperty.DERIVATIVE_INFINITE: 0.38, RootProperty.DISCONTINUOUS: 0.13},
        ),
        (
            lambda x: x + math.copysign(1e-3, x),
            {RootProperty.DERIVATIVE_INFINITE: 0.10, RootProperty.DISCONTINUOUS: 0.45},
        ),
        (lambda x: x**3 + 1e-12 * x, {RootProperty.IRREGULAR: 0.06, RootProperty.DERIVATIVE_ZERO: 0.25}),
        (lambda x: x if x < 0 else x**3, {RootProperty.DERIVATIVE_ZERO: 0.33, RootProperty.ASYMMETRIC: 0.84}),
        # a continuous function scores as a step at all distances beyond the width of its steep part
        (lambda x: math.tanh(1e6 * x), {RootProperty.DERIVATIVE_INFINITE: 0.13, RootProperty.DISCONTINUOUS: 0.11}),
    ],
)
def test_root_properties_known_answers(
    fun: Callable[[float], float], expected_nonzero_scores: dict[RootProperty, float], seed: int
):
    """Each score is close to its theoretical value, and close to 0 where the property is absent."""
    # --- act --------------------------
    props = _extract_root_props(lambda x: fun(x - 0.0123), seed=seed)

    # --- assert -----------------------
    for prop in RootProperty:
        assert props[prop] == pytest.approx(expected_nonzero_scores.get(prop, 0.0), abs=0.04), prop


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_root_properties_irregular(seed: int):
    """A pattern that repeats at every scale scores on IRREGULAR more than on any other property."""
    # --- act --------------------------
    props = _extract_root_props(lambda x: _log_periodic_wave(x - 0.0123), seed=seed)

    # --- assert -----------------------
    assert 0.4 <= props[RootProperty.IRREGULAR] <= 0.6
    assert all(props[prop] <= 0.25 for prop in RootProperty if prop != RootProperty.IRREGULAR)


@pytest.mark.parametrize(
    "fun",
    [
        lambda x: x * (1 + 0.9 * math.sin(1000 * x)),
        lambda x: math.exp(100 * x) - 1,
        lambda x: math.tanh(1e3 * x),
        lambda x: x**3 + 1e-6 * x,
        lambda x: x if x < 1e-3 else 1e6 * x,
    ],
)
def test_root_properties_ignore_what_lies_outside_the_neighborhood(fun: Callable[[float], float]):
    """Every score is close to 0 for a function that differs from a line only far from its root."""
    # --- act --------------------------
    # with dx = 1e-9 and an interval width of 2, the neighborhood ends at a distance of 4.5e-5
    props = _extract_root_props(lambda x: fun(x - 0.0123))

    # --- assert -----------------------
    assert props.as_array() == pytest.approx(np.zeros(len(RootProperty)), abs=0.02)


@pytest.mark.parametrize("dx", [1e-3, 1e-2, 0.1])
def test_root_properties_few_halvings(dx: float):
    """The score of a cubic root is about the same if the neighborhood of the root covers only a few halvings."""
    # --- arrange ----------------------
    sampler = FunctionSampler(
        n_fun_samples=10, n_roots=100, fun=lambda x: x**3, x_min=-1.0, x_max=1.0, dx=dx, rng_seed=RngSeed(0)
    )

    # --- act --------------------------
    props = new_roots_analyser(sampler, seed=0).extract_all()

    # --- assert -----------------------
    assert props[RootProperty.DERIVATIVE_ZERO] == pytest.approx(2 / 3, abs=0.04)


def test_root_properties_average_over_roots():
    """Each score is the average over all roots, here of 1 flat root and 2 ordinary ones."""

    # --- arrange ----------------------
    def fun(x: float) -> float:
        """Return a polynomial with a flat root at 0, and ordinary roots at -0.5 and 0.5."""
        return (x + 0.5) * x**3 * (x - 0.5)

    # --- act --------------------------
    props = _extract_root_props(fun)

    # --- assert -----------------------
    assert props[RootProperty.DERIVATIVE_ZERO] == pytest.approx((0 + 2 / 3 + 0) / 3, abs=0.04)


# ==================================================================================================
#  Symmetry
# ==================================================================================================
@pytest.mark.parametrize("fun", [_power(3), _power(0.4), lambda x: x + math.copysign(1e-6, x), _log_periodic_wave])
@pytest.mark.parametrize("factor", [-1.0, 2.0**30, 2.0**-400, -(2.0**-900)])
def test_root_properties_unchanged_by_factor(fun: Callable[[float], float], factor: float):
    """Negating f, or multiplying it by a power of 2, leaves every root score the same."""
    # --- act --------------------------
    props = _extract_root_props(lambda x: fun(x - 0.0123))
    props_scaled = _extract_root_props(lambda x: factor * fun(x - 0.0123))

    # --- assert -----------------------
    assert props_scaled.as_array() == pytest.approx(props.as_array(), abs=1e-9)


@pytest.mark.parametrize("fun", [_power(3), _power(0.4), lambda x: x if x < 0 else 1e8 * x])
def test_root_properties_unchanged_by_mirroring(fun: Callable[[float], float]):
    """Mirroring f around 0 leaves every root score the same, apart from the random places of the samples."""
    # --- act --------------------------
    props = _extract_root_props(lambda x: fun(x - 0.0123))
    props_mirrored = _extract_root_props(lambda x: fun(-x - 0.0123))

    # --- assert -----------------------
    assert props_mirrored.as_array() == pytest.approx(props.as_array(), abs=0.04)


# ==================================================================================================
#  Edge cases
# ==================================================================================================
@pytest.mark.parametrize(
    "fun",
    [
        lambda x: 0.0 if abs(x) < 1e-3 else x,  # near the root
        lambda x: 0.0 if 1e-3 < abs(x) < 0.999 else x,  # far from the root
        lambda x: 0.0 if int(1e6 * abs(x)) % 3 == 0 else x,  # at many separate points
        lambda x: 0.0 if abs(x) < 0.999 else x,  # nearly everywhere
        lambda x: 0.0 if -0.999 < x < 0.5 else x,  # on 1 side only
        lambda x: x * 1e-320,  # wherever the subnormal product rounds to 0
    ],
)
@pytest.mark.parametrize("dx", [1e-3, 1e-6, 1e-15])
def test_root_properties_function_with_zeros_in_range(fun: Callable[[float], float], dx: float):
    """The scores of a function that is exactly 0 at many points are finite and lie in [0, 1]."""
    # --- act --------------------------
    props = _extract_root_props(fun, dx=dx)

    # --- assert -----------------------
    assert all(0.0 <= value <= 1.0 for value in props.as_array())


def test_root_properties_no_roots():
    """Without roots, every root score is 0."""
    # --- act --------------------------
    props = _extract_root_props(lambda x: 1.0 + 0.1 * x)

    # --- assert -----------------------
    assert np.all(np.array(props.as_array()) == 0.0)


@pytest.mark.parametrize("seed", range(8))
def test_root_properties_symmetric_stretch_of_zeros(seed: int):
    """The ASYMMETRIC score is near 0 for every seed if a symmetric function is 0 on a stretch around its root."""

    # --- arrange ----------------------
    dx = 1e-6

    def fun(x: float) -> float:
        """Increase linearly with slope 1, except for a stretch of zeros centered at 0.3."""
        if abs(x - 0.3) <= 3 * dx:
            return 0.0
        else:
            return x - 0.3 - math.copysign(3 * dx, x - 0.3)

    # --- act --------------------------
    props = _extract_root_props(fun, seed=seed, dx=dx)

    # --- assert -----------------------
    # near the edges of the stretch, f can be 0 at the sample on 1 side and nonzero at the sample on the other, so 1 of
    # the 10 halvings in the neighborhood of the root can count as asymmetric
    assert props[RootProperty.ASYMMETRIC] <= 0.12


# ==================================================================================================
#  Roots near the interval edge
# ==================================================================================================
@pytest.mark.parametrize("edge_distance", [1e-3, 1e-6, 1e-8, 2e-10])
@pytest.mark.parametrize("edge", ["left", "right"])
@pytest.mark.parametrize(
    "fun, prop",
    [
        (_power(9), RootProperty.DERIVATIVE_ZERO),
        (_power(1 / 3), RootProperty.DERIVATIVE_INFINITE),
        (lambda x: math.copysign(1.0, x), RootProperty.DISCONTINUOUS),
    ],
)
def test_root_properties_same_near_interval_edge(
    fun: Callable[[float], float], prop: RootProperty, edge: str, edge_distance: float
):
    """A root scores the same in the middle of the interval as near an edge, also at less than dx from the edge."""
    # --- arrange ----------------------
    if edge == "left":
        interval = {"x_min": -edge_distance, "x_max": 1.0}
    else:
        interval = {"x_min": -1.0, "x_max": edge_distance}

    # --- act --------------------------
    props_middle = _extract_root_props(fun)
    props_edge = _extract_root_props(fun, **interval)

    # --- assert -----------------------
    assert props_edge[prop] == pytest.approx(props_middle[prop], abs=0.05)


def test_root_properties_asymmetry_fades_toward_interval_edge():
    """The asymmetry counts only the halvings that lie inside the interval on both sides."""

    # --- arrange ----------------------
    def fun(x: float) -> float:
        """Return a line that is 1e8 times steeper on the right side of 0."""
        if x < 0:
            return x
        else:
            return 1e8 * x

    # --- act --------------------------
    scores = [_extract_root_props(fun, x_min=-d)[RootProperty.ASYMMETRIC] for d in [1.0, 1e-6, 1e-8, 5e-10]]

    # --- assert -----------------------
    assert scores == sorted(scores, reverse=True)
    assert scores[-1] == 0.0
