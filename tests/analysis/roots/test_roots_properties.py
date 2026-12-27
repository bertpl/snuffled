import math
from collections.abc import Callable

import numpy as np
import pytest

from snuffled._core.analysis import FunctionSampler
from snuffled._core.analysis.roots import RootsAnalyser
from snuffled._core.analysis.sampling import RandomSubIntervalSampler
from snuffled._core.models import AnalysisScales, RootProperty, SnuffledRootProperties
from snuffled._core.utils.rng_seed import RngSeed
from tests.analysis.helpers import new_roots_analyser
from tests.helpers import noise_from_float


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
    fun: Callable[[float], float],
    *,
    seed: int = 0,
    dx: float = 1e-9,
    x_min: float = -1.0,
    x_max: float = 1.0,
    n_fun_samples: int = 1000,
) -> SnuffledRootProperties:
    """Return the root properties of `fun` on [x_min, x_max]."""
    sampler = FunctionSampler(
        n_fun_samples=n_fun_samples, n_roots=100, fun=fun, x_min=x_min, x_max=x_max, dx=dx, rng_seed=RngSeed(seed)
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
        (_power(1.5), {RootProperty.FLAT: 1 - 1 / 1.5}),
        (_power(2), {RootProperty.FLAT: 1 - 1 / 2}),
        (_power(9), {RootProperty.FLAT: 1 - 1 / 9}),
        (_power(1 / 2), {RootProperty.STEEP: 1 - 1 / 2}),
        # most of the movement of f between the root and the end of the neighborhood happens within dx, so this root
        # scores on both STEEP and DISCONTINUOUS
        (_power(1 / 30), {RootProperty.STEEP: 0.29, RootProperty.DISCONTINUOUS: 0.41}),
        (_power(1 / 1001), {RootProperty.DISCONTINUOUS: 0.5}),  # this root can't be told apart from a step
        (lambda x: math.copysign(1.0, x), {RootProperty.DISCONTINUOUS: 0.5}),
        (_power(-1), {RootProperty.DISCONTINUOUS: 1.0}),
        (_power(-8), {RootProperty.DISCONTINUOUS: 1.0}),
        # log2(1e8) = 26.6 is the difference in log2(|f|) between the sides; a difference of 8 scores half the maximum
        (lambda x: x if x < 0 else 1e8 * x, {RootProperty.ASYMMETRIC: 26.6 / (26.6 + 8)}),
        # these functions mix 2 behaviors; their scores depend on dx = 1e-9, because each behavior adds to a score
        # only at the distances where that behavior dominates
        (lambda x: x + math.copysign(1e-6, x), {RootProperty.STEEP: 0.37, RootProperty.DISCONTINUOUS: 0.02}),
        (lambda x: x + math.copysign(1e-3, x), {RootProperty.STEEP: 0.03, RootProperty.DISCONTINUOUS: 0.49}),
        (lambda x: x**3 + 1e-12 * x, {RootProperty.IRREGULAR: 0.05, RootProperty.FLAT: 0.46}),
        (lambda x: x if x < 0 else x**3, {RootProperty.FLAT: 0.33, RootProperty.ASYMMETRIC: 0.84}),
        # a steep part that is much wider than dx scores on STEEP, not on DISCONTINUOUS
        (lambda x: math.tanh(1e6 * x), {RootProperty.STEEP: 0.63}),
        # these functions look like a line in the neighborhood of the root, which ends at about 4.5e-5, but are flat or
        # steep at the root compared with the rest of the function
        (lambda x: math.tanh(1e3 * x), {RootProperty.STEEP: 0.22}),
        (lambda x: x**3 + 1e-6 * x, {RootProperty.FLAT: 0.23}),
        (lambda x: x if x < 1e-3 else 1e6 * x, {RootProperty.FLAT: 0.12}),
        (lambda x: math.exp(100 * x) - 1, {RootProperty.FLAT: 0.19, RootProperty.STEEP: 0.07}),
        # the swings of this function don't change how much it grows from the neighborhood to the rest of the interval
        (lambda x: x * (1 + 0.9 * math.sin(1000 * x)), {}),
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
    assert 0.28 <= props[RootProperty.IRREGULAR] <= 0.38
    assert all(props[prop] <= 0.25 for prop in RootProperty if prop != RootProperty.IRREGULAR)


# dx can't exceed the average spacing of the samples across the interval, so a large dx needs few samples
@pytest.mark.parametrize("dx, n_fun_samples", [(1e-2, 10), (1e-6, 1000), (1e-12, 1000)])
def test_root_properties_irregular_rises_to_1(dx: float, n_fun_samples: int):
    """IRREGULAR keeps rising as the noise around the root gets stronger, and gets close to 1 at every dx."""
    # --- act --------------------------
    # |f| differs from a line by up to a factor 2**amplitude; at an amplitude of 900, f doesn't overflow or become 0
    scores = [
        np.mean(
            [
                _extract_root_props(
                    lambda x, amplitude=amplitude: x * 2.0 ** (amplitude * noise_from_float(x)),
                    seed=seed,
                    dx=dx,
                    n_fun_samples=n_fun_samples,
                )[RootProperty.IRREGULAR]
                for seed in range(20)
            ]
        )
        for amplitude in [0.0, 1.0, 4.0, 16.0, 64.0, 900.0]
    ]

    # --- assert -----------------------
    assert np.all(np.diff(scores) > 0.02)
    assert scores[0] == pytest.approx(0.0, abs=1e-6)
    assert scores[-1] >= 0.97


def test_root_properties_irregular_without_enough_halvings():
    """IRREGULAR is 0 if the neighborhood of the root ends inside the halving closest to the root."""
    # --- arrange ----------------------
    dx = 1e-3
    function_sampler = FunctionSampler(
        lambda x: x * 2.0 ** (16 * noise_from_float(x)),
        x_min=-1.0,
        x_max=1.0,
        dx=dx,
        rng_seed=RngSeed(0),
        n_fun_samples=100,
        n_roots=100,
    )
    # an interval of 3 * dx gives a neighborhood of 0.8 halvings; `FunctionSampler` rejects such an interval, so it
    # gets a wider interval than `AnalysisScales`
    analyser = RootsAnalyser(
        RandomSubIntervalSampler(function_sampler, RngSeed(0), min_width=dx),
        RngSeed(0),
        AnalysisScales(dx=dx, whole_interval_width=3 * dx),
    )

    # --- act / assert -----------------
    assert analyser.extract_property(RootProperty.IRREGULAR) == 0.0


@pytest.mark.parametrize("dx", [1e-3, 1e-2, 0.1])
def test_root_properties_few_halvings(dx: float):
    """The FLAT score of `x**3` stays close to 2/3 if the neighborhood of the root covers few halvings."""
    # --- act --------------------------
    # dx can't exceed the average spacing of the samples across the interval, so a large dx needs few samples
    props = _extract_root_props(lambda x: x**3, dx=dx, n_fun_samples=10)

    # --- assert -----------------------
    assert props[RootProperty.FLAT] == pytest.approx(2 / 3, abs=0.04)


@pytest.mark.parametrize("dx", [1e-3, 1e-2])
def test_root_properties_line_with_coarse_dx(dx: float):
    """With a coarse dx, a line isn't flat or steep, and DISCONTINUOUS is r / (1 + r) for r = sqrt(dx / width)."""
    # --- arrange ----------------------
    ratio = math.sqrt(dx / 2)  # |f| at the distance dx, divided by |f| at the end of the neighborhood

    # --- act --------------------------
    props = _extract_root_props(lambda x: x - 0.0123, dx=dx, n_fun_samples=10)

    # --- assert -----------------------
    assert props[RootProperty.FLAT] == pytest.approx(0.0, abs=1e-6)
    assert props[RootProperty.STEEP] == pytest.approx(0.0, abs=1e-6)
    assert props[RootProperty.DISCONTINUOUS] == pytest.approx(ratio / (1 + ratio), abs=1e-3)


def test_root_properties_change_gradually_from_steep_to_discontinuous():
    """STEEP falls to 0 and DISCONTINUOUS rises to 0.5 in small steps while a power approaches a step."""
    # --- act --------------------------
    props = [_extract_root_props(_power(p)) for p in np.linspace(0.1, 0.0, 21)]

    # --- assert -----------------------
    steep = np.array([p[RootProperty.STEEP] for p in props])
    discontinuous = np.array([p[RootProperty.DISCONTINUOUS] for p in props])
    assert np.all((np.diff(steep) < 0) & (np.diff(steep) > -0.06))
    assert np.all((np.diff(discontinuous) > 0) & (np.diff(discontinuous) < 0.03))
    assert (steep[-1], discontinuous[-1]) == pytest.approx((0.0, 0.5), abs=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_root_properties_irregular_at_every_distance_is_not_discontinuous(seed: int):
    """If |f| goes up and down by large factors at every distance, IRREGULAR is high and DISCONTINUOUS is low."""
    # --- act --------------------------
    # |f| doesn't get smaller toward the root, so it is about as large at the distance dx as farther out
    props = _extract_root_props(lambda x: math.copysign(math.exp(20 * noise_from_float(x)), x), seed=seed)

    # --- assert -----------------------
    assert props[RootProperty.IRREGULAR] >= 0.8
    assert props[RootProperty.DISCONTINUOUS] <= 0.15


@pytest.mark.parametrize("width", [0.004, 0.003, 0.001])
def test_root_properties_narrow_cluster_of_roots_is_not_discontinuous(width: float):
    """A continuous function with many roots close together has a DISCONTINUOUS score near 0, and a higher STEEP."""

    # --- arrange ----------------------
    spacing = width / 100

    def fun(x: float) -> float:
        """Return a wave with many roots around 0.0123, cut off where it is -1 or 1, and constant beyond that."""
        if abs(x - 0.0123) < 50.5 * spacing:
            return math.sin(math.pi * (x - 0.0123) / spacing)
        else:
            return math.copysign(1.0, x - 0.0123)

    # --- act --------------------------
    props = [_extract_root_props(fun, seed=seed, n_fun_samples=10_000) for seed in range(10)]

    # --- assert -----------------------
    # for a single seed, all sampling passes around a root can miss the next root, which raises DISCONTINUOUS,
    # so the test checks the mean over all seeds
    assert np.mean([p[RootProperty.DISCONTINUOUS] for p in props]) <= 0.05
    assert np.mean([p[RootProperty.STEEP] for p in props]) >= 0.3


@pytest.mark.parametrize(
    "max_distance_of_zeros, expected_flat",
    [
        (1e-7, 0.24),  # the zeros cover about half of the neighborhood, which looks like a line farther out
        (1e-3, 1.0),  # the zeros cover the whole neighborhood
    ],
)
def test_root_properties_stretch_of_zeros_is_flat(max_distance_of_zeros: float, expected_flat: float):
    """A stretch of zeros around the root is flat, not a step, also if it covers the whole neighborhood."""
    # --- act --------------------------
    props = _extract_root_props(lambda x: 0.0 if abs(x) < max_distance_of_zeros else x)

    # --- assert -----------------------
    assert props[RootProperty.FLAT] == pytest.approx(expected_flat, abs=0.04)
    assert props[RootProperty.DISCONTINUOUS] == 0.0


def test_root_properties_average_over_roots():
    """Each score is the average over all roots, here of 1 flat root and 2 ordinary ones."""

    # --- arrange ----------------------
    def fun(x: float) -> float:
        """Return a polynomial with a flat root at 0, and ordinary roots at -0.5 and 0.5."""
        return (x + 0.5) * x**3 * (x - 0.5)

    # --- act --------------------------
    props = _extract_root_props(fun)

    # --- assert -----------------------
    assert props[RootProperty.FLAT] == pytest.approx((0 + 2 / 3 + 0) / 3, abs=0.04)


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
    "fun, prop, tolerance",
    [
        (_power(9), RootProperty.FLAT, 0.05),
        # near an edge, STEEP compares |f| at 2 distances that lie closer together, so the root looks a bit more like a
        # step
        (_power(1 / 3), RootProperty.STEEP, 0.07),
        (lambda x: math.copysign(1.0, x), RootProperty.DISCONTINUOUS, 0.05),
    ],
)
def test_root_properties_same_near_interval_edge(
    fun: Callable[[float], float], prop: RootProperty, tolerance: float, edge: str, edge_distance: float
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
    assert props_edge[prop] == pytest.approx(props_middle[prop], abs=tolerance)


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
