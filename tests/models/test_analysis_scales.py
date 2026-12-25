import math

import pytest

from snuffled._core.models import AnalysisScales


@pytest.mark.parametrize(
    "dx, whole_interval_width, expected_boundary, expected_n_halvings_below_boundary",
    [
        (2.0**-30, 2.0, 2.0**-14.5, 15.5),
        (1e-9, 2.0, math.sqrt(2e-9), 0.5 * math.log2(2e9)),
        (1.0, 1e6, 1e3, 0.5 * math.log2(1e6)),
    ],
)
def test_analysis_scales(
    dx: float, whole_interval_width: float, expected_boundary: float, expected_n_halvings_below_boundary: float
):
    """The boundary lies halfway between dx and the width of the whole interval on a logarithmic axis."""
    # --- act --------------------------
    analysis_scales = AnalysisScales(dx=dx, whole_interval_width=whole_interval_width)

    # --- assert -----------------------
    assert analysis_scales.boundary == pytest.approx(expected_boundary)
    assert analysis_scales.n_halvings_below_boundary == pytest.approx(expected_n_halvings_below_boundary)


@pytest.mark.parametrize("dx, whole_interval_width", [(1e-300, 1e-290), (1e290, 1e300)])
def test_analysis_scales_extreme_values(dx: float, whole_interval_width: float):
    """The boundary neither underflows nor overflows for very small or very large scales."""
    # --- act --------------------------
    analysis_scales = AnalysisScales(dx=dx, whole_interval_width=whole_interval_width)

    # --- assert -----------------------
    assert dx < analysis_scales.boundary < whole_interval_width
