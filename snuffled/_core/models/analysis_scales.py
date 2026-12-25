import math
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class AnalysisScales:
    """`AnalysisScales` divides the range from `dx` to the width of the whole interval into 2 parts, at a boundary.

    A scale is a distance, or the width of a part of the interval. The boundary lies halfway between `dx` and the width
    of the whole interval on a logarithmic axis, so that a solver that halves its interval in every iteration spends as
    many iterations above the boundary as below it.

    The root scores describe the analyzed function only at the scales below the boundary, close to a root.
    `FunctionProperty.HIGH_DYNAMIC_RANGE` describes it only at the scales above the boundary. The other function scores
    are not limited by the boundary.
    """

    dx: float  # the smallest scale: the width to which a solver narrows down a root
    whole_interval_width: float  # the largest scale: x_max - x_min, the width of the interval that is analyzed

    @property
    def boundary(self) -> float:
        """Return the scale halfway between `dx` and `whole_interval_width` on a logarithmic axis."""
        # sqrt(dx * whole_interval_width) is the same value, but that product can underflow to 0 or overflow to inf
        return self.dx * math.exp2(self.n_halvings_below_boundary)

    @property
    def n_halvings_below_boundary(self) -> float:
        """Return the number of halvings, usually not a whole number, from the boundary down to `dx`."""
        return 0.5 * math.log2(self.whole_interval_width / self.dx)
