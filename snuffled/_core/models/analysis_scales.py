import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AnalysisScales:
    """`AnalysisScales` divides the scales from `dx` to the width of the whole interval between the 2 kinds of scores.

    A scale is a distance, or the width of a part of the interval. The boundary lies halfway between `dx` and the
    interval width on a logarithmic scale, so that a solver that halves its interval in every iteration spends as many
    iterations above the boundary as below it.

    The root scores describe f at the scales below the boundary, close to a root. What f does at larger scales is the
    subject of the function scores.
    """

    dx: float  # the smallest scale
    interval_width: float  # the largest scale

    @property
    def boundary(self) -> float:
        """Return the scale halfway between `dx` and `interval_width` on a logarithmic scale."""
        return self.dx * math.exp2(self.n_halvings_below_boundary)

    @property
    def n_halvings_below_boundary(self) -> float:
        """Return how many times the boundary has to be halved to reach `dx`, which is usually not a whole number."""
        return 0.5 * math.log2(self.interval_width / self.dx)
