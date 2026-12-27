from dataclasses import dataclass
from typing import Self

import numpy as np


@dataclass(frozen=True, kw_only=True)
class MedianPoint:
    """`MedianPoint` holds the median distance to a root and the median |f| of a set of points, both as log2.

    The 2 medians are taken separately, so a `MedianPoint` is usually not 1 of the points.

    With an even number of points, a median is the average of the middle 2 values. The medians are taken over the
    logarithms, because only then the average keeps the exponent of a power exact: if |f| = distance**p at every point,
    `log2_abs_fx` is p times `log2_distance`.
    """

    log2_distance: float
    log2_abs_fx: float

    # --------------------------------------------------------------------------
    #  Factory methods
    # --------------------------------------------------------------------------
    @classmethod
    def from_points(cls, *, log2_distances: np.ndarray, log2_abs_fx: np.ndarray) -> Self | None:
        """Return the medians of the given points, or None if there are no points."""
        if len(log2_distances) == 0:
            return None
        return cls(log2_distance=float(np.median(log2_distances)), log2_abs_fx=float(np.median(log2_abs_fx)))
