from enum import StrEnum

from snuffled._core.models.base import NamedArray


class FunctionProperty(StrEnum):
    """Each member names a score from 0 to 1 that describes 1 property of a function on the whole interval.

    - MANY_ZEROES: how small the interval owned by each root is, compared to the whole interval. The interval owned by a
      root holds the points that are closer to that root than to any other sign change of f.
        - Bisection halves the whole interval until its width is `dx`, an argument of `Snuffler`. The score is the share
          of those halvings that are needed to reach the width of the interval owned by a root, averaged over the
          analyzed roots.
        - For n evenly spread roots, the score is log(n) / log(width / dx), where width is the width of the whole
          interval. The score is higher if those roots are clustered in a small part of the interval.
        - The score is 0 if the samples show at most 1 sign change, and 1 if the interval owned by each analyzed root is
          at most `dx` wide.
    - NON_MONOTONIC: how much f moves back and forth. The score is 1 if f moves up as much as it moves down, and
      changes direction at least at every second sample.
        - A difference between neighboring samples that is no larger than rounding errors is skipped when the changes of
          direction are counted, but it does count in how far f moves up or down. A function that is constant except for
          rounding errors can therefore score above 0.
    - NONLINEAR: how much more |f| differs between 2 points on either side of a root than it does for a line through
      that root, on a logarithmic scale. The score is the average over the pairs of a sample and the interval end on
      the other side of the root, and then over the analyzed roots.
        - The score approaches 1 as f gets more strongly nonlinear, such as exp(k*x) - 1 for an increasing k.
        - The score is 0 for every function whose |f| differs no more between those points than it does for a line, even
          if the function is not linear, such as a step from -1 to 1.
        - The score is 0 for a function without roots; `Diagnostic.NO_ZEROS_DETECTED` flags this case.
        - The score is 0 if f is exactly 0 at both ends of the interval, because no pair of points can then be compared.
    - DISCONTINUOUS: the share of the total up-and-down movement of f that happens in jumps. The score is 1 for a pure
      step. A very steep part of a continuous function can count as a jump.
    - FLAT_INTERVALS: the share of the pairs of neighboring samples whose 2 values of f can't be told apart, because
      they differ by no more than rounding errors.
        - The distances between neighboring samples are spread evenly on a logarithmic scale from `dx` upward, so
          distances of 1 to 10 times `dx` count as much as distances of 10 to 100 times `dx`.
        - The score is 1 for a constant function, and almost 1 for a pure step.
    """

    MANY_ZEROES = "function_many_zeroes"
    NON_MONOTONIC = "function_non_monotonic"
    NONLINEAR = "function_nonlinear"
    DISCONTINUOUS = "function_discontinuous"
    FLAT_INTERVALS = "function_flat_intervals"


class SnuffledFunctionProperties(NamedArray):
    """Object providing detected (snuffled) values for all FunctionProperty members."""

    def __init__(self, values: list[float] | None = None) -> None:
        super().__init__(names=list(FunctionProperty), values=values)
