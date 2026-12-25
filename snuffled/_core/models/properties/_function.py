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
    - HIGH_DYNAMIC_RANGE: how much more the size of f differs from place to place than it does for a line. The score
      compares |f| at the 2 ends of random parts of the whole interval, by the number of times that the smaller value
      has to double to reach the larger one.
        - The score is log(d_avg_f / d_avg_line) / log(d_avg_steepest_exp / d_avg_line), limited to values from 0 to 1.
          The prefix d_avg_ stands for the average number of doublings over the parts:
            - d_avg_f is that average for f.
            - d_avg_line is that average for a line, taken also over all places of its root in the interval. The score
              is about 0 for a line.
            - d_avg_steepest_exp is that average for the steepest exponential that starts at 1 and stays within the
              range of float64. It grows from 1 at one end of the interval to the largest float at the other end. The
              score is 1 if d_avg_f is at least d_avg_steepest_exp.
        - The steepest exponential itself scores below 1, because |f| is limited to `FX_CLIP`, which is far below the
          largest float, before d_avg_f is calculated.
        - The widths of the parts are spread evenly on a logarithmic scale, from sqrt(dx * width) up to width, where
          width is the width of the whole interval. The score hardly depends on `dx`.
        - The score is 0 for a function whose |f| differs less than that of a line, such as a step from -1 to 1.
        - The score is computed without the roots, so a function without roots can also score above 0.
        - A part with an end at which f is exactly 0 is left out. The score is 0 if every part is left out.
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
    HIGH_DYNAMIC_RANGE = "function_high_dynamic_range"
    DISCONTINUOUS = "function_discontinuous"
    FLAT_INTERVALS = "function_flat_intervals"


class SnuffledFunctionProperties(NamedArray):
    """Object providing detected (snuffled) values for all FunctionProperty members."""

    def __init__(self, values: list[float] | None = None) -> None:
        super().__init__(names=list(FunctionProperty), values=values)
