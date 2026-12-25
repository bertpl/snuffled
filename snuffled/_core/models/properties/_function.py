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
    - NON_MONOTONIC: how often f reverses direction, and how far compared to the size of f. For each of many random
      parts of the whole interval, the score compares f at a random inner point with f at the 2 ends of the part.
        - A part counts as a reversal if f at the inner point, f_inner, lies above or below both end values.
        - The size of a reversal is |f_inner - f_end| / (|f_inner| + |f_end|), where f_end is the end value closest to
          f_inner. The size is 1/3 if one value is twice the other, and 1 if they have opposite signs or if one of them
          is 0.
        - The size is 0 for a part that doesn't count as a reversal, and if the difference between f_inner and f_end is
          no larger than rounding errors.
        - The score is sqrt(avg_size / (2/3)), limited to values from 0 to 1, where avg_size is the average size of a
          reversal over the parts, including those of size 0. The value 2/3 is the avg_size of random values that all
          have the same sign and whose sizes differ enormously.
        - The score is 0 for a function that only rises or only falls, however unevenly it does so.
        - A single narrow dip or peak gives a low score, however deep it is, because few parts have their inner
          point in it.
        - The parts are the same as those of HIGH_DYNAMIC_RANGE, whose description below gives their widths.
        - A part is left out if f has opposite signs at its 2 ends. Otherwise 1/x would score above 0, because its jump
          at the pole would count as a reversal, although 1/x only falls on each side of the pole. The score is 0 if
          every part is left out.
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
