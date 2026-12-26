from enum import StrEnum

from snuffled._core.models.base import NamedArray


class FunctionProperty(StrEnum):
    """Each member names a score from 0 to 1 that describes 1 property of a function on the whole interval.

    - MANY_ZEROES: how often f has opposite signs at 2 random places in the whole interval. The score takes many random
      parts of the whole interval, and is based on the share of those parts for which f has opposite signs at the 2
      ends.
        - The score is (frac_opposite_signs - frac_1_root) / (1/2 - frac_1_root), limited to values from 0 to 1:
            - frac_opposite_signs is the share of the parts for which f has opposite signs at the 2 ends.
            - frac_1_root is the largest such share that a function with 1 root can have on the same parts, over all
              places of that root. So the score is 0 for every function with at most 1 sign change.
            - The value 1/2 is the share for a function whose sign is random at every point. Many evenly spread roots
              give a share of about 1/2 too, so they score about 1.
        - For evenly spread roots over the whole interval, with the `dx` argument of `Snuffler` set to 1e-9 on [-1, 1],
          the score is about:
            - 0.2 for 11 roots;
            - 0.5 for 101 roots;
            - 0.8 for 1,001 roots;
            - 1 for 10,001 roots.
        - Roots that are clustered in a small part of the interval give a low score, however many they are, because few
          parts have an end between those roots.
        - A function with only 2 roots scores about 0 wherever the roots lie. If the roots lie close together, f has the
          same sign on both sides of the pair.
        - For the same number of roots, the score is lower if f has the same sign on most of the interval, because f
          then often has that sign at both ends of a part.
        - The score is 0 if frac_1_root is at least 1/2, which happens if the whole interval is less than about 200
          times `dx` wide.
        - The parts are the same as those of HIGH_DYNAMIC_RANGE, whose description below gives their widths. The shares
          are taken over all parts, including those with an end at which f is exactly 0, which HIGH_DYNAMIC_RANGE leaves
          out.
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
    - NONLINEAR: how far the movement of f is from that of a line, whether through a jump, a steep part or a bend.
        - For each of many random parts of the whole interval, the score compares the place of a random inner point with
          the share of the movement of f that happens before that point.
        - The deviation of a part is |share - place|, which is 0 for a line:
            - place is the place of the inner point, from 0 at the left end of the part to 1 at its right end.
            - share is |f_inner - f_left| / |f_right - f_left|, where f_inner, f_left and f_right are the values of f at
              the inner point and at the 2 ends.
        - The deviation is 0 for a part with a reversal, which is a part in which f_inner lies above or below both end
          values by more than rounding errors. The deviation is also 0 if the difference between f_left and f_right is
          no larger than rounding errors.
        - The score is (avg_deviation - frac_reversals / 6) / avg_deviation_steepest_exp, limited to values from 0 to 1:
            - avg_deviation is the average deviation of f over all parts.
            - frac_reversals is the share of the parts with a reversal. The subtracted term is the average deviation
              that noise with this many reversals causes.
            - avg_deviation_steepest_exp is the average deviation of the steepest exponential, which HIGH_DYNAMIC_RANGE
              describes. The score is 1 for that exponential.
        - A pure step scores less than about 0.2, except at a coarse `dx`, because the deviation is 0 for every part
          that doesn't contain the step.
        - A line with a little noise scores about 0.1. In parts over which the line moves about as much as the noise,
          the noise causes more deviation than the subtracted term removes.
        - The parts are the same as those of HIGH_DYNAMIC_RANGE, but none of them is left out.
    - FLAT_INTERVALS: how much of f is constant. The score is the share of many random parts of the whole interval for
      which the values of f at the 2 ends can't be told apart, because they differ by no more than rounding errors.
        - The parts are the same as those of HIGH_DYNAMIC_RANGE.
        - A part is left out if f has opposite signs at its 2 ends. Otherwise a pure step from a negative to a positive
          value would score below 1, because f differs at the 2 ends of each part that contains the jump.
        - The score is 0 if every part is left out.
        - The score is 0 for a function that changes everywhere by more than rounding errors, and 1 for a constant
          function and for a pure step from a negative to a positive value.
        - The score is close to 1 if f changes only in a few percent of the interval, around a single sign change.
        - Any other narrow change of f lowers the score, because f differs at the 2 ends of most parts that contain the
          change. A staircase with many small steps can score below 0.5, although it is constant between its steps.
    """

    MANY_ZEROES = "function_many_zeroes"
    NON_MONOTONIC = "function_non_monotonic"
    HIGH_DYNAMIC_RANGE = "function_high_dynamic_range"
    NONLINEAR = "function_nonlinear"
    FLAT_INTERVALS = "function_flat_intervals"


class SnuffledFunctionProperties(NamedArray):
    """Object providing detected (snuffled) values for all FunctionProperty members."""

    def __init__(self, values: list[float] | None = None) -> None:
        super().__init__(names=list(FunctionProperty), values=values)
