import math

from snuffled._core.analysis.extraction import PropertyExtractor
from snuffled._core.analysis.sampling import RandomSubIntervalSampler
from snuffled._core.models import FunctionProperty, SnuffledFunctionProperties


class FunctionAnalyser(PropertyExtractor[SnuffledFunctionProperties]):
    """Extract the function properties of a sampled function."""

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, random_sub_interval_sampler: RandomSubIntervalSampler) -> None:
        """Set up the analysis of the function that `random_sub_interval_sampler` samples."""
        super().__init__(random_sub_interval_sampler.function_sampler)
        self._random_sub_interval_sampler = random_sub_interval_sampler

    # --------------------------------------------------------------------------
    #  Main Implementation
    # --------------------------------------------------------------------------
    def _new_named_array(self) -> SnuffledFunctionProperties:
        return SnuffledFunctionProperties()

    def extract_property(self, prop: str) -> float:
        match prop:
            case FunctionProperty.HIGH_DYNAMIC_RANGE:
                return self._extract_high_dynamic_range()
            case FunctionProperty.MANY_ZEROES:
                return self._extract_many_zeroes()
            case FunctionProperty.FLAT_INTERVALS:
                return self._extract_flat_intervals()
            case FunctionProperty.NON_MONOTONIC:
                return self._extract_non_monotonic()
            case FunctionProperty.NONLINEAR:
                return self._extract_nonlinear()
            case _:
                raise ValueError(f"Property {prop} not supported")

    # --------------------------------------------------------------------------
    #  Internal methods
    # --------------------------------------------------------------------------
    def _extract_high_dynamic_range(self) -> float:
        """Return where the number of doublings of f lies between that of a line and that of the steepest exponential.

        `RandomSubIntervals` defines these 3 numbers. The score is a position on a logarithmic scale that runs from 0
        for the line to 1 for the steepest exponential, and is limited to [0, 1].

        The function evaluations of a solver that is sensitive to this property grow in proportion to the number of
        doublings of f, so equal steps in the score multiply the evaluations by equal factors.
        """
        sub_intervals = self._random_sub_interval_sampler.random_sub_intervals
        d_avg_f = sub_intervals.d_avg_f
        d_avg_line = sub_intervals.d_avg_line
        d_avg_steepest_exp = sub_intervals.d_avg_steepest_exp

        # <= also returns 0 if every sub-interval is left out: all 3 averages are then 0, and the division below would
        # fail
        if d_avg_f <= d_avg_line:
            return 0.0

        return min(math.log(d_avg_f / d_avg_line) / math.log(d_avg_steepest_exp / d_avg_line), 1.0)

    def _extract_many_zeroes(self) -> float:
        """Return the share of sub-intervals with opposite signs at the ends, rescaled to a score from 0 to 1.

        The score is 0 up to the largest share that a function with 1 root can give, and 1 from the share that a
        function with random signs gives. Between those 2 shares, the score rises linearly. `RandomSubIntervals` defines
        the shares.
        """
        sub_intervals = self._random_sub_interval_sampler.random_sub_intervals
        max_frac_opposite_signs_with_1_root = sub_intervals.max_frac_opposite_signs_at_ends_of_function_with_1_root
        frac_opposite_signs_of_random_signs = sub_intervals.FRAC_OPPOSITE_SIGNS_AT_ENDS_OF_RANDOM_SIGNS

        # The smallest width of the sub-intervals grows with `dx`. If `dx` is coarse, every sub-interval covers much of
        # the whole interval, so a function with 1 root can have opposite signs at the ends of as many sub-intervals as
        # a function with random signs.
        #
        # Those 2 functions can't be told apart then, so the score doesn't report many roots.
        if max_frac_opposite_signs_with_1_root >= frac_opposite_signs_of_random_signs:
            return 0.0

        score = (sub_intervals.frac_opposite_signs_at_ends - max_frac_opposite_signs_with_1_root) / (
            frac_opposite_signs_of_random_signs - max_frac_opposite_signs_with_1_root
        )
        return min(max(score, 0.0), 1.0)

    def _extract_non_monotonic(self) -> float:
        """Return sqrt(average relative reversal of f / average relative reversal of random values), at most 1.

        `RandomSubIntervals` defines both averages. The square root is chosen so that raising the score by a fixed
        amount multiplies the function evaluations of a solver by a roughly fixed factor.
        """
        sub_intervals = self._random_sub_interval_sampler.random_sub_intervals
        ratio_to_random_values = (
            sub_intervals.avg_relative_reversal / sub_intervals.AVG_RELATIVE_REVERSAL_OF_RANDOM_VALUES
        )
        return min(math.sqrt(ratio_to_random_values), 1.0)

    def _extract_nonlinear(self) -> float:
        """Return the average relative deviation of f from a line, corrected for noise and limited to [0, 1].

        The corrected average is divided by the average relative deviation of the steepest exponential that stays within
        the range of float64, which gives that exponential a score of 1. `RandomSubIntervals` defines that exponential,
        the relative deviation, and the deviation that noise causes per reversal.
        """
        sub_intervals = self._random_sub_interval_sampler.random_sub_intervals
        avg_relative_deviation_caused_by_noise = (
            sub_intervals.RELATIVE_DEVIATION_FROM_LINE_PER_NOISE_REVERSAL * sub_intervals.frac_reversals
        )
        ratio_to_steepest_exp = (
            sub_intervals.avg_relative_deviation_from_line - avg_relative_deviation_caused_by_noise
        ) / sub_intervals.avg_relative_deviation_from_line_of_steepest_exp
        return min(max(ratio_to_steepest_exp, 0.0), 1.0)

    def _extract_flat_intervals(self) -> float:
        """Return the share with indistinguishable end values among sub-intervals without opposite signs at the ends."""
        return self._random_sub_interval_sampler.random_sub_intervals.frac_indistinguishable_ends_without_opposite_signs
