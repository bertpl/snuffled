import math
from functools import cached_property

import numpy as np

from snuffled._core.analysis.extraction import PropertyExtractor
from snuffled._core.analysis.sampling import RandomSubIntervalSampler, RootSurroundingsSampler, SamplesAroundRoot
from snuffled._core.models import FunctionProperty, SnuffledFunctionProperties
from snuffled._core.models.root_analysis import Root

from .helpers_discontinuous import discontinuity_score
from .helpers_non_monotonic import non_monotonicity_score

# The high dynamic range score is 0.5 if |f| doubles this many times, on average, between the 2 ends of a sub-interval.
#
# With this value, a line scores close to 0 unless dx is large compared to the width of the whole interval, and the
# score still rises gradually for functions whose |f| spans hundreds of doublings.
_MEAN_N_DOUBLINGS_AT_HALF_SCORE = 16.0


class FunctionAnalyser(PropertyExtractor[SnuffledFunctionProperties]):
    """Extract the function properties of a sampled function.

    The value of a property does not depend on what ran before it, except for `FunctionProperty.DISCONTINUOUS`: that
    property uses every sample that was taken before its extraction. `extract_all()` extracts the properties in the
    order of the members of `FunctionProperty`, so reordering those members can change this score.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(
        self, root_surroundings_sampler: RootSurroundingsSampler, random_sub_interval_sampler: RandomSubIntervalSampler
    ) -> None:
        """Set up the analysis of the function that both samplers sample; they must share 1 function sampler."""
        super().__init__(root_surroundings_sampler.function_sampler)
        self._root_surroundings_sampler = root_surroundings_sampler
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
            case FunctionProperty.DISCONTINUOUS:
                return self._discontinuity_score
            case _:
                raise ValueError(f"Property {prop} not supported")

    # --------------------------------------------------------------------------
    #  Internal methods
    # --------------------------------------------------------------------------
    def _extract_high_dynamic_range(self) -> float:
        """Return how strongly |f| differs between the 2 ends of a random sub-interval, as a score in [0, 1)."""
        # The doublings are averaged before they are turned into a score. If each sub-interval got its own score first,
        # that score would level off near 1, so a sub-interval with 2000 doublings would count hardly more than one
        # with 200.
        mean_n_doublings = self._random_sub_interval_sampler.random_sub_intervals.mean_n_doublings_of_abs_fx
        return mean_n_doublings / (mean_n_doublings + _MEAN_N_DOUBLINGS_AT_HALF_SCORE)

    def _extract_many_zeroes(self) -> float:
        """Return the `FunctionProperty.MANY_ZEROES` score, averaged also over the passes of `RootSurroundingsSampler`.

        The score is exactly 0 if the sample grid shows at most 1 sign change, because rounding noise around a single
        root could otherwise look like many roots.
        """
        if len(self.function_sampler.candidate_root_intervals) <= 1:
            return 0.0

        owned_interval_widths = [
            self._compute_width_of_interval_owned_by_root(root, samples)
            for root, samples_per_pass in zip(
                self.function_sampler.roots, self._root_surroundings_sampler.samples_per_root_and_pass, strict=True
            )
            for samples in samples_per_pass
        ]
        dx = self.function_sampler.dx
        whole_interval_width = self.function_sampler.x_max - self.function_sampler.x_min
        # Bisection takes log2(whole_interval_width / w) halvings to get from the whole interval to a width w. A width
        # below dx counts as dx, because the score only counts the halvings down to dx.
        n_halvings_to_owned_interval = np.log2(whole_interval_width / np.maximum(owned_interval_widths, dx))
        # rounding can put the ratio just above 1
        return min(float(np.mean(n_halvings_to_owned_interval)) / math.log2(whole_interval_width / dx), 1.0)

    def _extract_non_monotonic(self) -> float:
        """Return the non-monotonicity score, with sign 0 for each difference no larger than rounding errors."""
        fx_diff = self.function_sampler.fx_diff_values
        return non_monotonicity_score(
            fx_diff=fx_diff,
            fx_diff_signs=np.where(self.function_sampler.is_fx_indistinguishable_from_next, 0.0, np.sign(fx_diff)),
        )

    def _extract_flat_intervals(self) -> float:
        """Return the share of the pairs of neighboring grid samples whose 2 function values can't be told apart."""
        return float(np.mean(self.function_sampler.is_fx_indistinguishable_from_next))

    @cached_property
    def _discontinuity_score(self) -> float:
        """Return the discontinuity score; computing it evaluates the function at up to `n_fun_samples` extra points.

        The score is cached so that every later use returns the same value: computing it again would also use the
        samples that were taken in the meantime, which could change the score.
        """
        return discontinuity_score(
            function_sampler=self.function_sampler,
            n_samples=self.function_sampler.n_fun_samples,
        )

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    def _compute_width_of_interval_owned_by_root(self, root: Root, samples: SamplesAroundRoot) -> float:
        """Return the width of the interval owned by `root`, which `FunctionProperty.MANY_ZEROES` defines.

        On each side, the interval ends halfway to the nearest other sign change, or at the edge of the whole interval.
        The sample grid misses sign changes that lie closer together than its samples, so this method also uses
        `samples`, which can show a nearer sign change.
        """
        nearest_sign_change_distances = np.minimum(
            self.function_sampler.compute_nearest_sign_change_distances(root), samples.first_wrong_sign_sample_distances
        )
        edge_distances = [root.x - self.function_sampler.x_min, self.function_sampler.x_max - root.x]
        return float(np.sum(np.minimum(0.5 * nearest_sign_change_distances, edge_distances)))
