import math
from functools import cached_property

import numpy as np

from snuffled._core.analysis.extraction import PropertyExtractor
from snuffled._core.analysis.sampling import FunctionSampler, RootSurroundingsSampler, SamplesAroundRoot
from snuffled._core.models import FunctionProperty, SnuffledFunctionProperties
from snuffled._core.models.root_analysis import Root

from .helpers_discontinuous import discontinuity_score
from .helpers_non_monotonic import non_monotonicity_score
from .helpers_nonlinear import nonlinearity_score


class FunctionAnalyser(PropertyExtractor[SnuffledFunctionProperties]):
    """Extract the function properties of a sampled function.

    A property has the same value whichever properties or other analyses were extracted before it.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, function_sampler: FunctionSampler, root_surroundings_sampler: RootSurroundingsSampler) -> None:
        """Set up the analysis; `root_surroundings_sampler` must sample around the roots of `function_sampler`."""
        super().__init__(function_sampler)
        self._root_surroundings_sampler = root_surroundings_sampler

    # --------------------------------------------------------------------------
    #  Main Implementation
    # --------------------------------------------------------------------------
    def _new_named_array(self) -> SnuffledFunctionProperties:
        return SnuffledFunctionProperties()

    def extract_property(self, prop: str) -> float:
        match prop:
            case FunctionProperty.NONLINEAR:
                return self._extract_nonlinear()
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
    def _extract_nonlinear(self) -> float:
        """Return the nonlinearity score, computed from the sample grid and the roots of the function sampler."""
        return nonlinearity_score(
            x_values=self.function_sampler.x_values,
            fx_values=self.function_sampler.fx_values,
            x_roots=np.array([root.x for root in self.function_sampler.roots], dtype=np.float64),
        )

    def _extract_many_zeroes(self) -> float:
        """Return how much smaller than the whole interval the interval owned by a root is.

        The interval owned by a root holds the points that are closer to that root than to any other sign change of f.
        The score is the share of the halvings from the width of the whole interval down to dx that lie outside the
        interval owned by the root, averaged over the analyzed roots and the sampling passes.

        The score is exactly 0 if the sample grid shows at most 1 sign change. Otherwise, rounding noise around a single
        root could look like many roots.
        """
        root_intervals, _ = self.function_sampler.candidate_root_intervals
        if len(root_intervals) <= 1:
            return 0.0

        owned_widths = [
            self._compute_width_owned_by_root(root, samples)
            for root, samples_per_pass in zip(
                self.function_sampler.roots, self._root_surroundings_sampler.samples_per_root_and_pass, strict=True
            )
            for samples in samples_per_pass
        ]
        dx = self.function_sampler.dx
        interval_width = self.function_sampler.x_max - self.function_sampler.x_min
        n_halvings_outside = np.log2(interval_width / np.maximum(owned_widths, dx))
        return min(float(np.mean(n_halvings_outside)) / math.log2(interval_width / dx), 1.0)

    def _extract_non_monotonic(self) -> float:
        return non_monotonicity_score(
            fx_diff=self.function_sampler.fx_diff_values,
            fx_diff_signs=self.function_sampler.fx_diff_smooth_sign,
        )

    def _extract_flat_intervals(self) -> float:
        """Return the share of the pairs of neighboring grid samples whose 2 function values can't be told apart."""
        return float(np.mean(self.function_sampler.is_fx_indistinguishable_from_next))

    @cached_property
    def _discontinuity_score(self) -> float:
        """Return the discontinuity score, computed from the samples of the grid, the root search and extra samples.

        The samples of the root search are needed to recognize a small jump across 0, because the grid alone is too
        coarse to show it. The samples around the roots are left out: they would change the score of a function that
        varies at every scale, such as noise, by an amount that depends on which roots are analyzed.
        """
        return discontinuity_score(
            function_sampler=self.function_sampler,
            n_samples=self.function_sampler.n_fun_samples,
        )

    def _compute_width_owned_by_root(self, root: Root, samples: SamplesAroundRoot) -> float:
        """Return the width of the interval owned by `root`, which `_extract_many_zeroes` defines.

        On each side, the interval ends halfway to the nearest other sign change, or at the edge of the whole interval.
        The sample grid alone can't resolve more than about 1,000 roots, so a sample around the root can show a nearer
        sign change.
        """
        sign_change_distances = np.minimum(
            self.function_sampler.compute_sign_change_distances(root), samples.wrong_sign_distances
        )
        edge_distances = [root.x - self.function_sampler.x_min, self.function_sampler.x_max - root.x]
        return float(np.sum(np.minimum(0.5 * sign_change_distances, edge_distances)))
