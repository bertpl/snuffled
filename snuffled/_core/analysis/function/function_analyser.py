import math
from functools import cached_property

import numpy as np

from snuffled._core.analysis.extraction import PropertyExtractor
from snuffled._core.analysis.sampling import RootSurroundingsSampler, SamplesAroundRoot
from snuffled._core.models import FunctionProperty, SnuffledFunctionProperties
from snuffled._core.models.root_analysis import Root

from .helpers_discontinuous import discontinuity_score
from .helpers_non_monotonic import non_monotonicity_score
from .helpers_nonlinear import nonlinearity_score


class FunctionAnalyser(PropertyExtractor[SnuffledFunctionProperties]):
    """Extract the function properties of a sampled function.

    A property has the same value whichever properties were extracted, or other analyses were run, before it.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, root_surroundings_sampler: RootSurroundingsSampler) -> None:
        """Set up the analysis of the function that `root_surroundings_sampler` samples."""
        super().__init__(root_surroundings_sampler.function_sampler)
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
        """Return the score that `FunctionProperty.MANY_ZEROES` defines, averaged also over the sampling passes.

        The score is exactly 0 if the sample grid shows at most 1 sign change, because rounding noise around a single
        root could otherwise look like many roots.
        """
        if len(self.function_sampler.candidate_root_intervals) <= 1:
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
        """Return the discontinuity score; computing it evaluates the function at up to `n_fun_samples` extra points."""
        return discontinuity_score(
            function_sampler=self.function_sampler,
            n_samples=self.function_sampler.n_fun_samples,
        )

    def _compute_width_owned_by_root(self, root: Root, samples: SamplesAroundRoot) -> float:
        """Return the width of the interval owned by `root`, which `FunctionProperty.MANY_ZEROES` defines.

        On each side, the interval ends halfway to the nearest other sign change, or at the edge of the whole interval.
        The sample grid misses sign changes that lie closer together than its samples, so a sample around the root can
        show a nearer sign change.
        """
        nearest_sign_change_distances = np.minimum(
            self.function_sampler.compute_nearest_sign_change_distances(root), samples.wrong_sign_sample_distances
        )
        edge_distances = [root.x - self.function_sampler.x_min, self.function_sampler.x_max - root.x]
        return float(np.sum(np.minimum(0.5 * nearest_sign_change_distances, edge_distances)))
