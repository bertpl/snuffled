from functools import cached_property

import numpy as np

from snuffled._core.models import RootProperty, SnuffledRootProperties

from .samples_around_root import SamplesAroundRoot

# An exponent up to _STEP_EXPONENT counts fully as a step or pole, and one from _STEEP_EXPONENT up not at all. In
# between, a very steep root and a step can hardly be told apart, so the exponent counts partly as each.
_STEP_EXPONENT = 0.005
_STEEP_EXPONENT = 0.03

# This difference in log2(|f|) between the 2 sides of a root has an asymmetry strength of 0.5.
_LOG2_DIFFERENCE_OF_HALF_ASYMMETRY = 8.0


class SingleRootAnalyser:
    """`SingleRootAnalyser` computes the 5 root properties of 1 root from the samples around it.

    The strength of a property says how much of it 1 halving of the distance to the root shows, from 0 to 1. A score
    is the average strength over all halvings, so it grows with the number of solver iterations that notice the
    property. Every strength is computed per side of the root as well, except that of the asymmetry.

    3 of the strengths follow from the exponent p of a halving, which is the local slope of log2(|f|) against
    log2(distance), so that |f| grows as distance**p there: p is 1 for a line, larger for a flat root, smaller for a
    steep one, 0 for a step, and negative for a pole.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, samples: SamplesAroundRoot) -> None:
        self._samples = samples

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    def extract_all(self) -> SnuffledRootProperties:
        """Return the 5 scores of the root."""
        # the more irregular a halving is, the less its exponent says, and the less it counts for the other properties
        irregular = self._irregular_strength_per_halving()
        regular = 1.0 - irregular

        strengths = {
            RootProperty.IRREGULAR: irregular,
            RootProperty.DERIVATIVE_ZERO: regular * self._derivative_zero_strength_per_halving(),
            RootProperty.DERIVATIVE_INFINITE: regular * self._derivative_infinite_strength_per_halving(),
            RootProperty.DISCONTINUOUS: regular * self._discontinuous_strength_per_halving(),
            RootProperty.ASYMMETRIC: self._asymmetric_strength_per_halving(),
        }
        return SnuffledRootProperties([self._average_over_halvings(strengths[prop]) for prop in RootProperty])

    # --------------------------------------------------------------------------
    #  Strengths
    # --------------------------------------------------------------------------
    def _derivative_zero_strength_per_halving(self) -> np.ndarray:
        """Return 1 - 1/p per side, which is 0 for a line and rises to 1 for ever flatter roots."""
        return 1.0 - 1.0 / np.maximum(self._exponents, 1.0)

    def _derivative_infinite_strength_per_halving(self) -> np.ndarray:
        """Return 1 - p per side for a steep root, as far as it doesn't count as a step."""
        return (1.0 - self._step_share) * np.clip(1.0 - self._exponents, 0.0, 1.0)

    def _discontinuous_strength_per_halving(self) -> np.ndarray:
        """Return 1 - 1/(2-p) per side, as far as it counts as a step or pole: 0.5 for a step, up to 1 for a pole.

        The formula mirrors that of a flat root around p = 1.
        """
        return self._step_share * (1.0 - 1.0 / (2.0 - np.minimum(self._exponents, 1.0)))

    def _irregular_strength_per_halving(self) -> np.ndarray:
        """Return how far each log2(|f|) lies from the line through its 2 neighbors, per side and limited to 1.

        It is 0 at the first and last sample of a side, and where f is exactly 0 at 1 of the 3 samples.
        """
        x, y, is_sampled = self._samples.log2_distances, self._samples.log2_abs_fx, self._samples.is_sampled
        strength = np.zeros_like(y)
        if y.shape[1] >= 3:
            right_weight = (x[1:-1] - x[:-2]) / (x[2:] - x[:-2])
            y_on_line = (1.0 - right_weight) * y[:, :-2] + right_weight * y[:, 2:]
            y_lowest = np.minimum(np.minimum(y[:, :-2], y[:, 1:-1]), y[:, 2:])
            is_usable = is_sampled[:, 2:] & (y_lowest > SamplesAroundRoot.LOG2_OF_ZERO)
            strength[:, 1:-1] = np.where(is_usable, np.minimum(np.abs(y[:, 1:-1] - y_on_line), 1.0), 0.0)
        return strength

    def _asymmetric_strength_per_halving(self) -> np.ndarray:
        """Return d/(d+8), where d is the difference in log2(|f|) between the sides; 0 unless both have a sample."""
        left, right = self._samples.log2_abs_fx
        difference = np.where(np.all(self._samples.is_sampled, axis=0), np.abs(left - right), 0.0)
        return difference / (difference + _LOG2_DIFFERENCE_OF_HALF_ASYMMETRY)

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    @cached_property
    def _exponents(self) -> np.ndarray:
        """Return the exponent p of each halving, per side; it is 1, like for a line, where there is no sample.

        The exponent is the slope between the samples of the 2 neighboring halvings; at the first and last sample of a
        side, 1 of those 2 is the sample itself. It is inf where f is exactly 0 at the sample nearer to the root, so
        that a stretch of zeros counts as infinitely flat.
        """
        x, y = self._samples.log2_distances, self._samples.log2_abs_fx
        exponents = np.ones_like(y)
        for row, n_samples in enumerate(np.sum(self._samples.is_sampled, axis=1)):
            if n_samples > 0:
                nearer = np.maximum(np.arange(n_samples) - 1, 0)
                farther = np.minimum(np.arange(n_samples) + 1, n_samples - 1)
                slopes = (y[row, farther] - y[row, nearer]) / (x[farther] - x[nearer])
                is_zero = y[row, nearer] == SamplesAroundRoot.LOG2_OF_ZERO
                exponents[row, :n_samples] = np.where(is_zero, np.inf, slopes)
        return exponents

    @cached_property
    def _step_share(self) -> np.ndarray:
        """Return how far each exponent counts as a step or pole, and not as a steep root, per side, from 0 to 1."""
        return np.clip((_STEEP_EXPONENT - self._exponents) / (_STEEP_EXPONENT - _STEP_EXPONENT), 0.0, 1.0)

    def _average_over_halvings(self, strength: np.ndarray) -> float:
        """Return the average strength over all halvings up to the farther interval edge.

        At each halving, it averages over the sides that lie inside the interval there. A halving without a sample,
        such as one beyond a neighboring root, counts as 0.
        """
        is_in_interval = self._samples.is_in_interval
        strength_per_halving = np.sum(strength * is_in_interval, axis=0) / np.sum(is_in_interval, axis=0)
        # the last halving lies only partly inside the interval, but counts in full, so the average can exceed 1
        return min(float(np.sum(strength_per_halving)) / self._samples.n_halvings, 1.0)
