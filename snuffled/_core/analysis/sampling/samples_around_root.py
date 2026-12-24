import math
from dataclasses import dataclass
from typing import Self

import numpy as np

from snuffled._core.models.root_analysis import Root
from snuffled._core.utils.rng import rand_float64
from snuffled._core.utils.rng_seed import RngSeed

from .function_sampler import FunctionSampler


@dataclass(frozen=True, eq=False)
class SamplesAroundRoot:
    """`SamplesAroundRoot` holds samples of |f| on both sides of a root, at distances from dx outward.

    The distances are split into ranges called halvings: halving k runs from 2**k * dx to 2**(k+1) * dx. A solver that
    halves its interval in every iteration passes through each halving once.

    A side is sampled once in each halving, up to the interval edge or halfway to the next sign change of the sample
    grid, whichever is nearer.

    The side ends earlier if a sample has the wrong sign, which is the opposite of the sign of f right next to the root
    on that side. Another root then lies between the root and that sample, so the side ends halfway to the sample.

    A side has either no samples, or at least 2 in consecutive halvings from halving 0 on.

    Each array marked "per side" below has 2 rows: row 0 is the left side of the root, and row 1 is the right side. A
    row has 1 value per halving, except in `first_wrong_sign_sample_distances`, where a row has 1 value in total.
    """

    # LOG2_OF_ZERO stands for log2(|f|) where f is exactly 0. It lies below the log2 of the smallest positive float,
    # -1074, and is finite, so that differences between 2 logarithms are finite too.
    LOG2_OF_ZERO = -1100.0

    log2_farther_edge_distance_in_dx: float  # distance to the farther interval edge, as log2(distance / dx)
    log2_distances_in_dx: np.ndarray  # one distance per halving, the same on both sides, as log2(distance / dx)
    log2_abs_fx: np.ndarray  # per side: log2(|f|) at each distance; LOG2_OF_ZERO where f is 0 or there is no sample
    is_sampled: np.ndarray  # per side: True where the halving has a sample
    is_start_in_interval: np.ndarray  # per side: True where the halving starts before the interval edge
    first_wrong_sign_sample_distances: np.ndarray  # per side: distance to the first sample with the wrong sign, or inf

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    @classmethod
    def _sample_side(
        cls, root: Root, function_sampler: FunctionSampler, *, side: int, distances: list[float], max_distance: float
    ) -> tuple[list[float], float]:
        """Return log2(|f|) at each distance on 1 side of the root, and the distance to a sample with the wrong sign.

        - With such a sample, the side ends halfway to it.
        - Without such a sample, the side ends at `max_distance`, and the returned distance is inf.

        A side with only 1 sample counts as a side without samples, because 1 sample doesn't show how |f| grows with the
        distance. If a sample on that side has the wrong sign, the distance to that sample is
        still returned.

        Args:
            root: The root at distance 0.
            function_sampler: Evaluates the function, and holds the edges of the interval that the samples stay in.
            side: -1 for the left side of the root, +1 for the right side.
            distances: The distances to sample at, in increasing order.
            max_distance: The distance from the root to the end of this side, unless a sample has the wrong sign.
        """
        fx_sign = side * root.deriv_sign  # the sign of f on this side, up to the next root
        log2_abs_fx = []
        first_wrong_sign_sample_distance = math.inf
        for distance in distances:
            if distance > max_distance:
                break
            # rounding can put a sample just outside the interval
            x = min(max(root.x + side * distance, function_sampler.x_min), function_sampler.x_max)
            fx = function_sampler.f(x)
            if fx * fx_sign < 0:
                first_wrong_sign_sample_distance = distance
                n_kept = sum(d <= 0.5 * distance for d in distances)
                log2_abs_fx = log2_abs_fx[:n_kept]
                break

            if fx == 0.0:
                log2_abs_fx.append(cls.LOG2_OF_ZERO)
            else:
                log2_abs_fx.append(math.log2(abs(fx)))

        if len(log2_abs_fx) >= 2:
            return log2_abs_fx, first_wrong_sign_sample_distance
        else:
            return [], first_wrong_sign_sample_distance

    # --------------------------------------------------------------------------
    #  Factory methods
    # --------------------------------------------------------------------------
    @classmethod
    def from_root(cls, root: Root, function_sampler: FunctionSampler, rng_seed: RngSeed, *, i_pass: int = 0) -> Self:
        """Sample the function around `root`, and return the samples.

        This method evaluates the function up to twice per halving, once on each side. Each sample lies at a random
        place within its halving, so that a pattern that repeats in every halving is not always sampled at the same
        place. `root` must be one of the roots of `function_sampler`.

        A caller can sample the same root several times; each time is a sampling pass, and `i_pass` is its index. With
        the same `rng_seed`, each index places the samples at different random places within their halvings.
        """
        # --- halvings ---------------------------
        dx = function_sampler.dx
        edge_distances = np.array([root.x - function_sampler.x_min, function_sampler.x_max - root.x])
        # a side shorter than dx gets the value 0, so that none of its halvings count as inside the interval
        log2_edge_distances_in_dx = np.log2(np.maximum(edge_distances / dx, 1.0))
        log2_farther_edge_distance_in_dx = float(np.max(log2_edge_distances_in_dx))
        halvings = np.arange(math.ceil(log2_farther_edge_distance_in_dx))

        # --- distances --------------------------
        # a root's seed depends on the root's own x, so the seed does not change when other roots are added to or
        # dropped from the analysis
        root_seed = rng_seed.get_derived_seed("root", root.x)
        rng_state = root_seed.get_derived_seed("samples_around_root", i_pass).new_rng_state()
        log2_distances_in_dx = halvings + np.array([rand_float64(rng_state) for _ in halvings])
        distances = (dx * np.exp2(log2_distances_in_dx)).tolist()

        # --- samples ----------------------------
        log2_abs_fx = np.full((2, len(halvings)), cls.LOG2_OF_ZERO)
        is_sampled = np.zeros((2, len(halvings)), dtype=bool)
        first_wrong_sign_sample_distances = np.full(2, np.inf)
        max_distances = np.minimum(0.5 * function_sampler.compute_nearest_sign_change_distances(root), edge_distances)
        for row, side in [(0, -1), (1, +1)]:
            side_log2_abs_fx, first_wrong_sign_sample_distances[row] = cls._sample_side(
                root, function_sampler, side=side, distances=distances, max_distance=float(max_distances[row])
            )
            log2_abs_fx[row, : len(side_log2_abs_fx)] = side_log2_abs_fx
            is_sampled[row, : len(side_log2_abs_fx)] = True

        return cls(
            log2_farther_edge_distance_in_dx=log2_farther_edge_distance_in_dx,
            log2_distances_in_dx=log2_distances_in_dx,
            log2_abs_fx=log2_abs_fx,
            is_sampled=is_sampled,
            is_start_in_interval=halvings < log2_edge_distances_in_dx[:, np.newaxis],
            first_wrong_sign_sample_distances=first_wrong_sign_sample_distances,
        )
