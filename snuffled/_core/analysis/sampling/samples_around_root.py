import math
from dataclasses import dataclass
from typing import Self

import numpy as np

from snuffled._core.models.root_analysis import Root
from snuffled._core.utils.log2_abs import compute_log2_abs
from snuffled._core.utils.rng import rand_float64
from snuffled._core.utils.rng_seed import RngSeed

from .function_sampler import FunctionSampler
from .median_point import MedianPoint


@dataclass(frozen=True, eq=False, kw_only=True)
class SamplesAroundRoot:
    """`SamplesAroundRoot` holds samples of |f| on both sides of a root, at distances from dx outward.

    The distances are split into ranges called halvings: halving k runs from 2**k * dx to 2**(k+1) * dx. A solver that
    halves its interval in every iteration passes through each halving once.

    The function is sampled in 1 or more passes, which differ only in the random places of the samples. In each pass, a
    side is sampled once in each halving, up to the first of:
      - the halving after the one that holds the far distance, which the caller of `from_root` chooses;
      - the interval edge;
      - halfway to the next sign change of the sample grid.

    The side ends earlier if a sample has the wrong sign, which is the opposite of the sign of f right next to the root
    on that side. Another root then lies between the root and that sample, so the side ends halfway to the sample.

    In each pass, a side has either no samples, or at least 2 in consecutive halvings from halving 0 on.

    Each side also has 1 sample exactly at the distance dx, and 1 exactly at the far distance.

    If a pass ends before the far distance, because another root or the interval edge is near, the far sample, which is
    the sample for the far distance, lies closer to the root. `_compute_far_sample_distance` says where, and why the
    pass that ends closest to the root decides.

    A side that has no samples in any pass doesn't get these 2 samples either.

    Each array marked "per side" below has an axis of length 2: index 0 is the left side of the root, and index 1 is
    the right side.
    """

    root_x: float
    dx: float
    log2_distances_in_dx: np.ndarray  # per pass and halving: log2(distance / dx), the same on both sides
    log2_abs_fx: np.ndarray  # per pass, side and halving: log2(|f|), or LOG2_OF_ZERO if f is 0 or there is no sample
    is_sampled: np.ndarray  # per pass, side and halving: True where the halving has a sample
    is_start_in_interval: np.ndarray  # per side and halving: True where the halving starts before the interval edge

    # These 2 arrays have 1 value per side. The value is LOG2_OF_ZERO if f is 0 or has the wrong sign there, or if the
    # side has no samples.
    log2_abs_fx_at_distance_dx: np.ndarray
    log2_abs_fx_at_far_sample: np.ndarray

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    def compute_median_point(self, *, side: int, max_distance: float) -> MedianPoint | None:
        """Return the medians over the samples of 1 side in all passes, up to `max_distance` from the root.

        The 2 samples at exact distances don't count. The result is None if no sample counts.

        Args:
            side: -1 for the left side of the root, +1 for the right side.
            max_distance: The largest distance to the root at which a sample counts.
        """
        i_side = (side + 1) // 2
        is_included = self.is_sampled[:, i_side] & (self.log2_distances_in_dx <= math.log2(max_distance / self.dx))
        return MedianPoint.from_points(
            log2_distances=self.log2_distances_in_dx[is_included] + math.log2(self.dx),
            log2_abs_fx=self.log2_abs_fx[:, i_side][is_included],
        )

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    @staticmethod
    def _sample_fx_times_expected_sign(
        root: Root, function_sampler: FunctionSampler, *, side: int, distance: float
    ) -> float:
        """Return |f| at `distance` from the root on 1 side, with a minus sign if f has the wrong sign there."""
        # rounding can put a sample just outside the interval
        x = min(max(root.x + side * distance, function_sampler.x_min), function_sampler.x_max)
        return side * root.deriv_sign * function_sampler.f(x)

    @classmethod
    def _sample_side(
        cls, root: Root, function_sampler: FunctionSampler, *, side: int, distances: list[float], max_distance: float
    ) -> list[float]:
        """Return |f| at each distance on 1 side of the root, in 1 pass.

        The side ends at `max_distance`, or earlier if a sample has the wrong sign: then the side ends halfway to the
        first such sample.

        The result has 1 value per distance up to the end of the side. It is empty if the side has only 1 sample,
        because 1 sample doesn't show how |f| grows with the distance.

        Args:
            root: The root at distance 0.
            function_sampler: Evaluates the function, and holds the edges of the interval that the samples stay in.
            side: -1 for the left side of the root, +1 for the right side.
            distances: The distances to sample at, in increasing order.
            max_distance: The distance from the root to the end of this side, unless a sample has the wrong sign.
        """
        abs_fx = []
        for distance in distances:
            if distance > max_distance:
                break
            fx_times_expected_sign = cls._sample_fx_times_expected_sign(
                root, function_sampler, side=side, distance=distance
            )
            if fx_times_expected_sign < 0:
                n_kept = sum(d <= 0.5 * distance for d in distances)
                abs_fx = abs_fx[:n_kept]
                break
            abs_fx.append(fx_times_expected_sign)

        if len(abs_fx) >= 2:
            return abs_fx
        else:
            return []

    @staticmethod
    def _compute_far_sample_distance(
        n_sampled_halvings_per_pass: np.ndarray, *, dx: float, far_distance: float
    ) -> float | None:
        """Return the distance for the far sample of 1 side, or None if no pass has samples on that side.

        The far sample is the sample at `far_distance`, or closer to the root if a pass ends before that distance. It
        must not lie behind another root, because |f| there says nothing about this root.

        The pass that ends closest to the root decides, because the passes can disagree about whether there is another
        root. A pass detects another root only if 1 of its samples has the wrong sign, which is the opposite of the sign
        of f right next to the root on that side. A pass can miss roots that lie between 2 of its samples.

        For example, if f has other roots at the distances 4e-5 and 8e-5, a pass with samples at 3.5e-5 and 9e-5 finds
        the same sign at both as right next to the root, because f changes sign twice between them.

        So a pass that reaches far doesn't prove that there is no other root on the way, but a pass that ends early
        because of a wrong sign proves that there is one.

        The far sample can still lie behind another root if all passes miss that root, which gets less likely with more
        passes.

        The result is `far_distance` if the pass that ends closest to the root has a sample in the halving that holds
        `far_distance`. If not, the result is the start of the last halving in which that pass has a sample.

        Args:
            n_sampled_halvings_per_pass: The number of halvings with a sample on this side, for each pass. A pass
                without samples has no last halving, so it doesn't count.
            dx: The distance at which halving 0 starts.
            far_distance: The distance for the far sample if no other root and no interval edge is near.
        """
        n_sampled_halvings_per_pass = n_sampled_halvings_per_pass[n_sampled_halvings_per_pass > 0]
        if len(n_sampled_halvings_per_pass) == 0:
            return None

        min_n_sampled_halvings = int(np.min(n_sampled_halvings_per_pass))
        # halvings are counted from 0, so the last halving with a sample has index min_n_sampled_halvings - 1; the
        # condition is True if that is the halving that holds far_distance, or a later one
        if min_n_sampled_halvings > math.log2(far_distance / dx):
            return far_distance
        else:
            return dx * 2.0 ** (min_n_sampled_halvings - 1)

    # --------------------------------------------------------------------------
    #  Factory methods
    # --------------------------------------------------------------------------
    @classmethod
    def from_root(
        cls, root: Root, function_sampler: FunctionSampler, rng_seed: RngSeed, *, n_passes: int, far_distance: float
    ) -> Self:
        """Sample the function around `root` in `n_passes` passes, and return the samples.

        Each sample of a pass lies at a random place within its halving, so that a pattern that repeats in every halving
        is not always sampled at the same place. `root` must be one of the roots of `function_sampler`.

        Each side that has samples also gets 1 sample at the distance dx and 1 at `far_distance`, or closer to the root
        if any pass with samples on that side ends before that distance. `far_distance` must be larger than dx. The
        samples of the passes continue 1 halving beyond the halving that holds `far_distance`.

        This method evaluates the function up to twice per halving and pass, once on each side, and up to 4 times more
        for the samples at exact distances.
        """
        dx = function_sampler.dx

        # --- halvings ---------------------------
        edge_distances = np.array([root.x - function_sampler.x_min, function_sampler.x_max - root.x])
        # a side shorter than dx gets the value 0, so that none of its halvings count as inside the interval
        log2_edge_distances_in_dx = np.log2(np.maximum(edge_distances / dx, 1.0))
        log2_far_distance_in_dx = math.log2(far_distance / dx)
        halvings = np.arange(min(math.ceil(np.max(log2_edge_distances_in_dx)), math.ceil(log2_far_distance_in_dx) + 1))

        # --- distances --------------------------
        # a root's seed depends on the root's own x, so the seed does not change when other roots are added to or
        # dropped from the analysis
        root_seed = rng_seed.get_derived_seed("root", root.x)
        log2_distances_in_dx = np.empty((n_passes, len(halvings)))
        for i_pass in range(n_passes):
            rng_state = root_seed.get_derived_seed("samples_around_root", i_pass).new_rng_state()
            log2_distances_in_dx[i_pass] = halvings + np.array([rand_float64(rng_state) for _ in halvings])
        distances_per_pass = (dx * np.exp2(log2_distances_in_dx)).tolist()

        # --- samples ----------------------------
        abs_fx = np.zeros((n_passes, 2, len(halvings)))
        is_sampled = np.zeros(abs_fx.shape, dtype=bool)
        abs_fx_at_distance_dx, abs_fx_at_far_sample = np.zeros(2), np.zeros(2)
        max_distances = np.minimum(0.5 * function_sampler.compute_nearest_sign_change_distances(root), edge_distances)
        for i_side, side in [(0, -1), (1, +1)]:
            for i_pass, distances in enumerate(distances_per_pass):
                side_abs_fx = cls._sample_side(
                    root, function_sampler, side=side, distances=distances, max_distance=float(max_distances[i_side])
                )
                abs_fx[i_pass, i_side, : len(side_abs_fx)] = side_abs_fx
                is_sampled[i_pass, i_side, : len(side_abs_fx)] = True

            # the far sample must not lie behind another root, even if only 1 of the passes detects that root
            far_sample_distance = cls._compute_far_sample_distance(
                np.sum(is_sampled[:, i_side], axis=1), dx=dx, far_distance=far_distance
            )
            if far_sample_distance is None:
                continue
            for abs_fx_at_distance, distance in [
                (abs_fx_at_distance_dx, dx),
                (abs_fx_at_far_sample, far_sample_distance),
            ]:
                fx_times_expected_sign = cls._sample_fx_times_expected_sign(
                    root, function_sampler, side=side, distance=distance
                )
                abs_fx_at_distance[i_side] = max(fx_times_expected_sign, 0.0)

        return cls(
            root_x=root.x,
            dx=dx,
            log2_distances_in_dx=log2_distances_in_dx,
            log2_abs_fx=compute_log2_abs(abs_fx),
            is_sampled=is_sampled,
            is_start_in_interval=halvings < log2_edge_distances_in_dx[:, np.newaxis],
            log2_abs_fx_at_distance_dx=compute_log2_abs(abs_fx_at_distance_dx),
            log2_abs_fx_at_far_sample=compute_log2_abs(abs_fx_at_far_sample),
        )
