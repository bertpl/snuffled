import math
from collections.abc import Callable
from functools import cached_property
from typing import overload

import numpy as np

from snuffled._core.models.root_analysis import Root
from snuffled._core.utils.constants import EPS, FX_CLIP, SMALLEST_NORMAL_FLOAT
from snuffled._core.utils.math import smooth_sign_array
from snuffled._core.utils.rng import sample_without_replacement
from snuffled._core.utils.rng_seed import RngSeed
from snuffled._core.utils.root_finding import find_odd_root
from snuffled._core.utils.sampling import multi_scale_samples
from snuffled._core.utils.validation import require_min_n_samples


class FunctionSampler:
    """Class holding (cached) data related to a specific function, shared across different analyses.

    All the following classes make use of this class to access the data they need for their analyses:
      - FunctionAnalyser
      - RootsAnalyser
      - DiagnosticAnalyser.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(
        self,
        fun: Callable[[float], float],
        x_min: float,
        x_max: float,
        dx: float,
        rng_seed: RngSeed,
        n_fun_samples: int,
        n_roots: int,
        rel_tol_scale: float = 10.0,
    ) -> None:
        """Set up the sampling of `fun` on [x_min, x_max].

        Raises:
            ValueError: If `n_fun_samples` or `n_roots` is below `MIN_USEFUL_N_SAMPLES`, or if `dx` is below
                the spacing between adjacent floats at the largest of |x_min|, |x_max| and x_max - x_min.
        """
        # --- validation -------------------------
        require_min_n_samples("n_fun_samples", n_fun_samples)
        require_min_n_samples("n_roots", n_roots)
        # a dx below this float spacing makes the sample grid repeat x values; the interval width is included
        # because the grid sums its steps as offsets from x_min, and those offsets reach x_max - x_min
        min_dx = float(np.spacing(max(abs(x_min), abs(x_max), x_max - x_min)))
        if dx < min_dx:
            raise ValueError(
                f"dx must be >= {min_dx}, the spacing between adjacent floats at max(|x_min|, |x_max|, x_max - x_min); "
                f"got {dx}"
            )

        # --- randomization ----------------------
        # the grid is always drawn before the root subset, because finding candidate roots needs the
        # function's values on the grid, and each is drawn once; so both draws share 1 state
        self._rng_state = rng_seed.get_derived_seed("function_sampler").new_rng_state()

        # --- function properties ----------------
        self._fun = fun
        self.x_min = x_min
        self.x_max = x_max

        # --- settings ---------------------------
        self.dx = dx
        self.n_fun_samples = n_fun_samples
        self.n_roots = n_roots
        self.rel_tol = EPS * rel_tol_scale

        # --- cache ------------------------------
        self._fun_cache: dict[float, float] = {}

        # --- non-finite tracking ----------------
        # each flag is True once the function has returned NaN / +-inf for any point sampled so far
        self.saw_nan = False
        self.saw_inf = False

    # --------------------------------------------------------------------------
    #  Low-level generic functionality
    # --------------------------------------------------------------------------
    @overload
    def f(self, x: float) -> float: ...
    @overload
    def f(self, x: list[float]) -> list[float]: ...
    def f(self, x: float | list[float]) -> float | list[float]:
        # simple cached version of fun(x), without size limit (and simpler than lru_cache, so less overhead)
        if isinstance(x, list):
            # --- get MULTIPLE f(x) values -------
            fx_values = []
            for single_x in x:
                if not (self.x_min <= single_x <= self.x_max):
                    raise ValueError(f"x={single_x} is out of bounds [{self.x_min}, {self.x_max}]")
                if single_x not in self._fun_cache:
                    self._fun_cache[single_x] = fx = self._eval(single_x)
                else:
                    fx = self._fun_cache[single_x]
                fx_values.append(fx)
            return fx_values
        else:
            # --- get SINGLE f(x) values ---------
            if x in self._fun_cache:
                return self._fun_cache[x]
            elif self.x_min <= x <= self.x_max:
                fx = self._eval(x)
                self._fun_cache[x] = fx
                return fx
            else:
                raise ValueError(f"x={x} is out of bounds [{self.x_min}, {self.x_max}]")

    def _eval(self, x: float) -> float:
        """Evaluate fun(x), sanitizing non-finite results so no NaN / +-inf reaches the analysis kernels.

        - NaN becomes FX_CLIP, and sets saw_nan: per the NAN_VALUES_DETECTED contract, all other metrics are then
          unspecified. FX_CLIP replaces NaN, not 0.0, because MAX_ZERO_WIDTH could then report a region of NaN as a
          region where f is exactly 0. The value is immaterial otherwise.
        - +-inf becomes sign * FX_CLIP, and sets saw_inf.
        - Finite magnitudes above FX_CLIP are clipped too, for arithmetic safety, without setting a flag.
        """
        raw = float(self._fun(x))
        if math.isnan(raw):
            self.saw_nan = True
            return FX_CLIP
        elif math.isinf(raw):
            self.saw_inf = True
            return math.copysign(FX_CLIP, raw)
        elif abs(raw) > FX_CLIP:
            return math.copysign(FX_CLIP, raw)
        else:
            return raw

    def sample_grid_and_find_roots(self) -> None:
        """Evaluate the function on every point of x_values, and find its roots.

        Only the first call does any work, because `fx_values` and `roots` are cached.
        """
        _ = self.fx_values
        _ = self.roots

    @cached_property
    def x_values(self) -> np.ndarray:
        """Returns an array of x-values in [x_min, x_max] that we use to sample the function and infer its properties.

        This is based on the multi_scale_samples function and does not include any other cached x-values resulting
        from other calls to .f(.).
        """
        return multi_scale_samples(
            x_min=self.x_min,
            x_max=self.x_max,
            dx_min=self.dx,
            n=self.n_fun_samples,
            rng_state=self._rng_state,
        )

    @cached_property
    def fx_values(self) -> np.ndarray:
        """Each element is f(x) at the corresponding entry of x_values."""
        return np.array(self.f(list(self.x_values)), dtype=np.float64)

    def function_cache(self) -> list[tuple[float, float]]:
        """Returns contents of the function cache as a list of (x, f(x))-tuples.

        Note that function_cache() might return more information than .x_values and .fx_values, since those properties
        only hold information related to the initial multiscale sampling.
        """
        return list(self._fun_cache.items())

    @cached_property
    def fx_diff_values(self) -> np.ndarray:
        """Each element is the difference between 2 consecutive fx_values, so the array is 1 shorter than fx_values."""
        return np.diff(self.fx_values)

    @cached_property
    def robust_estimated_fx_max(self) -> float:
        """Robust, approximate estimate of max(f(x)), not susceptible to single-sample outliers.

        Such outliers might arise in certain corner cases.

        NOTE: this value is not guaranteed to be equal or larger than abs(f(x)), but should provide a reasonable
              estimate under most regular circumstances.
        """
        q = 1 - (1 / math.sqrt(self.n_fun_samples))
        return (1 / q) * float(np.quantile(abs(self.fx_values), q))

    # --------------------------------------------------------------------------
    #  Specialized - Tolerances
    # --------------------------------------------------------------------------
    @cached_property
    def tol_array_local(self) -> np.ndarray:
        """Return (n_fun_samples,)-sized array with absolute (>0) LOCAL tolerance values.

        These represent the tolerance wrt numerical rounding errors on a LOCAL per-sample basis, i.e. computed
        based on the magnitude of each f(x) sample; a magnitude below SMALLEST_NORMAL_FLOAT is raised to
        SMALLEST_NORMAL_FLOAT, because below it the float spacing stops shrinking, while rel_tol*|f(x)| keeps
        shrinking and rounds to 0 for most subnormal f(x) samples.
        """
        return self.rel_tol * np.maximum(abs(self.fx_values), SMALLEST_NORMAL_FLOAT)

    @cached_property
    def tol_array_global(self) -> np.ndarray:
        """Return (n_fun_samples,)-sized array with absolute (>0) GLOBAL tolerance values.

        These represent the tolerance wrt numerical rounding errors on a GLOBAL basis, i.e. computed based on the
        overall (~maximum) magnitude of f(x), raised to SMALLEST_NORMAL_FLOAT if it is smaller, so that the tolerance
        does not shrink below the float spacing when all f(x) values are subnormal.  This is a constant array.
        """
        return np.full(self.n_fun_samples, self.rel_tol * max(self.robust_estimated_fx_max, SMALLEST_NORMAL_FLOAT))

    @property
    def is_fx_indistinguishable_from_next(self) -> np.ndarray:
        """Each element is True if 2 consecutive fx_values can't be told apart; the array is 1 shorter than fx_values.

        Values can't be told apart if they differ by no more than the sum of their tolerances in `tol_array_local`,
        because rounding errors alone can cause such a difference.
        """
        return np.abs(self.fx_diff_values) <= self.tol_array_local[:-1] + self.tol_array_local[1:]

    @cached_property
    def fx_diff_smooth_sign(self) -> np.ndarray:
        """Return an array with elements in [-1,+1] representing a more nuanced np.sign(np.diff(fx_values)).

        Local and global tolerances are used to determine the threshold around which differences transition
        (smoothly) from 0 to 1 or 0 to -1.

        See also smooth_sign().
        """
        # determine inner_tol, outer_tol
        tol_global = self.tol_array_global
        tol_local = self.tol_array_local

        inner_tol = np.minimum(tol_local, tol_global)  # make sure inner_tol[i] is the smallest of both tolerances
        outer_tol = np.maximum(tol_local, tol_global)  # make sure outer_tol[i] is the largest of both tolerances

        # reduce to size n-1 from size n  (take sum)
        inner_tol = inner_tol[1:] + inner_tol[:-1]  # take sum of both tolerances
        outer_tol = outer_tol[1:] + outer_tol[:-1]  # take sum of both tolerances

        # compute smooth_sign
        return smooth_sign_array(
            x=self.fx_diff_values,
            inner_tol=inner_tol,
            outer_tol=outer_tol,
        )

    # --------------------------------------------------------------------------
    #  Specialized - Roots
    # --------------------------------------------------------------------------
    @cached_property
    def candidate_root_intervals(self) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Return a list of 'root intervals' and 'non-root intervals' for root finding.

        The root intervals serve as candidates (but potentially too many) for root finding.

        Returns:
            Tuple (root_intervals, non_root_intervals) of 2 lists of (x_left, x_right)-tuples. Each tuple spans 2
            consecutive nonzero samples. root_intervals holds the intervals whose endpoints differ in sign;
            non_root_intervals holds those whose endpoints have the same sign.
        """
        # multi-scale samples as (x, fx)-tuples
        samples = list(zip(self.x_values, self.fx_values))

        # remove 0-valued samples, we are looking for strict sign flips
        samples = [(x, fx) for x, fx in samples if (fx != 0.0)]

        # split in root- and non-root-intervals
        root_intervals = []
        non_root_intervals = []
        for (x_left, fx_left), (x_right, fx_right) in zip(samples[:-1], samples[1:]):
            if np.sign(fx_left) != np.sign(fx_right):
                # sign flip
                root_intervals.append((x_left, x_right))
            else:
                # no sign flip
                non_root_intervals.append((x_left, x_right))

        # we're done
        return root_intervals, non_root_intervals

    @cached_property
    def roots(self) -> list[Root]:
        """Return the root found in each of at most 'n_roots' root intervals; each root has deriv_sign != 0."""
        roots, _ = self._root_search_result
        return roots

    @cached_property
    def grid_and_root_search_samples(self) -> list[tuple[float, float]]:
        """Each (x, f(x))-tuple is a sample of the sample grid or of the root search.

        The samples that other analyses take are never included, whichever analyses have already run.
        """
        _, samples = self._root_search_result
        return samples

    def compute_sign_change_distances(self, root: Root) -> np.ndarray:
        """Return the distances from `root` to the next sign change of the sample grid on its left and on its right.

        A distance is inf if there is no other sign change on that side. `root` must be one of `roots`. For a root that
        is not in `roots`, the distance could be that to the root's own sign change.
        """
        offsets = self._sign_change_positions - root.x
        return np.array([np.min(distances[distances > 0], initial=np.inf) for distances in (-offsets, offsets)])

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    @cached_property
    def _root_search_result(self) -> tuple[list[Root], list[tuple[float, float]]]:
        """Search the roots, and return them with all (x, f(x)) samples taken by the end of the search.

        Every analysis that samples the function elsewhere starts from the roots, so at the end of the search the
        function cache holds only the samples of the grid and of the search itself.
        """
        root_intervals, _ = self.candidate_root_intervals
        roots = [
            find_odd_root(
                fun=self.f,
                x_min=x_min,
                x_max=x_max,
                dx_min=(EPS * EPS) * (self.x_max - self.x_min),
            )
            for x_min, x_max in [root_intervals[i] for i in self._analyzed_interval_indices]
        ]
        return roots, self.function_cache()

    @cached_property
    def _analyzed_interval_indices(self) -> list[int]:
        """Return the indices of the root intervals in which `roots` searches, in increasing order.

        The searched intervals are all root intervals of `candidate_root_intervals`, or a random subset of 'n_roots' of
        them if there are more than 'n_roots'.
        """
        root_intervals, _ = self.candidate_root_intervals
        if len(root_intervals) > self.n_roots:
            return sorted(sample_without_replacement(self._rng_state, 0, len(root_intervals), self.n_roots).tolist())
        else:
            return list(range(len(root_intervals)))

    @cached_property
    def _sign_change_positions(self) -> np.ndarray:
        """Return 1 position per root interval: its root if `roots` holds it, and the middle of the interval if not."""
        root_intervals, _ = self.candidate_root_intervals
        positions = np.array([0.5 * (x_left + x_right) for x_left, x_right in root_intervals])
        for i, root in zip(self._analyzed_interval_indices, self.roots):
            positions[i] = root.x
        return positions
