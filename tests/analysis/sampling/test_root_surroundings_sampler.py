import math

import pytest

from snuffled._core.analysis.sampling import FunctionSampler, RootSurroundingsSampler
from snuffled._core.utils.rng_seed import RngSeed

_FAR_DISTANCE = 1e-5


@pytest.mark.parametrize(
    "n_fun_samples, n_function_roots, expected_n_passes_per_root",
    [
        (100, 1, 1),  # every root gets at least 1 pass
        (1000, 1, 2),
        (10_000, 1, 20),
        (10_000, 3, 7),  # the 20 passes are divided over 3 roots, and the result is rounded up
        (1000, 3, 1),
    ],
)
def test_root_surroundings_sampler_n_passes(n_fun_samples: int, n_function_roots: int, expected_n_passes_per_root: int):
    """The number of sampling passes follows from the number of function samples and of roots."""
    # --- arrange ----------------------
    function_sampler = FunctionSampler(
        n_roots=100,
        fun=lambda x: math.sin(n_function_roots * math.pi * (x - 0.01) / 2),
        x_min=-0.9,
        x_max=0.9,
        dx=1e-10,
        rng_seed=RngSeed(42),
        n_fun_samples=n_fun_samples,
    )

    # --- act --------------------------
    samples_per_root = RootSurroundingsSampler(
        function_sampler, RngSeed(43), far_distance=_FAR_DISTANCE
    ).samples_per_root

    # --- assert -----------------------
    assert [samples.root_x for samples in samples_per_root] == [root.x for root in function_sampler.roots]
    assert len(samples_per_root) == n_function_roots
    assert all(len(samples.log2_distances_in_dx) == expected_n_passes_per_root for samples in samples_per_root)


def test_root_surroundings_sampler_without_roots():
    """A function without roots gives an empty list."""
    # --- arrange ----------------------
    function_sampler = FunctionSampler(
        lambda x: 1 + x * x, x_min=-1.0, x_max=1.0, dx=1e-10, rng_seed=RngSeed(42), n_fun_samples=1000, n_roots=100
    )

    # --- act / assert -----------------
    root_surroundings_sampler = RootSurroundingsSampler(function_sampler, RngSeed(43), far_distance=_FAR_DISTANCE)
    assert root_surroundings_sampler.samples_per_root == []


def test_root_surroundings_sampler_samples_once():
    """A second use of the samples doesn't evaluate the function again."""
    # --- arrange ----------------------
    function_sampler = FunctionSampler(
        lambda x: x, x_min=-1.0, x_max=1.0, dx=1e-10, rng_seed=RngSeed(42), n_fun_samples=1000, n_roots=100
    )
    root_surroundings_sampler = RootSurroundingsSampler(function_sampler, RngSeed(43), far_distance=_FAR_DISTANCE)

    # --- act --------------------------
    first_samples = root_surroundings_sampler.samples_per_root
    n_evaluations = len(function_sampler.function_cache())
    second_samples = root_surroundings_sampler.samples_per_root

    # --- assert -----------------------
    assert second_samples is first_samples
    assert len(function_sampler.function_cache()) == n_evaluations
