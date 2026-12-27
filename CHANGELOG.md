# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added

### Changed

### Deprecated

### Removed

### Fixed

### Security

## 0.2.2 (2026-12-27)

### Added
- Restore `FunctionProperty.HIGH_DYNAMIC_RANGE`, which 0.2.1 had replaced, now measured at many scales

### Changed
- **Breaking:** Rename `RootProperty.DERIVATIVE_ZERO` to `RootProperty.FLAT` and `RootProperty.DERIVATIVE_INFINITE` to `RootProperty.STEEP`, and their values to `root_flat` and `root_steep`
- Change `RootProperty.DISCONTINUOUS` to how much of the function's movement in the neighborhood of a root happens within `dx` of the root
- Change every `RootProperty` score to describe the neighborhood of a root, which `FLAT` and `STEEP` also compare with the rest of the function
- Change `RootProperty.IRREGULAR` to level off more gradually as the irregularity gets stronger, up to 1.0
- Change `FunctionProperty.NON_MONOTONIC` to how often the function reverses direction, and how far compared to its size
- Change `FunctionProperty.NONLINEAR` to how far the function's movement is from that of a line, measured at many scales
- Change `FunctionProperty.FLAT_INTERVALS` to how much of the function is constant, measured at many scales
- Change `FunctionProperty.MANY_ZEROES` to how often the function has opposite signs at 2 random places, so that a narrow cluster of roots no longer raises it

### Removed
- Remove `FunctionProperty.DISCONTINUOUS`, because `FunctionProperty.NONLINEAR` now captures its effects

### Fixed
- Fix wrong `FunctionProperty` and `RootProperty` scores for functions with very large or very small values
- Fix `Snuffler.extract_all()` raising `ZeroDivisionError` for some functions on a wide interval

## 0.2.1 (2026-12-25)

### Changed
- **Breaking:** Replace `FunctionProperty.HIGH_DYNAMIC_RANGE` by `FunctionProperty.NONLINEAR`, a new score for how strongly nonlinear the function is
- Change `FunctionProperty.FLAT_INTERVALS` to the share of neighboring samples whose values can't be told apart
- Change `FunctionProperty.MANY_ZEROES` to be higher if the roots are clustered in a small part of the interval
- Change `FunctionProperty.NON_MONOTONIC` for functions that rise or fall in places by tiny amounts compared to their largest values

### Removed
- Remove the `rel_tol_scale` parameter of `Snuffler`

### Fixed
- Fix `FunctionProperty.FLAT_INTERVALS` being NaN for some functions that are 0 almost everywhere
- Fix `FunctionProperty.NON_MONOTONIC` being NaN for some functions that are 0 almost everywhere

## 0.2.0 (2026-12-24)

### Changed
- **Breaking:** Change every `RootProperty` score to describe the function around a root at all scales, not only at the scale of `dx`
- **Breaking:** Rename `RootProperty.ILL_BEHAVED` to `RootProperty.IRREGULAR`, and its value `root_ill_behaved` to `root_irregular`
- Change `FunctionProperty.DISCONTINUOUS` for functions such as noise
- Make `Snuffler.extract_all()` 2 to 4 times faster for functions with many roots

### Removed
- Remove the `n_root_samples` parameter of `Snuffler`
- Remove `Diagnostic.ALL_ROOTS_TOO_CLOSE_TO_EDGE`; roots near an interval edge are now analyzed too

### Fixed
- Fix `RootProperty` scores varying strongly with `seed` for a function that is exactly 0 on a stretch around a root

## 0.1.13 (2026-12-23)

### Added
- Add `Snuffler.extract_diagnostics()`, which extracts only the diagnostics and is usually several times faster than `Snuffler.extract_all()`

### Removed
- Remove `Snuffler.extract()` and `Snuffler.supported_properties()`; use `Snuffler.extract_all()` or `Snuffler.extract_diagnostics()`
- Remove `Snuffler.statistics()` and `PropertyExtractionStats`

### Fixed
- Fix a second call of `Snuffler.extract_all()` returning a different value for `FunctionProperty.DISCONTINUOUS`

## 0.1.12 (2026-12-06)

### Fixed
- Fix `Snuffler` raising `ZeroDivisionError`, or returning wrong values for `FunctionProperty.NON_MONOTONIC` and `FunctionProperty.FLAT_INTERVALS`, for a function whose values are all smaller than about 1e-148 in magnitude
- Fix `Snuffler` raising `ValueError` for every `RootProperty` of a function whose values near a root are within a few multiples of the smallest subnormal float

## 0.1.11 (2026-10-12)

### Changed
- **Breaking:** Make `Snuffler` raise `ValueError` for a `dx` below the float spacing at the largest of `abs(x_min)`, `abs(x_max)` and `x_max - x_min`
- Make `Snuffler.extract_all()` 8 to 30 times faster at default settings
- Change the results of `Snuffler` for a given `seed`, so that they differ from earlier versions

### Fixed
- Fix `Snuffler` reseeding Python's global `random` module
- Fix `Snuffler` keeping the analyzed function and its samples in memory until the process exits

## 0.1.10 (2026-10-10)

### Changed
- **Breaking:** Invert `Diagnostic.INTERVAL_NOT_BRACKETING_READY`, so that 1.0 means the interval is not ready for a bracketing solver
- **Breaking:** Make the `NamedArray` constructor raise `ValueError` when the number of values differs from the number of names, or when a name repeats

### Fixed
- Fix `Snuffler` printing messages to stdout during root finding
- Fix `Snuffler.extract()` rejecting property names given as plain strings

## 0.1.9 (2026-10-10)

### Added
- Add support for Python 3.15

### Removed
- Drop support for Python 3.11

## 0.1.8 (2026-07-12)

### Added
- `ALL_ROOTS_TOO_CLOSE_TO_EDGE` diagnostic — flags functions whose every root is too close to an interval edge to analyze reliably
- `NAN_VALUES_DETECTED` and `INF_VALUES_DETECTED` diagnostics — flag functions that return NaN or ±inf for some input

### Changed
- Sample-count parameters (`n_fun_samples`, `n_roots`, `n_root_samples`) below 10 now raise a clear `ValueError`

### Fixed
- `extract_all()` no longer crashes on functions with no root in the interval (e.g. `1 + x²`)
- `extract_all()` no longer crashes on flat / constant functions
- `extract_all()` no longer crashes on roots very close to an interval edge (such roots are excluded from analysis)
- `extract_all()` no longer crashes on NaN-returning functions; pole / ±inf functions now produce finite scores (previously NaN)
- `extract_all()` no longer crashes on all-zeros / zero-magnitude functions

## 0.1.7 (2026-07-11)

### Changed
- **breaking:** numba is now a required dependency (was the optional `snuffled[numba]` extra); pure-Python execution remains available for development via `NUMBA_DISABLE_JIT=1`

## 0.1.6 (2026-07-06)

### Security
- Releases now ship SLSA build provenance and a GitHub Release with the changelog excerpt

## 0.1.5 (2026-07-06)

### Added
- Package now ships type information (`py.typed`) for downstream type checkers
- PyPI classifiers (supported Python versions, typing, audience, topic)

### Changed
- Supported Python versions are now 3.11–3.14 (3.10 dropped, 3.14 added)
- Now requires numpy ≥ 2.0
- README badges and splash are now served from the repo / shields.io instead of gh-pages

### Fixed
- Fix broken splash screen CI job by committing a locally generated splash image

## 0.1.4 (2025-11-07)

### Changed
- Improve CI/CD pipeline for efficiency
- Improve splash screen setup
- Move to trunk-based development workflow with release branches

## 0.1.3 (2025-10-14)

### Changed
- Improve CI/CD pipeline for efficiency
- Improve splash screen setup

## 0.1.2 (2025-10-11)

### Added
- Add Change Log

### Changed
- Minor tweaks to CI/CD pipeline

## 0.1.1 (2025-09-06)

### Changed
- Minor tweaks to CI/CD pipeline

## 0.1.0 (2025-09-06)

### Added
- Initial feature-complete version
- Full test suite & automatic badge generation for README.md

### Changed
- Initial CI/CD pipeline
