# How the root scores are computed

snuffled gives a function 1 root score per member of `RootProperty`. Each score lies between 0 and 1. It covers 1 property that makes roots harder to find, and says how strongly the function shows that property close to its roots:

| Score | Property |
|---|---|
| `IRREGULAR` | `\|f\|` grows irregularly with the distance to the root |
| `FLAT` | f is flat at the root |
| `STEEP` | f is steep at the root |
| `DISCONTINUOUS` | f looks like a step or a pole at the root |
| `ASYMMETRIC` | `\|f\|` differs between the 2 sides of the root |

## 1. The idea

A solver narrows down a root from the full interval `[x_min, x_max]` to a width of `dx`; all 3 values are arguments of `Snuffler`. A solver that halves its interval in every iteration evaluates the function at every scale in between, where a scale is a range of distances to the root that spans a factor of 2. It spends 1 iteration on each scale.

The root scores describe the scales close to the root. With `width = x_max - x_min`, the **neighborhood** of a root runs from a distance of `dx` up to a distance of `sqrt(dx * width)`, which this page calls the **boundary**.

On a logarithmic axis, the boundary lies halfway between `dx` and the width, so a solver that halves its interval spends about half of its iterations in the neighborhood. What the function does farther out says little about the root itself, so most scores ignore it.

`FLAT` and `STEEP` are the exception. Half of each score compares the neighborhood with the rest of the function, because a root can look like a line up close, and still be much flatter or steeper than f is elsewhere.

A solver that halves its interval spends 1 iteration on each scale, so most scores measure at **how many scales** in the neighborhood the function shows the property.

The distances to the root are split into **halvings**: halving `k` runs from `2**k * dx` to `2**(k+1) * dx`. Within the neighborhood, every score except `DISCONTINUOUS` is the average, over the halvings, of how strongly the function shows the property there.

Every halving counts equally, so **most of the weight of such an average lies close to the root**. Only `IRREGULAR` leaves out a halving: the one closest to the root.

On `[-1, 1]` with `dx = 1e-9`, the neighborhood ends at a distance of about `4.5e-5`, and holds about 15 of the 30 halvings between `dx` and the interval edge.

## 2. Samples around a root

snuffled looks for a root wherever f changes sign between 2 neighboring samples that it takes across the whole interval. A root at which f touches 0 without changing sign, such as that of the parabola `x * x`, is therefore not analyzed.

Each root is sampled **once per halving on each side**. The samples continue 1 halving beyond the halving that holds the boundary, but a score counts only the halvings inside the neighborhood.

The sample in that extra halving can still affect a score. How strongly the function shows a property in a halving is judged with the samples in the 2 neighboring halvings too, and 1 of the neighbors of the last halving inside the neighborhood lies beyond the neighborhood.

Each sample lies at a random place within the halving, so that a pattern that repeats in every halving is not always sampled at the same place. Both sides use the same distances, so that their values can be compared.

Sampling a root once per halving on each side is 1 **pass**. snuffled makes 1 or more passes per root, each at other random places, and averages the scores of all passes. More passes make a score vary less with the `seed` argument of `Snuffler`, which determines the random places, but don't change what the score measures.

The number of passes follows from the `n_fun_samples` argument of `Snuffler`, which is the number of samples across the whole interval. Each root gets `n_fun_samples / (500 * number of roots)` passes, rounded up to a whole number. With `n_fun_samples=10_000`:

- **a single root** gets 20 passes;
- **with 20 or more roots**, each root gets 1 pass.

A side ends at the first of:

- the interval edge;
- halfway to the nearest other sign change of f on that side, as found in the samples that snuffled takes across the whole interval;
- halfway to the nearest sample around the root at which f has a different sign than right next to the root on that side, because another root then lies between the root and that sample.

A side with only 1 sample counts as a side without samples, because 1 sample doesn't show how the function grows.

Each side also gets **2 samples at exact distances**: 1 at `dx`, and 1 at the boundary. `STEEP` and `DISCONTINUOUS` compare `|f|` at these 2 distances.

The sample at the boundary must not lie behind another root, because `|f|` there says nothing about this root.

So **if a side ends before the boundary in any pass**, the sample at the boundary on that side moves closer to the root. It then lies at the start of a halving: the last one with a sample in the pass that ends closest to the root on that side. A pass without samples on that side doesn't count.

The pass that ends closest to the root decides, because a pass can miss another root:

- **A pass detects another root only if f has a different sign at 1 of its samples** than right next to the root on that side.

  For example, if the next roots lie at the distances `4e-5` and `8e-5`, a pass with samples at `3.5e-5` and `9e-5` finds the same sign at both as right next to the root, because f changes sign twice between them. The pass then continues.
- **So a pass that gets far doesn't prove that there is no other root on the way,** but a pass that ends early because of a different sign proves that there is one.

If the pass that gets farthest determined the place of the sample at the boundary, a narrow cluster of roots could look like a pole, although f is continuous.

The sample at the boundary would then often lie behind another root, at a place where f has a different sign. `|f|` counts as 0 there, so `|f|` would seem to fall to 0 as the distance grows.

The sample at the boundary can still lie behind another root if all passes miss that root. That is rare, and gets rarer with more passes.

For a function with a little noise, using the pass that ends closest to the root can make the root look more like a step. The noise makes f change sign at many places close to the root, so at least 1 pass often ends just beyond `dx`.

The sample at the boundary then lies close to the sample at `dx`, so `|f|` is about equally large at both, as it is for a step.

The **rest of the function** is described by random parts of the whole interval: both ends of each part lie at random places.

## 3. The exponent

Close to a root, many functions behave like a power of the distance: `|f|` grows as `distance**p`.

In each halving, the **exponent** `p` is the slope of `log2(|f|)` against `log2(distance)`, taken between the samples in the previous and the next halving. The first and last sample of a side have only 1 neighbor, so there the slope is taken between the sample itself and that neighbor.

| Exponent | The function looks like |
|---|---|
| `p > 1` | a flat root, such as `x**3` |
| `p = 1` | a line |
| `0 < p < 1` | a steep root, such as the cube root of `x` |
| `p = 0` | a step |
| `p < 0` | a pole, such as `1/x` |

Where f is exactly 0 at the nearer of the 2 samples that the slope is taken between, the exponent is infinite, so a stretch of zeros counts as infinitely flat.

## 4. The value of each property

**Flatness and steepness** follow from an exponent:

- the flatness is `1 - 1/p` for `p > 1`, and 0 otherwise;
- the steepness is `1 - p`, limited to values from 0 to 1.

**`FLAT`** averages 2 parts on each side of the root:

- `flat_locally` is the average flatness over the halvings in the neighborhood.
- `flat_globally` is the flatness of a single exponent, which says how `|f|` grows from the neighborhood to the rest of the function on that side. That exponent is the slope, again of `log2(|f|)` against `log2(distance)`, between 2 points:
  - the **near point** has the median distance and the median `|f|` of the samples in the neighborhood, over all passes;
  - the **typical point** has the median distance and the median `|f|` of the ends of the random parts that lie on that side, beyond the boundary.

If a root lies so close to the interval edge that no random part ends on that side, the side has no typical point. Then only `flat_locally` counts.

**`STEEP`** averages `steep_locally` and `steep_globally`, which use the steepness in the same way. The average is then multiplied by `1 - min(r, 1)`, where `r` is `|f|` at the distance `dx`, divided by `|f|` at the boundary. Without that factor, a step, for which `r` is 1, would also count as an infinitely steep root.

**`DISCONTINUOUS`** follows from the same ratio `r` on each side of the root. The ratio says how much of the movement of f between the root and the boundary happens within a distance of `dx`. The value of a side is `r / (1 + r)`:

| `r` | Value | The function looks like |
|---|---|---|
| close to 0 | close to 0 | a line, or anything else that moves mostly beyond `dx` |
| 1 | 0.5 | a step, which has moved completely within `dx` |
| above 1 | up to 1 | a pole, whose `\|f\|` falls with the distance |

If f has a different sign at the distance `dx` or at the boundary than right next to the root on that side, `|f|` counts as 0 at that distance, because another root then lies in between.

If `|f|` is 0 at both distances, `r` is 0, so that a stretch of zeros is not a step.

**`IRREGULAR`** compares each sample with the 2 samples next to it on the same side.

On a plot of `log2(|f|)` against `log2(distance)`, the irregularity of a halving follows from `d`, the vertical distance between its sample and the straight line through those 2 neighbors.

The irregularity is `d / (d + 1)`, so it is 0.5 where `|f|` differs by a factor of 2 from its value on the line, and approaches 1 as that factor grows.

A power of the distance is a straight line on that plot, so its irregularity is 0.

The irregularity is also 0 where f is exactly 0 at any of the 3 samples, and at the last sample of a side, which has only 1 neighbor. The first sample of a side has only 1 neighbor too, but its halving doesn't count in the score.

**`ASYMMETRIC`** compares the 2 sides.

With `d` the absolute difference between their values of `log2(|f|)`, the asymmetry of a halving is `d / (d + 8)`, so it is 0.5 where `|f|` on one side is `2**8` times `|f|` on the other. The asymmetry is 0 where a side has no sample.

## 5. From values to scores

The score of 1 root averages the values:

- **Over the sides:** in each halving, only the sides on which that halving starts inside the interval count. So if a root lies close to an interval edge, the side toward the farther edge counts for more. The asymmetry needs both sides, so it is 0 beyond the nearer edge.
- **Over the halvings:** the average covers the halvings in the neighborhood of the root.
  - `DISCONTINUOUS` has only 1 value per side, which counts in each of these halvings.
  - `IRREGULAR` leaves out the halving closest to the root, because the irregularity compares a sample with its neighbors on both sides, and no sample lies between that halving and the root. If that halving counted as 0, no function could reach a score of 1.
  - The boundary usually lies inside a halving. The weight of that halving is the fraction of it that lies inside the neighborhood.
  - On a side that ends before the interval edge, the flatness, steepness and irregularity beyond the end of that side count as 0, because the points there lie closer to another root.
- **Over the passes:** the average covers all passes around that root.

The score of the function is the average over its roots.

**`DISCONTINUOUS` is then multiplied by 1 minus the score for `IRREGULAR`.**

If `|f|` goes up and down by large factors at every distance from a root, it is about as large at `dx` as at the boundary, as for a step. Without the correction, such a function would score high on both.

If the function has more roots than the `n_roots` argument of `Snuffler`, a random subset of that size is analyzed. Without roots, every score is 0, and `Diagnostic.NO_ZEROS_DETECTED` flags this case.

## 6. Examples

These are the average scores over 40 seeds on `[-1, 1]` with `dx = 1e-9`, at the default settings of `Snuffler`. Every function has its root at `x = 0`, and its value there is set to 0, also for `1/x`. In the table, `x**p` stands for `sign(x) * abs(x)**p`.

| Function | `IRREGULAR` | `FLAT` | `STEEP` | `DISCONTINUOUS` | `ASYMMETRIC` |
|---|---|---|---|---|---|
| `x` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `x**3` | 0.00 | 0.67 | 0.00 | 0.00 | 0.00 |
| `x**9` | 0.00 | 0.89 | 0.00 | 0.00 | 0.00 |
| `x**3 + 1e-12 * x` | 0.05 | 0.46 | 0.00 | 0.00 | 0.00 |
| `x**3 + 1e-6 * x` | 0.00 | 0.23 | 0.00 | 0.00 | 0.00 |
| `x`, but 0 for `abs(x) < 1e-6` | 0.00 | 0.86 | 0.00 | 0.00 | 0.01 |
| `x**(1/3)` | 0.00 | 0.00 | 0.65 | 0.03 | 0.00 |
| `x**(1/30)` | 0.00 | 0.00 | 0.29 | 0.41 | 0.00 |
| `sign(x)` | 0.00 | 0.00 | 0.00 | 0.50 | 0.00 |
| `x + 1e-6 * sign(x)` | 0.03 | 0.00 | 0.37 | 0.02 | 0.00 |
| `x + 1e-3 * sign(x)` | 0.00 | 0.00 | 0.03 | 0.49 | 0.00 |
| `tanh(1e3 * x)` | 0.00 | 0.00 | 0.21 | 0.00 | 0.00 |
| `tanh(1e6 * x)` | 0.03 | 0.00 | 0.62 | 0.00 | 0.00 |
| `tanh(1e10 * x)` | 0.00 | 0.00 | 0.00 | 0.50 | 0.00 |
| `1/x` | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 |
| `x` for `x < 0`, `10 * x` for `x >= 0` | 0.00 | 0.00 | 0.00 | 0.00 | 0.29 |
| `x` for `x < 0`, `x**3` for `x >= 0` | 0.00 | 0.33 | 0.00 | 0.00 | 0.84 |
| `x * (1 + sin(2 * pi * log10(abs(x))) / 2)` | 0.33 | 0.06 | 0.15 | 0.00 | 0.00 |
| `x * (1 + 0.9 * sin(1000 * x))` | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 |

A function that shows a property only at some distances scores lower than a function that shows it at every distance:

- **`x**3 + 1e-12 * x`** is a line very close to the root, and a cubic farther out. Within the neighborhood, it is flat only in the halvings in which the cubic dominates. Its root is also flat compared with the rest of the function.
- **`x + 1e-3 * sign(x)`** makes nearly all of its movement between the root and the boundary within a distance of `dx`, so it scores close to a pure step.
- **`x + 1e-6 * sign(x)`** has a smaller step: f moves much more between `dx` and the boundary than within `dx`, so it counts mostly as steep.
- **`tanh(1e6 * x)`** has a steep part with a width of about `1e-6`, which is much wider than `dx`, so it is steep.
- **`tanh(1e10 * x)`** has a steep part that is narrower than `dx`, so a solver can't tell it from a step, and it scores as a step.

A very steep power is partly steep and partly a step: at the distance `dx`, **`x**(1/30)`** already has 70% of the value that it has at the boundary.

Some functions look like a line in the whole neighborhood, but behave differently farther out:

- **`x**3 + 1e-6 * x`** becomes a cubic only farther out, and its root is flat compared with that cubic.
- **`tanh(1e3 * x)`** is nearly constant beyond `1e-3`, and its root is steep compared with that constant part.
- **`x * (1 + 0.9 * sin(1000 * x))`** oscillates farther out, but its size keeps growing like that of a line, so it is neither flat nor steep.

An irregular root can score on `FLAT` and `STEEP` too, although it is neither on average: **`x * (1 + sin(2 * pi * log10(abs(x))) / 2)`** is flatter than a line in some halvings, and steeper in others.
