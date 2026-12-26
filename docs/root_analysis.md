# How the root scores are computed

snuffled gives a function 1 root score per member of `RootProperty`. Each score lies between 0 and 1. It covers 1 property that makes roots harder to find, and says how strongly the function shows that property close to its roots:

| Score | Property |
|---|---|
| `IRREGULAR` | `\|f\|` grows irregularly with the distance to the root |
| `DERIVATIVE_ZERO` | f is flat around the root |
| `DERIVATIVE_INFINITE` | f is steep around the root |
| `DISCONTINUOUS` | f looks like a step or a pole at the root |
| `ASYMMETRIC` | `\|f\|` differs between the 2 sides of the root |

## 1. The idea

A solver narrows down a root from the full interval `[x_min, x_max]` to a width of `dx`; all 3 values are arguments of `Snuffler`. A solver that halves its interval in every iteration evaluates the function at every scale in between, where a scale is a range of distances to the root that spans a factor of 2. It spends 1 iteration on each scale.

The root scores describe only the scales close to the root. With `width = x_max - x_min`, the **neighborhood** of a root runs from a distance of `dx` up to a distance of `sqrt(dx * width)`.

On a logarithmic axis, `sqrt(dx * width)` lies halfway between `dx` and the width, so a solver that halves its interval spends about half of its iterations in the neighborhood. What the function does farther out doesn't count, because it says little about the root itself.

A score therefore measures at **how many scales in the neighborhood** the function shows the property.

The distances to the root are split into **halvings**: halving `k` runs from `2**k * dx` to `2**(k+1) * dx`. A score is the average, over the halvings in the neighborhood, of how strongly the function shows the property there.

Every halving counts equally, so **most of a score's weight lies close to the root**.

On `[-1, 1]` with `dx = 1e-9`, the neighborhood ends at a distance of about `4.5e-5`, and holds about 15 of the 30 halvings between `dx` and the interval edge.

## 2. Samples around a root

snuffled looks for a root wherever f changes sign between 2 neighboring samples that it takes across the whole interval. A root at which f touches 0 without changing sign, such as that of the parabola `x * x`, is therefore not analyzed.

Each root is sampled **once per halving on each side**. The samples continue beyond the neighborhood, but a score counts only the halvings inside it.

The nearest sample beyond the neighborhood can still affect a score. How strongly the function shows a property in a halving is judged with the samples in the 2 neighboring halvings too, and 1 of the neighbors of the last halving inside the neighborhood lies beyond the neighborhood.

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

## 4. The strength of each property

The **strength** says how strongly the function shows a property in 1 halving, from 0 to 1. Every strength except that of `ASYMMETRIC` is computed separately for each side of the root.

**`DERIVATIVE_ZERO`** has strength `1 - 1/p` for `p > 1`, and 0 otherwise.

**`DERIVATIVE_INFINITE` and `DISCONTINUOUS`** both apply to exponents below 1. A very steep root and a step can hardly be told apart, so a weight `w` sets how much an exponent counts as a step or pole:

- `w` is 1 for `p <= 0.005`;
- `w` is 0 for `p >= 0.03`;
- `w` changes linearly in between.

The strengths follow from `w` and `p`:

- `DERIVATIVE_INFINITE` has strength `(1 - w) * (1 - p)`.
- `DISCONTINUOUS` has strength `w * (1 - 1/(2 - p))`, which is 0.5 for a step and approaches 1 as a pole gets stronger.

**`IRREGULAR`** compares each sample with the 2 samples next to it on the same side.

On a plot of `log2(|f|)` against `log2(distance)`, the strength is the vertical distance between the sample and the straight line through those 2 neighbors, limited to 1. A power of the distance is a straight line on that plot, so it has strength 0.

The strength is also 0 where f is exactly 0 at any of the 3 samples, and at the first and last sample of a side, because these have only 1 neighbor.

**`ASYMMETRIC`** compares the 2 sides. With `d` the absolute difference between their values of `log2(|f|)`, the strength is `d / (d + 8)`, so it is 0.5 where `|f|` on one side is `2**8` times `|f|` on the other. The strength is 0 where a side has no sample.

**An irregular halving counts less for the 3 properties that follow from the exponent**, because its exponent is unreliable. The strengths of `DERIVATIVE_ZERO`, `DERIVATIVE_INFINITE` and `DISCONTINUOUS` are multiplied by 1 minus the strength of `IRREGULAR`.

## 5. From strengths to scores

The score of 1 root averages the strengths:

- **Over the sides:** in each halving, the average covers only the sides on which that halving starts inside the interval. Beyond the nearer interval edge, only the side toward the farther edge therefore counts. The strength of `ASYMMETRIC` needs both sides, so it is 0 there.
- **Over the halvings:** the average covers the halvings in the neighborhood of the root.
  - The neighborhood usually ends inside a halving. The weight of that halving is the fraction of it that lies inside the neighborhood.
  - On a side that ends before the interval edge, the strengths beyond the end of that side count as 0, because the points there lie closer to another root.

The score of the function is the average over its roots. If the function has more roots than the `n_roots` argument of `Snuffler`, a random subset of that size is analyzed. Without roots, every score is 0, and `Diagnostic.NO_ZEROS_DETECTED` flags this case.

## 6. Examples

These are the average scores over 40 seeds on `[-1, 1]` with `dx = 1e-9`, at the default settings of `Snuffler`. Every function has its root at `x = 0`, and its value there is set to 0, also for `1/x`. In the table, `x**p` stands for `sign(x) * abs(x)**p`.

| Function | `IRREGULAR` | `DERIVATIVE_ZERO` | `DERIVATIVE_INFINITE` | `DISCONTINUOUS` | `ASYMMETRIC` |
|---|---|---|---|---|---|
| `x` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `x**3` | 0.00 | 0.67 | 0.00 | 0.00 | 0.00 |
| `x**9` | 0.00 | 0.89 | 0.00 | 0.00 | 0.00 |
| `x**3 + 1e-12 * x` | 0.06 | 0.25 | 0.00 | 0.00 | 0.00 |
| `x**3 + 1e-6 * x` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `x`, but 0 for `abs(x) < 1e-6` | 0.00 | 0.71 | 0.00 | 0.00 | 0.01 |
| `x**(1/3)` | 0.00 | 0.00 | 0.67 | 0.00 | 0.00 |
| `sign(x)` | 0.00 | 0.00 | 0.00 | 0.50 | 0.00 |
| `x + 1e-6 * sign(x)` | 0.03 | 0.00 | 0.38 | 0.13 | 0.00 |
| `x + 1e-3 * sign(x)` | 0.00 | 0.00 | 0.10 | 0.45 | 0.00 |
| `tanh(1e6 * x)` | 0.03 | 0.00 | 0.13 | 0.11 | 0.00 |
| `1/x` | 0.00 | 0.00 | 0.00 | 0.67 | 0.00 |
| `x` for `x < 0`, `10 * x` for `x >= 0` | 0.00 | 0.00 | 0.00 | 0.00 | 0.29 |
| `x` for `x < 0`, `x**3` for `x >= 0` | 0.00 | 0.33 | 0.00 | 0.00 | 0.84 |
| `x * (1 + sin(2 * pi * log10(abs(x))) / 2)` | 0.50 | 0.07 | 0.14 | 0.01 | 0.00 |
| `x * (1 + 0.9 * sin(1000 * x))` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

A score is lower when only some halvings in the neighborhood show the property:

- **`x**3 + 1e-12 * x`** is a line very close to the root, and a cubic farther out. It scores as flat only for the halvings in which the cubic dominates.
- **`x + 1e-3 * sign(x)`** looks like a step close to the root, where the jump dominates, and like a line farther out. A smaller jump dominates in fewer halvings, and scores lower on `DISCONTINUOUS`. Between the step and the line, the exponent passes through the values of a steep root, so the function also scores on `DERIVATIVE_INFINITE`.
- **`tanh(1e6 * x)`** is continuous, but looks like a step at every distance beyond `1e-6`. At those distances, a solver can't tell the function from a step, so the function scores on `DISCONTINUOUS`.

A function scores 0 on a property that it shows only outside the neighborhood:

- **`x**3 + 1e-6 * x`** looks like a line at distances well below `1e-3`, and like a cubic only farther out.
- **`x * (1 + 0.9 * sin(1000 * x))`** oscillates, but looks like a line at distances below about `1e-4`.
