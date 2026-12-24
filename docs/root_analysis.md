# How the root scores are computed

snuffled gives a function 5 root scores, 1 per member of `RootProperty`. Each score lies between 0 and 1, and says how strongly 1 property of the function around its roots makes those roots harder to find:

| Score | Property |
|---|---|
| `IRREGULAR` | `\|f\|` grows irregularly with the distance to the root |
| `DERIVATIVE_ZERO` | f is flat around the root |
| `DERIVATIVE_INFINITE` | f is steep around the root |
| `DISCONTINUOUS` | f looks like a step or a pole at the root |
| `ASYMMETRIC` | f has a different size on the 2 sides of the root |

## 1. The idea

A solver narrows down a root from the full interval `[x_min, x_max]` to a width of `dx`. A solver that halves its interval in every iteration looks at the function at every scale in between, and spends 1 iteration on each.

A score therefore asks at **how many of those scales** the function shows the property. The distances to the root are split into **halvings**: halving `k` runs from `2**k * dx` to `2**(k+1) * dx`. A score is the average, over all halvings, of how strongly the function shows the property there.

Every halving counts equally, so **most of a score's weight lies close to the root**. On `[-1, 1]` with `dx = 1e-9`, about 30 halvings lie between `dx` and the interval edge. The last one covers half of that distance, but has only 1/30 of the weight.

## 2. Samples around a root

Each root is sampled **once per halving on each side**, at a random place within the halving. Both sides use the same distances.

A side is sampled up to the end of the root's neighborhood, which is the first of:

- the interval edge;
- halfway to the next sign change that the sample grid of the function shows;
- halfway to the first sample that has the wrong sign, because such a sample reveals another root.

A side with only 1 sample is ignored, because 1 sample doesn't show how the function grows.

## 3. The exponent

Close to a root, many functions behave like a power of the distance: `|f|` grows as `distance**p`. In each halving, the **exponent** `p` is the slope of `log2(|f|)` against `log2(distance)`, taken between the samples of the 2 neighboring halvings.

| Exponent | The function looks like |
|---|---|
| `p > 1` | a flat root, such as `x**3` |
| `p = 1` | a line |
| `0 < p < 1` | a steep root, such as the cube root of `x` |
| `p = 0` | a step |
| `p < 0` | a pole, such as `1/x` |

Where the function is exactly 0, the exponent is infinite, so a stretch of zeros counts as infinitely flat.

## 4. The strength of each property

The **strength** says how strongly the function shows a property in 1 halving, from 0 to 1.

**`DERIVATIVE_ZERO`** has strength `1 - 1/p` for `p > 1`, and 0 otherwise.

**`DERIVATIVE_INFINITE` and `DISCONTINUOUS`** share the exponents below 1. A very steep root and a step can hardly be told apart, so a weight `w` divides them: `w` is 1 for `p <= 0.005`, 0 for `p >= 0.03`, and changes linearly in between.

- `DERIVATIVE_INFINITE` has strength `(1 - w) * (1 - p)`.
- `DISCONTINUOUS` has strength `w * (1 - 1/(2 - p))`, which is 0.5 for a step and approaches 1 as a pole gets stronger.

**`IRREGULAR`** compares each sample with the 2 samples next to it on the same side. Its strength is the distance of `log2(|f|)` from the straight line through those 2 neighbors, limited to 1. A power of the distance lies exactly on that line, so its strength is 0.

**`ASYMMETRIC`** compares the 2 sides. With `d` the difference between their values of `log2(|f|)`, its strength is `d / (d + 8)`, so it is 0.5 where one side is `2**8` times the other.

**An irregular halving counts less for the other properties**, because its exponent is unreliable. The strengths of `DERIVATIVE_ZERO`, `DERIVATIVE_INFINITE` and `DISCONTINUOUS` are multiplied by 1 minus the strength of `IRREGULAR`.

## 5. From strengths to scores

The score of 1 root averages the strengths:

- **Over the sides:** in each halving, the average covers only the sides that lie inside the interval there. A root near an interval edge is therefore scored by its other side alone, except for the asymmetry, which needs both sides.
- **Over the halvings:** the average covers all halvings up to the farther interval edge. A halving beyond the root's neighborhood counts as 0, because the function shows another root there.

The score of the function is the average over its roots. If it has more than `n_roots` roots, a random subset of them is analyzed. Without roots, every score is 0.

## 6. Examples

These are the average scores over 40 seeds on `[-1, 1]` with `dx = 1e-9`. Every function has its root at 0, where it is 0, and powers keep the sign of `x`.

| Function | `IRREGULAR` | `DERIVATIVE_ZERO` | `DERIVATIVE_INFINITE` | `DISCONTINUOUS` | `ASYMMETRIC` |
|---|---|---|---|---|---|
| `x` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `x**3` | 0.00 | 0.67 | 0.00 | 0.00 | 0.00 |
| `x**9` | 0.00 | 0.89 | 0.00 | 0.00 | 0.00 |
| `x**3 + 1e-12 * x` | 0.03 | 0.45 | 0.00 | 0.00 | 0.00 |
| `x`, but 0 for `abs(x) < 1e-3` | 0.00 | 0.70 | 0.00 | 0.00 | 0.00 |
| `x**(1/3)` | 0.00 | 0.00 | 0.67 | 0.00 | 0.00 |
| `sign(x)` | 0.00 | 0.00 | 0.00 | 0.50 | 0.00 |
| `x + 1e-6 * sign(x)` | 0.02 | 0.00 | 0.20 | 0.06 | 0.00 |
| `x + 1e-3 * sign(x)` | 0.02 | 0.00 | 0.20 | 0.23 | 0.00 |
| `tanh(1e6 * x)` | 0.01 | 0.00 | 0.07 | 0.30 | 0.00 |
| `1/x` | 0.00 | 0.00 | 0.00 | 0.67 | 0.00 |
| `x` for `x < 0`, `10 * x` for `x >= 0` | 0.00 | 0.00 | 0.00 | 0.00 | 0.29 |
| `x` for `x < 0`, `x**3` for `x >= 0` | 0.00 | 0.33 | 0.00 | 0.00 | 0.71 |
| `x * (1 + sin(2 * pi * log10(abs(x))) / 2)` | 0.50 | 0.07 | 0.14 | 0.01 | 0.00 |

3 rows show what averaging over all scales means:

- **`x**3 + 1e-12 * x`** is a line very close to the root, and a cubic farther out. It scores as flat only for the halvings in which the cubic dominates.
- **`x + 1e-3 * sign(x)`** looks like a step close to the root, where the jump dominates, and like a line farther out. A smaller jump dominates in fewer halvings, and scores lower.
- **`tanh(1e6 * x)`** is continuous, but looks like a step at every distance beyond `1e-6`. A solver that starts from the whole interval can't tell the difference there, so it scores on `DISCONTINUOUS`.
