---
description: Compare Brownian collection-distance conventions against the original Fuchs table and an independent simulation fit, then reproduce a same-bin sampling defect.
---

# Brownian kernel and same-bin sampling validation

The position of $\sqrt{2}$ changes the predicted collision rate when a
particle's thermal jump is comparable to the distance between centres at
contact. For identical particles, Fuchs applies $\sqrt{2}$ to the
single-particle distance once to obtain the pair distance. Particula
already does this when it combines the two distances. Adding another
factor to each individual distance raised the kernel by up to 6.0% on the
low-pressure grid tested here. The current convention came slightly closer
to Fuchs's rounded table and to a later first-passage simulation fit.

A collision calculation also depends on which pairs receive that rate.
With just two particles in one bin and a fixed kernel, the historical CPU
sampler accepted 801 proposals, close to the expected count of 800. But
380 paired a slot with itself. The corrected sampler accepted 788 distinct
pairs and zero self-pairs.
[Derivation of the kernel and pair count](../../../../theory/dynamics/brownian-coagulation.md)

## Brownian kernel comparisons

### Reconstruct Fuchs's table

Using Fuchs's printed jump lengths, the current convention comes closer
to the 13 tabulated rates overall. The mean absolute percentage difference
is 1.36% with the current pair distance $\Delta=\sqrt{2}\,g$ and 1.66% with
the larger distance $\Delta=2g$. Several individual rounded entries favor
the larger distance. Fuchs's equations settle where the factor goes, and
the table shows how closely each convention reconstructs his calculation.

Table 27 reports the coefficient of $-n^2$ for equal spheres of density
1,000 kg/m³ in air at 23 °C and one atmosphere. It counts the net loss of
one particle per unordered merger, so its coefficient is half the pair
kernel. Take the continuum coefficient $K_0=8\pi rD$ from Table 27 and the
jump length $\ell$ from Table 13. Substituting the speed $c=8D/(\pi\ell)$
into the flux-matching kernel gives Eq. 49.19 for equal particles at unit
sticking. [Flux-matching derivation](../../../../theory/dynamics/brownian-coagulation.md#matching-diffusion-to-ballistic-motion)

$$
K_{\mathrm{book}}=
\frac{K_0}{[1+\Delta/(2r)]^{-1}+\pi\ell/(2\sqrt{2}\,r)} .
$$

The reconstruction evaluates $g$ by 48-point Gauss–Legendre quadrature.
Inferring $D$ from $K_0$ and recomputing the jump at 296.15 K gives the
same ordering. The mean absolute percentage difference is 1.36% for the
current convention and 1.75% for the larger distance.
[Fuchs (1955), Table 13, p. 165](https://djvu.online/jpg2/q/K/2/qK2qDndiAAjHI/87.webp) ·
[Table 27 and Eq. 49.13](https://djvu.online/jpg2/q/K/2/qK2qDndiAAjHI/136.webp) ·
[Eqs. 49.19–49.20](https://djvu.online/jpg2/q/K/2/qK2qDndiAAjHI/137.webp)

### Compare with a first-passage simulation fit

The current convention stays closer to an independent simulation fit for
neutral hard spheres. Its RMS relative difference from Gopalakrishnan
and Hogan's fit is 2.52%, compared with 3.39% after increasing the
collection distance. The comparison uses 1,000 logarithmically spaced points
over the fitted range $0.05\le x\le 2$, where $x$ is the diffusive Knudsen
number.

Let $v_*=\sqrt{k_\mathrm{B}T/\mu_{ij}}$, $x=D_{ij}/(Rv_*)$ and
$H=K D_{ij}/(R^3v_*^2)$. For unit sticking, the flux-matching equation
gives the dimensionless kernel

$$
H(x)=\frac{4\pi x^2}{[1+\Delta/R]^{-1}+\sqrt{2\pi}\,x}.
$$

For identical particles, $\ell/R=2x/\sqrt{\pi}$. The dimensionless form
compares the closures without choosing a gas pressure or temperature.
Table 1 of the same paper also gives a reformulation attributed to Fuchs
(1964). That version gives $\Delta/R=2h(x/2)$, where $h(y)=g(d,dy)/d$.
Particula gives $\Delta/R=\sqrt{2}\,h(2x/\sqrt{\pi})$.

| Matching distance model | RMS relative difference |
| --- | ---: |
| Particula, $\Delta=\sqrt{2}\,g$ | 2.52% |
| Extra $\sqrt{2}$ on each collection distance, $\Delta=2g$ | 3.39% |
| Fuchs expression as recast in the same paper, Table 1 row c | 5.22% |

Gopalakrishnan and Hogan report their fit within 5% of most simulated
values. The exact formula in Fuchs's revised 1964 English edition was
unavailable for direct comparison with their reformulation.
[Gopalakrishnan and Hogan (2011), Eq. 14 and Table 1](https://doi.org/10.1080/02786826.2011.601775)

Laboratory rates can depart from the Fuchs prediction by more than the
differences between these closures. Kerker and colleagues measured rates
about 20% below their Fuchs prediction at gas Knudsen numbers of 0.8–1.6.
Their Knudsen number is the gas mean free path divided by particle radius.
That work gives context for the scale of the differences in this
simulation comparison.
[Kerker, Chatterjee and Cooke (1976)](https://doi.org/10.1351/pac197648040457)

### Measure the effect under low-pressure conditions

Adding the extra factor raises the kernel by up to 4.61% for equal radii
and 5.96% across all tested pairs. The effect peaks in the transition
regime. As pressure falls, the peak moves to larger equal-radius particles.
At 50 hPa the increases for equal-radius pairs of 10, 50, and 100 nm are
0.022%, 1.66%, and 4.25%. The largest sampled increases for unequal pairs
occur with one radius at the upper grid boundary.

| Pressure | Largest sampled increase, equal radii | Largest sampled increase, any pair |
| ---: | ---: | ---: |
| 20 hPa | 4.61% at 244 nm | 5.74% at 39.4 and 1,000 nm |
| 50 hPa | 4.60% at 134 nm | 5.92% at 8.19 and 1,000 nm |
| 100 hPa | 4.61% at 84.4 nm | 5.96% at 2.19 and 1,000 nm |

The grid covers neutral spheres of density 1,600 kg/m³ with unit sticking,
at 220 K and radii of 1–1,000 nm. The two calculations share the same gas
viscosity, mean free path and slip correction. Using hemispherical
quadrature and assembling the fluxes independently reproduces the NumPy
kernel within a relative tolerance of $2\times10^{-11}$. That tolerance
checks the implementation of the kernel formula under the shared inputs.
[Runnable comparison and figure](brownian_validation.py)

## Same-bin sampling and mass loss

The historical sampler found the one physical pair only about half as
often as expected. Independent draws from two slots return the same slot
half the time, and accepting those self-pairs made the total count look
plausible. The corrected sampler finds the genuine pair at a rate within
one standard error of the expected 20%.

Both revisions used 4,000 trials with NumPy seed 873 and two particles of
radii 1.5 and 1.6 nm in one bin. The replay fixes the kernel at
$2\times10^{-15}$ m³/s, so differences in the counts come from the sampler.
At $V=10^{-15}$ m³ and $\Delta t=0.1$ s, the discrete algorithm predicts
$K\Delta t/V=0.2$ for its one trial per step. In 4,000 trials, that gives
an expected 800 events and a binomial standard error of 0.63 percentage
points for the accepted fraction.

| CPU revision | Distinct pairs | Self-pairs | Distinct-pair rate |
| --- | ---: | ---: | ---: |
| Historical `acf38253e` | 421 | 380 | 10.525% |
| Corrected `d852d6921b` | 788 | 0 | 19.700% |

There are two useful predictions for the same pair. The replay starts each
trial with both particles present and tests the discrete sampler's 20%
acceptance probability. For an isolated pair with constant collision
intensity in continuous time, the chance of a merger in 0.1 s is
$1-\exp(-0.2)$, about 18.13%. The corrected 19.70% agrees with the discrete
prediction. To test timestep accuracy, keep the observation interval fixed
and reduce the step size.

[Pair-count derivation](../../../../theory/dynamics/brownian-coagulation.md#counting-distinct-pairs-in-one-bin) ·
[Historical source](https://github.com/uncscode/particula/tree/acf38253e09e8f629bd5e2e93f3aa3a875e5cbd6) ·
[Sampler correction](https://github.com/uncscode/particula/commit/90009c1a601ca5255c020dec1fa9a544275852df)

The self-pair also exposed a conservation failure. Applying the first
self-pair to the historical merge left the 1.6 nm particle's mass in its
slot but cleared its represented count. At density 1,600 kg/m³, the
population-weighted mass dropped from $5.01\times10^{-23}$ to
$2.26\times10^{-23}$ kg. The 54.8% loss is the share carried by that particle
in this two-slot fixture. The current native CPU regression checks that
a self-root leaves the surviving count, represented species masses and
charge intact.
[Historical merge implementation](https://github.com/uncscode/particula/blob/acf38253e09e8f629bd5e2e93f3aa3a875e5cbd6/particula/particles/distribution_strategies/particle_resolved_speciated_mass.py#L179-L242) ·
[Current native merge regression](https://github.com/uncscode/particula/blob/d852d6921b57748e49705fb0a56fb8851a26448e/particula/dynamics/coagulation/coagulation_strategy/tests/native_coagulation_step_test.py#L271-L283)

## What these checks establish

The transition-regime comparison supports using the existing Fuchs distance
for a Particula–PartMC kernel comparison. The rates on the tested grid give
the sensitivity to the alternative distance. How that sensitivity affects
a population depends on its size distribution, time integration and
competing processes. A sampler check can hold the kernel fixed and ask two
different questions of the result. Did the step accept the expected number
of distinct pairs, and did those merges conserve the inventory weighted by
represented count?

## Reproduce the CPU checks

Use a repository checkout with the [development environment](../../../../contribute/setup.md)
active and Matplotlib installed. The
[kernel comparison calculation](brownian_validation.py) prints the
reconstruction, first-passage comparison, grid sensitivities and current
sampler count. The saved run used Particula 0.4.1 source at `d852d6921b`,
NumPy 2.3.4 and Matplotlib 3.10.7. Run from the repository root.
The current sampler should report zero self-pairs. To replay the defect, first check that the historical commit
is available locally with `git cat-file -e acf38253e^{commit}`. A shallow
checkout may need more history. The last command uses that revision in a
temporary directory so the working tree stays on the current branch.

```bash
study="$PWD/docs/studies/validation/coagulation/brownian-kernel/brownian_validation.py"
PYTHONPATH="$PWD" python "$study"
historical_source=$(mktemp -d)
git archive acf38253e09e8f629bd5e2e93f3aa3a875e5cbd6 particula | tar -xf - -C "$historical_source"
PYTHONPATH="$historical_source" python "$study" --historical-sampler
```

At `d852d6921b`, the focused CPU suites for the Brownian kernel, collision
physics, particle-resolved selector and native merging passed 298 tests.
The selector tests include interpolated, radius-callback and index-callback
paths. These comparisons establish the tested CPU behavior. CUDA convergence
against a continuous-time Gillespie reference is covered by the
[native coagulation convergence study](../native-sampling/convergence.md).
