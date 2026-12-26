# Independent chamber references

[The G5d7 admission check](admission.md) refuses the held-out freeze.
Both simultaneous scenarios exceed one hour on wet reference work alone.
The [four-hour check](four_hour.md) also refuses it after sizing the
candidate refinements.
[Large-sample intervals](large_sample.md) met the endpoint tolerance
at the planned sizes for 585 of 896 terms on archived development paths.
The remaining 311 terms lack coverage evidence. Adoption is on hold.

[CUDA growth checks](cuda_growth.md) cover standalone condensation. The
[CUDA clock](cuda_clock.md) stops at the first event or observation.
[CUDA paths](cuda_path.md) continue through individual mergers and
subsequent growth. The [CUDA precision study](precision_results.md) compares
32 such paths with growth alone. The [CUDA scoring comparison](scoring_modes.md)
covers synthetic resampling. The [one-hour budget](timing_s2_results.md)
combines measured wet work and optimized scoring estimates. The
[separate candidate timing study](candidate_results.md) stopped on
its first excluded prediction. A [fresh timing study](candidate_io_results.md)
separates archive overhead and checks every batch and tail. The independent
CPU references follow below.

Run all fixtures from the repository root with the development
dependencies. Default pytest and Ruff discovery omit this study.

```sh
python -m pytest -q -Werror --no-cov studies/sd-g5/*_test.py
ruff check --no-fix studies/sd-g5/*.py
ruff format --check studies/sd-g5/*.py
```

## Individual-pair event clock

This standalone CPU reference finds one event for prescribed kernels. It
does not evolve particles, model growth or validate wet collision physics.

For each distinct individual pair `i < j`, supply a deterministic
`kernel(t, i, j)` in m³/s at absolute time `t` in seconds. The clock integrates
`dH/dt = sum(K_ij(t) / volume_m3)` in s⁻¹ from zero until the dimensionless
hazard reaches a positive unit-exponential draw. It then uses an independent
uniform draw in [0, 1) to choose among the instantaneous rates in lexicographic
pair order.

Run this example in the study directory. With a total rate of `1 + 2t`,
the clock reaches the supplied threshold at 1 s.

```python
from event_clock import advance

stop = advance(
    lambda t, i, j: 1 + 2 * t, members=2, volume_m3=1.0,
    start_s=0.0, end_s=3.0, threshold=2.0, uniform=0.5,
)
print(stop)
```

If `stop.pair is None`, resume at `stop.time_s` with `stop.remaining` as the
threshold and the same uniform draw. Otherwise apply the event once, including
at the observation endpoint, and use fresh draws and updated members for the
next call.

The solver locates the event in elapsed seconds so that a short wait at a
large start time retains precision. Kernel calls and the returned time use
absolute seconds. If the event rounds back to the start time, the clock
raises an error because the caller could not advance.

Use small systems with smooth, resolved rates. Split at discontinuities.
Adaptive steps can miss narrow peaks. SciPy RK45 uses `rtol=1e-13` and
`atol=1e-15 * min(1, threshold)`. A relative hazard difference up to `1e-13`
at the observation counts as a tie. These solver tolerances control local
error. Check endpoint classification against analytic solutions or further
refinement for each new rate law.

When an observation leaves a tiny residual, the next event can occur
within picoseconds. The hazard check allows `1e-10 * threshold` plus the
instantaneous total rate times `4 * eps * (1 + elapsed_s)` seconds. This
converts the event solver's absolute and relative time tolerances to
hazard units using binary64 machine epsilon. It does not bound time error
near zero rate. A zero total at selection or a positive rate lost in the
running sum raises an error.

To check sensitivity, replace `kernel(time_s, i, j)` in the rate calculation
with `kernel(start_s, i, j)` in a disposable copy. The linear arrival test
then gets 2 s and the 0.75 ticket selects the wrong pair.

## Closed chamber growth without collisions

[The growth reference](growth.py) follows individual neutral spheres in
a well-mixed volume `V` (m³). Each row holds fixed, nonvolatile core masses
A and B (kg), at least one positive. Condensate C can move between particles
through a single finite vapor reservoir. The other gas is inert. There are
no sources, heat feedback or collisions. The event clock above runs separately.

Try two bare cores with vapor in lane 1 from the study directory.

```python
from growth import Chamber

box = Chamber([[1e-18, 0], [0, 1e-18]], volume_m3=1e-12, vapor_lane=1)
print(box.grow([0, 0], [3, 7e-7], duration_s=1))
```

The result and `box.rhs(t, state)` use the same order. The first N entries
are condensate masses (kg), followed by both gas concentrations (kg/m³ air)
in input order, then gross uptake U and release E (kg) since the start.
Here vapor falls to about 1.34e-7 kg/m³. Both gross totals are positive
because one member starts releasing as the vapor falls.

### Illustrative flux law

Use [isothermal diffusion](../../docs/theory/dynamics/condensation-equations.md)
at 293 K and 101325 Pa. In A, B, C order, densities are (1400, 1800, 1200)
kg/m³ and molar masses are (0.100, 0.200, 0.150) kg/mol. Use additive volumes,
ideal mole-fraction activity and the pure condensate density for Kelvin
curvature. At every evaluation, with current material masses `m_j`,

```text
r³ = 3 Σ(m_j/ρ_j) / (4π)            x = (m_C/M_C) / Σ(m_j/M_j)
c_surface = p* M_C/(RT) x exp(2σ M_C/(ρ_C RT r))
Kn = (μ/P) sqrt(π RT/(2 M_C)) / r
β = 0.75 (1 + Kn) / (Kn² + 1.283 Kn + 0.75)
f = 4π r D β (c - c_surface)
```

Here `p* = 0.01 Pa`, `σ = 0.035 N/m`, `D = 7e-6 m²/s` and air viscosity
`μ = 1.8126042751588682e-5 Pa s`. Use the SI gas constant R, vapor molecular
mean free path and Fuchs–Sutugin correction with unit accommodation.
The illustrative parameters describe a hypothetical vapor.

Each individual has weight one. All see the same mapped concentration c.
Integrate `dm_C,i/dt = f_i` (kg/s), `V dc/dt = -Σ f_i`, `dU/dt = Σ max(f_i,0)`
and `dE/dt = Σ max(-f_i,0)` together. This counts reversals and simultaneous
opposing transfers. The inert derivative is zero.

Use smooth, resolved fluxes. RK23 uses nonnegative weights for accepted
steps, so gross transfers stay nondecreasing even near equilibrium. This
costs more steps than RK45. The default relative tolerance is 1e-11 and the
absolute tolerance is `1e-5 × rtol × initial volatile inventory + 1e-40` kg
(divide by V for gases). Negative trial reservoirs fail immediately.

The monotonicity guarantee applies only to accepted steps. RK23's dense
output can dip between them. When locating a collision by interpolation,
finish the growth interval with an accepted step at the collision time
before using the gross totals.

Check particle gain and vapor loss separately against U − E. Each phase
allows `1e-9 × (U + E)` kg plus half the spacing between floating-point
values at each updated reservoir, summed over accepted steps. Multiply
the vapor allowance in concentration units by V. The inert lane contributes
nothing. If |U − E| exceeds `1e-9 × (U + E)`, both phase changes must
also have the expected sign. A completely lost debit fails this check.
Transfers comparable to roundoff or solver error cannot establish a
physical direction or magnitude. Check refinement for new cases, especially
near equilibrium and reversals where the gross rates have corners.

Numerical fluctuations near equilibrium can increase U and E together
while leaving their difference nearly unchanged. In the example above,
extending the run from 100 to 3,600 s added about 3.6e-26 kg to each total
at the default tolerance. Tightening the relative tolerance tenfold reduced
this drift about tenfold. Check both totals separately before interpreting
small transfers in long runs.

The manufactured sink `f_i = k_i c` gives `c(t) = c(0) exp(-t Σ k_i / V)`.
Each member receives the fraction `k_i / Σ k_i` of the lost gas mass.
The pressure fixture uses equal masses of A and B so their mean molar
mass differs from C's. Substituting mass fraction for mole fraction changes
the predicted surface pressure and fails this fixture.

## Continuous growth with individual Brownian collisions

[The coupled reference](coupled.py) follows a small, closed chamber with
the same gas and flux law. Each row represents one neutral particle by
construction. Its tag counts A and B monomers. Multiply each count by
its monomer mass in kg to recover the two core masses. The third mass
is the individual film in kg. Equal tags can have different films.

Try this deterministic path from the study directory.

```python
from coupled import simulate

frames = simulate(
    tags=[(1, 0), (0, 1)], unit_kg=[1e-18, 1e-18],
    film_kg=[0, 0], gas_kg_m3=[3, 7e-7], volume_m3=1e-12,
    vapor_lane=1, times=[0.01, 0.1], draws=[(6e-5, 0.5)],
)
for frame in frames:
    print(frame.time_s, frame.pair, frame.tags, frame.gas_kg_m3)
```

Expect two observations with a collision between them. Event frames name
the two pre-jump indices and show the post-jump state. Observation frames
have `pair=None`. At a tie the event appears once before the observation.
Supply one independent (Exp(1), uniform) ticket per race. Observations keep
both the unspent threshold and the same uniform ticket. The product replaces
the lower index, adding both integer counts and both films. Remove the higher
index and restart with fresh draws if another pair exists.

### Wet transport and event timing

Evaluate the [dry reference's Fuchs law](../sd-g2/finite_box.py) with current
wet radius r and mass m. Use additive volume as above, so the effective density
is m divided by that volume. With air mean free path 6.502269421801076e-8 m,
Kn = air path / r and Boltzmann constant k, compute

```text
D = kT [1 + Kn (1.257 + 0.4 exp(-1.1/Kn))] / (6π μ r)
v = sqrt(8 kT / (π m))                 l = 8D / (π v)
g = [(2r+l)³ - (4r²+l²)^(3/2)] / (6rl) - 2r
1/Kij = 1/[4π (Di+Dj) (ri+rj+sqrt(gi²+gj²))]
      + 1/[π (ri+rj)² sqrt(vi²+vj²)]
```

Here D is particle diffusivity (m²/s), v is thermal speed (m/s), l is the
particle mean free path (m), g is collection length (m) and K is in m³/s.
Rationalizing g reduces cancellation. Every distinct pair contributes
Kij/V to the clock. The instantaneous rates at the crossing determine
the pair.

Growth determines hazard between events, so RK45 integrates H over the
RK23 trajectory using interpolated physical reservoirs only. Both solvers
use elapsed seconds and pass absolute time to flux and kernel functions.
For an interior crossing, solve growth again to that time and use the
accepted endpoint for both selection and accounting. Discard the unused
trajectory. The provisional growth solve must stay admissible through the
next observation even if a jump would occur earlier. An intermediate
observation can shorten that provisional solve. Use deterministic callbacks.
A wait that cannot advance absolute time fails.

At each event and observation check both core inventories, one fewer row
per jump, nonnegative reservoirs and unchanged inert gas. Compare particle
gain and mapped vapor loss separately with cumulative U − E, using the
phase checks above and an additional half spacing per film addition.
Before merging, each interval must also balance both phases within its
own allowance. Check the direction of the first exchange before a merge
can round the film sum and hide a missing debit. At every event and
observation, check direction over the cumulative path. A later interval
can lose a small transfer to rounding in one reservoir. Its individual
direction then remains unresolved. Near equilibrium even the cumulative
transfer can be too small to resolve, so a path can still be refused.
Standalone growth checks direction over the full call.

The [fixtures](coupled_test.py) match the dry direct path for A alone
(1400 kg/m³ and 10 nm monomer radius), and growth alone at zero kernel.
For a growing film, ticket 0.69 selects a different pair under frozen
or integrated rates. Refine `clock_rtol` and `growth_rtol` separately
from their defaults of 1e-13 and 1e-11. The clock uses absolute tolerance
`0.01 × clock_rtol × min(1, threshold)`. Compare U and E separately
across observation grids because restarts affect equilibrium drift.
The endpoint tie applies to computed hazard. Growth error can move a
physical crossing across an observation or a ticket across a pair boundary.
The deterministic fixtures establish neither ensemble accuracy nor
affordability for larger chambers.
