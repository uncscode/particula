# Can prompt ozone formation miss a cumulative loss?

**Yes, under the imposed strong background history.** With 40 ppb of
initial ozone and peak J = 0.01 s⁻¹, resolving O(³P) lowers final ozone
by 0.301 ppb in the reference box. Even suppressing association leaves
a 0.248 ppb deficit. Both exceed the study tolerance of 0.1 ppb.
This is a counterexample for invented light in a closed dry box.
It gives no prediction for an actual day or site.

## Why a small branch matters

The reference all-mode run photolyzes 3447.85 ppb of NO₂ over the day,
about 172 initial NO₂ inventories. Titration returns 3447.96 ppb to
NO₂. At most 0.00808% of the instantaneous atom removal frequency goes
to competitors, yet their gross extents add to 0.190 ppb. Abstraction
contributes 0.124 ppb, association 0.0534, return to NO₂ 0.0124 and
reaction with O₃ 0.000225. Their effects differ.

The table gives signed deviations from matched prompt at each species'
largest absolute sampled difference in ppb. These peaks need not coincide.
Thermal chemistry is off. Every explicit mode includes stabilization.

| Reference, strong background | NO | NO₂ | O₃ |
| --- | ---: | ---: | ---: |
| Delay alone | +0.0000002 | −0.0000002 | −0.0000015 |
| Return alone | −0.000019 | +0.000019 | −0.000021 |
| Abstraction alone | +0.01864 | −0.01864 | −0.24787 |
| Association alone | −0.01047 | −0.05352 | −0.05747 |
| All except association | +0.01866 | −0.01866 | −0.24832 |
| All with terminal storage | +0.01049 | −0.06194 | −0.30090 |

Return reverses photolysis. Abstraction both diverts an atom and
makes another NO available for titration. Once atoms and NO have
decayed in the background box, each abstraction or O + O₃ event costs
two ozone molecules relative to prompt. Each association event leaves
one NO₃ and costs one ozone molecule. In the last row, NO peaks in
difference at 60000 s and NO₂ at 61620 s. The ozone deficit reaches a
plateau after sunset. At day end NO has essentially recovered, NO₂ is
down 0.05337 ppb and O₃ is down 0.30090 ppb.

Ozone alone can hide changes in nitrogen partitioning. For example, in
the strong **clean** association-only run, final O₃ differs by −0.00750
ppb while NO₂ differs by −0.02294 ppb. The switches also change subsequent
reaction rates through the evolving state. Subtracting two rows includes
that feedback. Neither suppressing association nor storing all its NO₃
bounds physical fate. NO₃ photolysis to NO + O₂ or formation of N₂O₅
could lead outside this pair. Ozone photolysis is a missing atom source.

## Sensitivity to the dry inputs and rates

Each entry gives the largest absolute sampled difference across NO, NO₂
and O₃ in ppb, **without association / with terminal storage**. The dry
labels select [fixed T and initial P pairs](README.md). Light is held
identical across pairs.

| Central history | Reference | 1 km | 2 km | 3 km |
| --- | ---: | ---: | ---: | ---: |
| Clean 0.001 | .0160 / .0251 | .0160 / .0261 | .0160 / .0251 | .0159 / .0239 |
| Clean 0.01 | .0447 / .0616 | .0502 / .0742 | .0447 / .0617 | .0390 / .0515 |
| Background 0.001 | .0542 / .0659 | .0519 / .0638 | .0542 / .0658 | .0562 / .0676 |
| Background 0.01 | .2483 / .3009 | .2659 / .3257 | .2484 / .3010 | .2272 / .2725 |

Abstraction alone also exceeds 0.1 ppb at all four strong background
settings. In darkness all seven modes reproduce titration alone with
exactly zero atoms, photolysis and atom events.

For each separate background stress, the next table takes the maximum
over the four pairs in the same order of interventions. Slow and fast
change only titration. Loss stresses change stabilization and the
coupled O + NO₂ branches with titration fixed. The suffix gives the
direction of the association perturbation, after falloff.

| Stress | Peak 0.001 s⁻¹ | Peak 0.01 s⁻¹ |
| --- | ---: | ---: |
| Slow | .0552 / .0664 | .2519 / .3086 |
| Fast | .0572 / .0688 | .2799 / .3428 |
| Loss 1− | .0726 / .0816 | .3363 / .3843 |
| Loss 1+ | .0635 / .0813 | .2925 / .3835 |
| Loss 2− | .0920 / .0993 | .4179 / .4564 |
| Loss 2+ | .0685 / .0964 | .3078 / .4465 |

The weak background case comes within 0.00072 ppb of the threshold
at 3 km under loss 2−. Separate stresses give no joint bound. Combined
changes could cross it. One convention and these selected multipliers
cannot resolve the pressure discrepancy or assign probabilities.
Across the main matrix, sampled competition stays below 0.0134%, the
longest atom lifetime is 21.45 μs or less and the largest lifetime to
characteristic time ratio is below 4.86 × 10⁻⁷. Passing those two
screens does not prevent the strong cumulative failures.

## Separate thermal challenge

Turning on NO₂ + O₃ sequesters nitrogen before and during the lit
period. The first two columns give maximum absolute trace differences
in ppb. The last two split final NO₃ by source in all + thermal.
These comparisons have **no 0.1 ppb decision rule**.

| Reference | Prompt + thermal vs prompt | All + thermal vs prompt + thermal | Association | Thermal |
| --- | ---: | ---: | ---: | ---: |
| Dark, 5 ppb initial NO | 13.6244 | <10⁻¹² | 0 | 13.6244 |
| Clean 0.001 | 1.8879 | .03248 | .00583 | 1.0191 |
| Clean 0.01 | 2.1643 | .07566 | .01332 | 1.1579 |
| Background 0.001 | 12.1799 | .02096 | .00417 | 12.1759 |
| Background 0.01 | 11.3791 | .09423 | .01853 | 11.3616 |

The smaller matched difference in the last row accompanies more than
11 ppb of stored NO₃. Removing so much reactant masks the atom effect.
It cannot rescue prompt chemistry in the main comparison.

An isolated zero-light control starts at 0/20/40 ppb NO/NO₂/O₃.
With only thermal conversion, O₃ − NO₂ stays at 20 ppb and NO₂/O₃
equals 0.5 exp(−20 k t) for k in ppb⁻¹ s⁻¹. After 24 h this leaves
7.682985 ppb NO₂ and 12.317015 ppb stored NO₃. The numerical inventory
and extent errors stay below 5 × 10⁻¹¹ ppb. This direct derivative
check preserves the day contract's distinct 5/20/40 dark start.

## Reproduce and read the evidence

From the repository root in a Particula development environment, choose a
new output directory. The replay needs no network or accelerator.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -Werror -m studies.sunlight.high_altitude.replay oxygen-replay
python -m pytest -Werror scripts/tests/sunlight_chemistry_test.py scripts/tests/sunlight_comparison_test.py
```

The [matrix](results/matrix.csv) contains 140 central trajectories
(4 dry pairs × 5 histories × 7 modes) and 144 separate stresses
(4 × 2 background peaks × 6 perturbations × 3 modes). The
[thermal file](results/thermal.csv) adds ten trajectories. Each row
identifies the initial mixture, dry pair, peak J in s⁻¹, switches and
stress. Use the [input and rate ledger](README.md) to translate labels.
The histories and rate convention replicate earlier exploratory work.
The matched modes, thermal extension, independent numerical checks and
disk replay were specified before this comparison. The controls extend
the original synthetic fixture. They do not change its admission rules.

* Read `NO_peak`, `NO2_peak` and `O3_peak` as **signed** differences at
  each trace's largest absolute sampled deviation, in initial-air ppb.
  The corresponding `_s` gives elapsed seconds and `_end` the signed
  difference at 86400 s. Compare to the same row inputs in prompt mode,
  with the thermal exception above. Noon and final amounts, including
  ΔO₂, are absolute trace outputs. Channel columns in ppb are gross
  integrated events. Prompt folds stabilization into light.
* The common grid includes every 60 s, 32123 s and offsets of 10⁻⁸
  through 10⁻² s in decades after both light edges. A sampled exceedance
  suffices to reject the approximation for that case. A small sampled
  maximum cannot exclude an excursion between samples. Near ties and
  near-zero tails make peak times and tiny endpoint signs unreliable.
* `competition` is the maximum fraction of atom removal frequency outside
  stabilization, including at zero atom inventory. `lifetime_s` is the
  maximum reciprocal total frequency. `time_ratio` divides that lifetime
  by the shorter of 43200/π s and the reciprocal maximum bulk frequency
  (peak J plus titration coefficient times summed reactant density,
  adding the analogous thermal term in the challenge). These screens
  include Radau nodes. The ramp scale uses peak J divided by maximum
  slope. Local J/|J′| vanishes at the edges, so pointwise separation
  there is unproved.
* `max_mol` is the maximum change in gas moles and `max_Pa` the maximum
  absolute box pressure. Nine significant digits can hide the small
  pressure increment. Recover it as `max_mol` × RT/V (about 9.83 × 10⁻⁶ Pa
  for the reference strong background all-mode day).
  `residual_mol` records the worst change balance,
  including equivalent mass and extent reconstruction. Signed minima
  retain numerical tails. Each solver checks its own accepted nodes and
  dense output against the [balance and concentration gates](README.md).
  No clipping is applied.

### Independent integration and restart

[Radau](chemistry.py) advances the six species, eight extents and dose.
Compare the 300 s ceiling with 150 s and tenfold tighter relative and
absolute tolerances. The [BDF reduction](reduced.py) advances NO, free
O in explicit modes and only the enabled event counters (up to seven)
at a nonaligned 137 s ceiling. Disabled coordinates stay outside the
solve and dense interpolation. They enter the balance equations and
audit as exact zeros. BDF shares the rate convention and forcing with
Radau. It recovers NO₂ from nitrogen, O₃ from
adjusted odd oxygen, ΔO₂ from oxygen, and stabilization from atom
production minus free and diverted atoms. Collider change is O plus
O + O₃ and abstraction extents. This checks the balance equations and
integration independently of the stoichiometric matrix, while leaving
the rate convention itself untested by this comparison.

BDF uses relative tolerance 2×10⁻¹² and absolute 10⁻¹⁴ ppb
(10⁻²⁰ for O). Four-point Gauss integration on each subinterval checks
dose independently of Radau against 86400 J_peak/π. The files give
absolute dose errors and maximum state or extent differences in ppb.
The 2×10⁻⁵ ppb agreement gate is separate from the 0.1 ppb science
criterion. For dark titration, NO/(NO + 35) decays exponentially from
1/8 with frequency 35 times the ppb-based titration coefficient.

The [disk check](restart.py) stops the high background all-mode day at
21600, 32123 or 64800 s, writes clock, history identity, case, states,
extents and dose, then verifies the file against its external digest.
It starts a fresh Radau solve and compares the joined day to uninterrupted
integration. This tests solver continuation only. It makes no native
checkpoint or bitwise reproducibility claim. The tests also inject
corruption, mismatched inputs, clock errors and spurious night production.

Both writer and reader require the canonical Case and the versioned
half-sine law, including peak, open light interval and zero exterior.
Every disabled channel must have exactly zero extent. A separately
retained digest checks file integrity. The producer and code must
still be trusted. These checks cannot prove that a producer integrated
every permitted flux correctly.

At every stored and resumed time, compare accumulated dose to
2 J_peak D sin²(π u / (2D)) / π, with D = 43200 s and u the elapsed
daylight capped at D. This form avoids subtraction near dawn.
For interior samples, including cubic dense interpolation, use the
Radau error scale 10⁻¹¹ + 2 × 10⁻⁹ times the analytic dose (absolute
plus relative tolerance). Require exact zero through dawn and for
all-dark controls, relative error ≤10⁻¹² at the split and sunset,
and unchanged dose and light extent thereafter.

### Numerical results and native control

In the saved CPU replay (Python 3.12, NumPy 2.3.4, SciPy 1.16.2),
refinement changed states and extents by at most 4.99 × 10⁻⁷ ppb.
BDF differed by at most 5.11 × 10⁻⁷ ppb. The worst change residual
was 1.05 × 10⁻¹⁹ mol or less. The largest increase in gas inventory
was 2.01 × 10⁻⁹ mol or less. The minimum ΔO₂ was −15.121 ppb
rounded to three decimals. The most negative atom and other trace
residuals were about −6.12 × 10⁻¹⁷ and −1.00 × 10⁻¹⁵ ppb.
The separate 137 s Radau and ramp restart differences were below
4 × 10⁻⁷ ppb. At both knots the common outputs agreed exactly on
this run.

The [native checks](controls.py) use the existing cycle mechanism and
RK23 budget with fresh inventories at 79397 Pa and the same converted
titration rate as the prompt calculation. The original fixture uses
79397.239 Pa and a different fixed rate. Native comparisons cover
prompt only. Native RK23 never integrates microsecond atoms here.

At 300 s knots compare all three traces, the reported oxygen change
and both extents against a reduced prompt Radau solve split at every
knot. The [control results](results/controls.json) give maximum matched
errors below 1.6 × 10⁻⁹ ppb across dark, constant 0.01 s⁻¹ and
piecewise-linear high background histories. Check integrated J against
zero, 86400 J_peak or 300 J_peak cot(π/288), respectively, requiring
exact darkness or relative error ≤10⁻¹².

Replacing the analytic half-sine by straight lines between knots
reduces dose by 3.9664 × 10⁻⁵ in relative terms. At common knots this
changes traces by up to 0.000107 ppb and gross extents by 0.0918 ppb.
These are forcing differences. The main matrix retains the analytic
half-sine throughout.
