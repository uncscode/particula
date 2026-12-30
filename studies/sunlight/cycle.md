# Replay the synthetic closed cycle

How much NO remains after the light turns off? Titration continues
in darkness, so the answer depends on the available ozone. This
[case](README.md) exercises numerical coupling only. Neither the
[illumination](day.md) nor the molecular inputs describe a measured
or qualified Los Alamos day. The prompt O₃ assumption is imposed.
The [source and competing-loss gates](sources.md) remain open.

Run from the repository root in a fresh output directory. No network,
GPU or external spectral files are needed. The short tests cover pulses,
constant light, equilibrium, zero light, disabled titration, reaction order,
previous versus linear interpolation, and rejection paths.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -Werror scripts/tests/sunlight*py
python -Werror -m studies.sunlight.validate_cycle .artifacts/synthetic-cycle
```

The [driver](validate_cycle.py) regenerates all 16 optical records.
It checks each file against a SHA-256 computed before writing it,
then checks the history, case and spectral provenance before binding.
Keep the input files, manifest, results and code revision together.
Discard incomplete runs. A completed run ends with `comparisons.json`.
The separate dark control uses the baseline clock with explicitly zero
frequencies and its own provenance.

For a shorter replay of just the clean box, read each row in NO, NO₂,
O₃ order. Time is elapsed seconds from 06:00 UTC on July 1, 2025,
midnight MDT. Extents are cumulative mol per 0.25 m³ box in light,
titration order. O₂ is reported separately in mol/m³.

```python
from studies.sunlight.cycle import trajectory
from studies.sunlight.day import run_day

clean = trajectory(run_day()["history"])
print(clean["trace_ppb"][-1], clean["extents_mol"][-1])
print(clean["errors"])
```

## Independent checks

The [cycle](cycle.py) uses the native CPU owner with RK23, relative
tolerance 10⁻⁹ and absolute tolerance 10⁻¹⁹ mol/m³. The light channel
consumes NO₂ and O₂ but only NO₂ enters the first-order rate. Titration
consumes NO and O₃ and returns both NO₂ and O₂. Each calculation uses
fixed initial air density. There is no exchange with the particle carrier.

At each forcing interval a separate DOP853 solution advances only NO₂
in ppb with relative tolerance 10⁻¹³ and absolute tolerance 10⁻¹⁴ ppb.
For NO₂ amount x, fixed NOₓ N, fixed O₃ + NO₂ X, and conversion C
in mol/m³ per ppb, the derivative is k C (N − x)(X − x) − J x.
The oracle constructs each slope from the two knots, or holds the
left value for a previous-value series. It integrates J x on each
dense polynomial with five Gauss points and adds Δx to obtain gross
titration. Equal errors in the extents could otherwise cancel.

At every saved boundary require agreement within 2 × 10⁻⁵ ppb for
each trace and each extent expressed as equivalent ppb. Recover the
O₂ change from Δx with an additional 64 ulps of initial O₂. Separately
compare signed changes against both extents and check N, O, NOₓ, X,
total moles and mass. Residuals in `errors` use mol except for mass
(kg) and fields marked ppb. Use 10⁻⁹ of initial NOₓ mol plus 64 ulps
of each initial inventory. Convert the first term to kg with the
lightest molar mass. Bulk oxygen never sets the trace error allowance.

Disk checkpoints at 30025 s inside a ramp and 30300 s on a knot
resume with new bindings. Compare clocks, gas arrays and entire
reports through midnight on the same schedule, then compare all final
archive members byte for byte. ZIP timestamps are excluded. A changed
mechanism, rate history or provenance invalidates the restart.

## What the saved times show

On the 300 s grid the largest clean NO and O₃ were both 0.963431 ppb
at 13:40 MDT. NO₂ reached 19.036569 ppb there. At the next midnight
the three values were 0.169119, 19.830881 and 0.169119 ppb. The light
and titration extents were 8.25037 × 10⁻⁸ and 8.10364 × 10⁻⁸ mol.
Their difference explains the small net change despite repeated cycling.

With 40 ppb initial O₃ the peak NO fell to 0.0244133 ppb at 13:10 MDT.
O₃ then reached 40.0244133 ppb and NO₂ fell to 19.9755867 ppb.
The larger ozone reservoir increases the NO removal rate. These are
sampled extrema. The 60 s timing gate applies to the [resolved J
peaks](day.md). The coarser chemistry output cannot determine
continuous peak times to that precision.

In the all-dark box the light extent stayed zero. The initial 5 ppb NO
titrated toward zero, leaving 25 ppb NO₂ and 35 ppb O₃ to reporting
precision. For an independent check set r = (5/40) exp(−35 C k t).
Then NO in ppb equals 35 r/(1 − r). The late numerical NO tail becomes
subnormal and eventually stops changing. Its relative accuracy and
time of depletion are unresolved. The maximum absolute NO difference
over the day was below 1.2 × 10⁻¹⁰ ppb.

## Sensitivity to numerical and imposed changes

Each row gives the largest absolute difference over all three trace
gases at common 300 s outputs. Compare adjacent resolutions with
all other settings fixed. The last two columns must each stay
within 0.1 ppb. All saved clean NO peaks in these sequences fell
at 49200 s.

| Resolution sequence | First pair (ppb) | Second pair (ppb) | Last pair (ppb) |
| --- | ---: | ---: | ---: |
| Seconds 300, 150, 75, 37.5 | 0.0001430 | 0.00003567 | 0.00000892 |
| Streams 2, 4, 8, 16 | 0.005319 | 0.0006384 | 0.00004587 |
| Layers 2, 4, 8, 16 | 0.001428 | 0.0004343 | 0.0001207 |
| Nodes per band 1, 2, 4, 8 | 0.004140 | 0.001032 | 0.0002579 |

The signed stream differences in NO at the times of largest
discrepancy reversed twice. The extra 16-stream comparison reduced
the maximum discrepancy by more than a factor of ten. The comparisons
use absolute differences at each time so opposite signs across the day
cannot cancel. In the baseline, tightening both tolerances tenfold
changed traces by less than 3 × 10⁻¹⁶ ppb. Halving the outer step
to 150 s separately gave identical traces at common times. Every
150 s boundary already lies on the baseline 75 s forcing grid, where
the solver splits its integration. Identical segments are expected.
The restart at 30025 s adds an off-grid split inside a linear ramp.
The one-second internal step ceiling remains in force in both tests.

Adding the fixed aerosol decreased NO by up to 0.102686 ppb at
08:10 MDT. The 1° cutoff and 5° terrain controls decreased NO by
up to 0.000281 and 0.009294 ppb respectively. O₃ changed with NO
and NO₂ in the opposite direction. These controls change the imposed
boundary conditions. The aerosol effect exceeds the 0.1 ppb numerical
refinement threshold and illustrates sensitivity to those choices.
None supplies a bound on missing wavelengths, competing oxygen chemistry
or a real atmosphere.

## Replay cost and residuals

On one Linux CPU worker with Python 3.12.12, NumPy 2.3.4 and SciPy
1.16.2, the complete replay took 254 s and used about 7.5 MiB of
disk. Across all 21 trajectories the largest trace and gross-extent
errors were each below 1.2 × 10⁻¹⁰ ppb. The largest NOₓ and odd
oxygen residuals were below 1.4 × 10⁻²² mol. The largest oxygen
atom, total mole and mass residuals were below 2.3 × 10⁻¹⁶ mol,
1.2 × 10⁻¹⁶ mol and 3.6 × 10⁻¹⁸ kg respectively. Both same-schedule
restarts matched exactly. Digests and roundoff refer to this runtime.
