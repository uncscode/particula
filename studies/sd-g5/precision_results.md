# CUDA resolves both effects in the four-member chamber

At 0.24 s, the 32 fresh paths passed the [development screen](precision.md).
Relative to growth alone, collisions reduced mean wet area by **27.00%**
and increased net vapor uptake by **3.687 × 10⁻²⁴ kg per box**. Both
gross transfers fell, release by more than uptake. The intervals below
combine the two Bonferroni procedures and the measured numerical shifts.

| Signed effect | Mean | Path SD | Widened interval |
| --- | ---: | ---: | ---: |
| Wet area reduction (%) | 27.004 | 7.409 | 23.919 to 30.089 |
| Extra sink (10⁻²⁴ kg) | +3.687 | 0.974 | +3.281 to +4.093 |

The Student limits lay outside the bootstrap limits on both sides.
The maximum absolute paired shifts were 1.155e-11 in area fraction
and 1.047e-32 kg in extra sink. This small sample cannot establish
coverage, resolve rare outcomes or rule out shared numerical bias.
The [earlier CPU pilot](report.md) used different streams and remains
separate. No candidate, held-out data or full scoring workload was tested.

| Endpoint | Growth alone | Coupled mean | Path SD |
| --- | ---: | ---: | ---: |
| Individuals | 4 | 1.65625 | 0.48256 |
| Wet area (m⁻¹) | 14.2258 | 10.3843 | 1.0539 |
| Second wet volume moment (m³) | 2.550e-31 | 7.256e-31 | 2.224e-31 |
| Mixed fraction | 0 | 0.750 | 0.336 |
| Vapor loss (kg) | 1.16987e-22 | 1.20674e-22 | 9.742e-25 |
| Film gain (kg) | 1.16987e-22 | 1.20674e-22 | 9.742e-25 |
| Accepted U (kg) | 5.55407e-22 | 4.61874e-22 | 8.997e-23 |
| Accepted E (kg) | 4.38421e-22 | 3.41200e-22 | 9.017e-23 |

## Decisions and sensitivity

Each schedule gave 75 jumps, 61 before 0.12 s and 14 between 0.12
and 0.24 s. Eleven paths ended with one individual and 21 with two.
Every common prefix extended through the last event. No pair, clock
classification, count or final wet bin changed. Five joint bins had
zero observed spread. This sample cannot determine their precision.

All 465 jump and observation frames preserved the core inventories and
inert lane. Maximum absolute discrepancies against U − E were 3.58e-35 kg
for film and 1.36357345e-36 kg for vapor. The maximum difference between phase
changes was 3.55e-35 kg. All 17 tight CPU frame comparisons passed, with
relative time errors below 6.30e-10 and mass errors below 3.13e-9 times
CPU gross exchange.

Across 411 wet flights the minimum clearances beyond the tie-edge, moving
and origin budgets were 0.0344351, 0.0344351 and 0.0344350 in dimensionless
integrated hazard. All three minima occurred on the grid schedule for
path 52,400,008.
The nearest events cleared the two clocks by 0.003035 and 0.008141 s
after timing uncertainty. The 704 visited nonterminal boundaries cleared
their probability budgets by at least 0.0005414. No ambiguous decision
occurred. Altered fixture journals that preserved a winner or tie branch
failed the additional checks.

All 96 paired mean checks passed. The last column divides the largest
absolute mean shift by its quarter allowance. Tightening growth shifted
mean U and E by −1.264e-30 and −1.262e-30 kg respectively.

| Schedule | 32 wet paths (s) | One control (s) | Max event shift (s) | Largest ratio |
| --- | ---: | ---: | ---: | ---: |
| Base | 0.5200 | 15.6011 | — | — |
| Growth | 1.0921 | 0.2947 | 1.17e-10 | 6.294e-7 (U) |
| Hazard | 0.5273 | 0.1395 | 5.23e-11 | 3.062e-10 (E) |
| Grid | 0.6286 | 0.1625 | 1.27e-10 | 1.301e-7 (U) |

## Measurement scope

These are single synchronized elapsed times for [paths](cuda_path.py).
The first control includes 15.455 s of cold compilation. Other calls
used the compiled module. The two-effect reduction and bootstrap took
0.189 s after word generation and initial metric checks. The complete
evaluation took 31.242 s including admission, setup, CPU checks, audits,
output and cleanup. Peak Warp pool usage was 130,099,472 bytes.
These measurements support no throughput projection.

The original measurement used the protocol and runner frozen at
`4f4b884d5ab312c244e8dbf39bc35cae6a44f103` before sampling.
Use Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Warp 1.11.1 and
NVIDIA GeForce RTX 5060 on cuda:0 (driver 620.85.02). All 394 study
checks passed separately with CUDA required. The single run completed
without refusal or replacement. The retained JSON Lines journal has
SHA-256 `3afda057511cd64d1ebeb75bc05cc2ffeac5537c6fee06ee6589f95676a86e4b`.
It includes hashes of the eight flight archives. Timings vary on replay.

### Subsequent verification

The original runner scored reopened journals but compared in-memory paths
with the CPU reference. An altered archive could therefore escape the
comparison. The [updated runner](validate_cuda.py) hashes and opens the
same bytes, verifies exact membership and compares each flight array's
dtype, shape and field values with the device result. Scoring and CPU
comparisons now use the reopened paths.

Offline verification against the original hashes reproduced all 132
recorded path and control results and all 17 saved CPU comparison errors
exactly. The original in-memory arrays were transient. A separate literal
fixture tested the new in-memory comparison. No new study paths were drawn
and the elapsed times above remain those of the original run.

From the repository root, follow the [resource limits](precision.md)
for each command. Use a new private output directory for reproduction.
Replaying these IDs adds no independent samples.

```sh
G5_REQUIRE_CUDA=1 python -m pytest -q -s -x -Werror --no-cov studies/sd-g5/*_test.py
python -Werror studies/sd-g5/validate_cuda.py "$NEW_OUTPUT_DIRECTORY"
```
