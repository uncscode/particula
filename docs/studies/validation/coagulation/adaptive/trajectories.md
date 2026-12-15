# Adaptive CUDA coagulation trajectories

A collision pass can produce several mergers or none. In the
[worked CUDA example](adaptive_coagulation.py), the first 100 s took
eight passes for the smaller population. The sampler accepted 30 mergers,
leaving 4,970 of the original 5,000 particles. Use the pass count to
estimate work and the merger count to check the change in particle number.

## Adaptive outer intervals on native CUDA

Two synthetic, unit-weight cloud populations reached 600 s in six 100 s
observation intervals. Both used seed 17, 283.15 K, 101325 Pa, combined
Brownian, SP2016 settling and ST1956 shear, dissipation 10⁻⁴ m² s⁻³ and
fluid density 1.2 kg m⁻³. Total concentration was 2,000 cm⁻³, with 10% of
the slots assigned to droplets. Each run exhausted a one-pass limit,
checkpointed the committed state, and resumed with a 128-pass ceiling. Each
accepted pass was limited to 256 scheduled trials per box. These two
resolutions cover a subset of the conditions in the original 300-case campaign.

The table records the [qualification run](../direct-coagulation/qualification.md)
at `410d6bc858` on an RTX 5060
with Warp 1.11.1, Python 3.12.12 and NumPy 2.3.4. Read each list of passes
from left to right, one entry per 100 s interval.

| Initial slots | Accepted passes in successive 100 s intervals | Mergers | Live + rollback bytes | Synchronous step time |
| ---: | --- | ---: | ---: | ---: |
| 5,000 | 8, 9, 10, 10, 10, 10 | 184 | 503,876 + 503,876 | 0.56–0.68 s |
| 10,000 | 16, 18, 18, 19, 22, 22 | 433 | 964,516 + 964,516 | 4.13–5.35 s |

With unit weights, subtract the cumulative mergers from the starting
count. The runs finished with 4,816 and 9,567 active particles. Charge
remained zero and both relative mass drifts rounded to zero in fp64.
These balances check the accounting. The
[Gillespie comparison](../native-sampling/convergence.md) tests how closely
a separate sampling calculation tracks a continuous-time reference.

### Compare the two timing records

The table includes the cost of restore-point copies, graph replay and
status readback. A second status check on the idle stream took 105–142 µs.
The [saved example](adaptive_coagulation.py) used revision `bba19575e4`.
It reproduced the pass and merger totals, with step times of 0.58–0.70 s
and 4.20–5.42 s respectively. The idle check took 123–190 µs. Compare the
counts across runs and use the timing range from the run you are citing.

### When a fixed step stops fitting

A separate two-box, three-material fixture isolates evolving disjoint-pair
capacity. At seed zero, a fixed 0.1 s step passes in both boxes. After the
first merger in box zero, five active particles permit only two disjoint
trials. Its live majorant is 2.5088956262 × 10⁻¹⁵ m³ s⁻¹ on both Warp
CPU and CUDA. Both boxes need three trials at 0.1 s and complete the
interval in two admitted 0.05 s passes.

The focused tests compare complete particle, field, collision, RNG and
checkpoint state after a rejected composed step. They check ordinary versus
captured continuation, ordered direct collisions against manual replay,
independent work limits, ULP boundaries, nonfinite demand and cohort
accounting. A separate Warp CPU comparison uses 32 independent seeds per
arm over 0.2 s. The adaptive 0.1 s and fixed 0.0125 s arms compare merger
counts and mean squared active radius against four combined standard errors.
The adaptive and refined arms averaged 5.28 ± 0.19 and 4.88 ± 0.24 mergers,
respectively. Their mean squared active radii were 1.077 ± 0.021 and
1.041 ± 0.032 µm² (mean ± one standard error across seeds). Both
differences fall within the specified band for this small fixture.

From a [development checkout](../../../../contribute/setup.md), run the
focused tests to check rejection and recovery. The second command requires
native CUDA and replaces the saved example results. Use it only when
refreshing the published calculation.

```bash
python -m pytest particula/execution/tests/coagulation_subcycling_test.py -q -Werror
python scripts/docs_examples.py refresh adaptive-coagulation
```
