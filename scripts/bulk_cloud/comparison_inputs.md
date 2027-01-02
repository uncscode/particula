# Initial warm collection controls

From the checkout, use `from scripts.bulk_cloud.comparison_inputs import
sample, initial_rates`. For example, `sample("B")` returns fresh unit-count
drops and `initial_rates("B")` evaluates a fresh copy at time zero. These
provisional closed boxes have only pure liquid drops. There is no activation,
condensation, evaporation, breakup, fallout, mixed material or ice. Initial
rates alone cannot establish rain onset, convergence or closure accuracy.

## Matched inputs

Each box has V = 2⁻¹⁹ m³, dry mass Md = 1.125 V kg (V in m³), temperature
285 K and ideal dry pressure ≈92,038 Pa. Temperature and pressure specify
the common environment. Only Md/V enters the bulk density conversion.
Water density is 1000 kg/m³. Use the stored xₜ = 2.6 × 10⁻¹⁰ kg, including
equality in rain. See the [SB2001 audit](../citation_coverage/sb2001.md)
for the mass split and the distinction between the kernel and closure.

With u = 2⁻⁴⁰ kg, A puts 64 drops each at 31u and 33u. B moves four drops
to 280u, leaving (4096 − 4 × 280)/124 = 24 units for each other drop.
Both have exactly 4096u in 128 drops, mean mass m = 32u, liquid loading
1.953125 g/m³ and zero rain. Dividing water and count by Md gives
qc = 1/576 kg/kg and Nc ≈ 5.96523 × 10⁷ kg⁻¹. Binary units keep both sums
exact before normalization. The separate `rainy` box adds two 2xₜ drops to
A (qr ≈ 0.000484675 kg/kg, Nr = 2/Md). It exercises accretion and one
distinct rain pair.

| Case | Mean cloud radius (µm) | Cloud drops above xₜ/2 | Distinct cloud pairs forming rain | xₜ − largest cloud mass (kg) | Minimum absolute cloud pair sum gap to xₜ (kg) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 19.080 | 0 | 0 | 2.300e−10 | 2.000e−10 |
| B | 18.024 | 4 | 502 | 5.341e−12 | 1.649e−11 |
| C | 17.039 | 1 | 4 | 9.218e−11 | 6.282e−13 |
| rainy | 19.080 | 0 | 0 | 2.300e−10 | 2.000e−10 |

Radii are number averages of (3x/(4πρwater))^(1/3). Radii at the mean
mass are 19.07–19.09 µm. The loadings (1.95–2.50 g/m³) and sizes lie in
the ranges of [Seifert and Beheng (2001), p. 272](https://doi.org/10.1016/S0169-8095%2801%2900126-0).
A and B deliberately depart from the assumed shape. Initial rain also
extrapolates beyond the rain-free fitting conditions. Hold ν = 0 throughout.

B has 124 × 4 mixed-size and 6 tail–tail crossings out of 8128 cloud
pairs. The [tests](../tests/bulk_cloud_comparison_inputs_test.py) compare
exact sums of represented binary masses against rounded sums, including
diagonals for the gap check. No initial classifications differ. A separate
boundary test shows why this need not persist after rounded mergers.

## C and its residual

The cloud mass law x^ν exp(−Bx) in SB2001 Eqs. (10)–(16) has mean
(ν+1)/B. At ν = 0 take B = 1/m. For a = xₜ/m and s = exp(−a), truncation
removes fractions s ≈ 0.000131891 of number and (1+a)s ≈ 0.001310147
of mass. Condition on cloud and restore 128 drops. This leaves zero number
residual and relative water residual −as/(1−s) ≈ −0.001178411 against A
(Δqc ≈ −2.046 × 10⁻⁶ kg/kg). Feed the actual projection to both schemes.

Split survival exp(−x/m) uniformly from 1 down to s. For a cell with right
survival r and probability p = (1−s)/128, its conditional mean in units of
m is −log(r+p) + 1 − (r/p) log(1+p/r), by integrating y exp(−y) for y = x/m.
One such drop per cell preserves conditional number and mass analytically.
Tests bound projected relative errors by 2 × 10⁻¹⁵ with exact empty rain.
The discrete second moment in units of m² is 1.98094336 versus 1.98711580
after continuous truncation and 2 before truncation. Replication cannot
recover the within-cell variance.

## Interpreting rates and scaling

The [distinct-pair reference](../../particula/dynamics/coagulation/particle_resolved_step/_cloud_pair_reference.py)
weights one-merger changes by K/(V Md) for each unordered physical pair
([Gillespie 1972, Eqs. 3–4](https://doi.org/10.1175/1520-0469%281972%29029%3C1496%3ATSCMFC%3E2.0.CO%3B2)).
Use SB2001 Eq. (4) on the parents, with no additional efficiency.
Each merger loses one total drop. A crossing removes two cloud drops and
credits one rain drop with their full water. The empirical mean field adds
half of each slot's diagonal contribution. Within a mass bin of count w
the respective weights are w(w−1)/2 and w²/2.

For integer L > 1, `sample("B", copies=L)` groups equal masses and scales
counts, V and Md together. Use Md = 1.125 times the returned volume.
Counts above 2⁵³ total are rejected. For this fixed spectrum the specific
distinct rate vector is mean_field + (distinct − mean_field)/L, using
the base vectors. B's crossing count becomes 496L² + (4L)(4L−1)/2.
The weighted bins are inputs for deterministic work. Direct enumeration
requires unit slots.

The corrected Appendix A rates assign xₜ to new rain and already include
conversion in the combined cloud number sink. Sum the four signed terms
once. [WRF v4.6.1 option 1](https://github.com/wrf-model/WRF/blob/d66e442fccc04111067e29274c9f9eaccc3cef28/phys/module_mp_kessler.F#L205-L212)
supplies the [continuous Kessler limit](../../particula/dynamics/bulk/kessler.py).
Add its two mass rates for rain and subtract the same sum from cloud.
Kessler has no number equation. Identical A/B input forces identical
initial rates within each bulk scheme even though the pair transfers differ.
