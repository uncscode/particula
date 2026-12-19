# Can the CPU reference resolve a coupled chamber within one hour?

This is a development screen. Stop on a failed gate. Do not draw score
samples or build a candidate. A pass would still require a separate frozen
protocol. The dry 8,192-member result has no bearing on this small box.

## One case, one positive control

At 0.24 s compare the coupled mean to deterministic growth alone from
the same state. Start with four neutral unit-weight spheres A,A,B,B, each
with a 10 nm dry radius and 1e-21 kg of C. Each core mass is its density
times 4π(10 nm)³/3. In 4e-16 m³ air (1e16 members/m³), initial particle
volume fraction is about 5e-8. Use [the reference laws](README.md) unchanged,
including SI constants, additive volumes, ideal mole activity, Kelvin
curvature, unit accommodation and current wet Brownian rates at 293 K,
101325 Pa. Gas in kg/m³ is [1e-6 inert, 4e-7 C] (about 65% of flat pure
saturation). This dilute, initially undersaturated box has positive
reservoirs and soluble cores with initial surface concentrations below
ambient. No thermal feedback, source or external sink. The high number
density gives order-one collision exposure per member on a short clock.
Mergers reduce area but also reduce curvature. Do not assume the sign of
the vapor response.

Use coupled.simulate, RK23 growth and RK45 hazard, README absolute
tolerance formulas, both relative tolerances 1e-8. For each path separately
tighten growth to 1e-9, tighten hazard to 1e-9, and insert an observation
at 0.12 s at original tolerances. Use zero kernel for growth alone on
the same schedules. Keep all accepted gross increments, never provisional
tails or interpolated gross totals. Require the reference audits at every
jump and observation (finite nonnegative reservoirs, inert lane unchanged,
two core inventories, one fewer individual per jump, both phase balances).
Manufactured zero flux requires exact zero gas change and gross totals,
with only the reference film addition rounding allowance. Test a same-grid
dry limit separately.

Use 32 independent PCG64 streams seeded by [0x47354450, id], IDs
51,000,000 through 51,000,031, drawing Exp(1) then U[0,1) per race.
Reuse tickets only for paired diagnostics. Bootstrap PCG64 seed
[0x47354442, 0]. Reserve prefix 0x47354453 and IDs from 61,000,000 for
future independent scoring, unused here. Record attempts before dispatch.
No retries, exclusions or replacements. Any refusal, missing path,
nonfinite result or budget violation disqualifies the case. Run serially
on one CPU thread, outer timeout 1,800 s including admission and setup,
kill grace 5 s. Stop early if elapsed pilot time reaches 1,500 s between
calls or the first full paired path takes over 40 s. Retain partial evidence.

## Effects and numerical checks

Use per-path area reduction 1 − A/A_growth where A = Σ4πr²/V in m⁻¹,
and extra net vapor sink S − S_growth in kg per box where
S = V(c_initial − c_final). Independently check film gain, U and E.
Report means, path spread and approximate simultaneous 95% intervals for
the two effects (two-sided Bonferroni Student t, 31 df, and 20,000
whole-path percentile bootstrap draws at the same tails). Take the outer
envelope and widen each end by the maximum paired absolute effect shift
over all paths and three perturbations. Require lower area limit ≥0.10
and vapor interval excluding zero. These are development diagnostics,
not guarantees of coverage or bounds on integration bias.

Compare event pairs, counts, times and final bins across perturbations.
Report any changed selection or clock classification. Require each
absolute paired mean shift ≤¼ of the corresponding scoring allowance,
including U and E separately on the gross scale. No claim of stability
at unresolved ties. At the endpoint record per-path number, A,
Σ(wet volume)²/V, fraction by count containing both cores, count and
A/B/C mass CDFs through wet radii 12, 15 and 16 nm (inclusive, divide by
each path's full count or material mass), and count shares in the four
resulting intervals including overflow crossed with A only, B only or
mixed. Keep the entire path as the sampling unit.

## Price a proposed comparison before any score

Start at 128 independent paths per stochastic cell. Compare candidate
means to one shared reference at both finest levels, collision then growth,
reverse and symmetric split. Include separate collision-only, growth-only
and full-cycle refinements. Use one case and one endpoint. Allow 1% of
reference means for number and area, 3% for the second moment, 0.02
absolute for each fraction, CDF and joint bin, and 1% of mean reference
U + E for **each** phase change and gross component. Zero exchange must
be exact as above. Reserve only one quarter of each allowance for
reference uncertainty and one quarter for refinement shifts including
their uncertainty.

For planning, project n = ceil((z × pilot SD / quarter allowance)²)
for each reference mean, floored at 128. Show marginal 95% and Bonferroni
normal estimates. Count all metrics across three orders, two levels and
four contrasts (reference discrepancy and three refinements), plus the
shared reference and its three sensitivity checks. A future test would
resample whole paths jointly across clocks, metrics and paired refinements,
drawing the independent reference once per replicate for reuse across
all comparisons. Recompute denominators and contrasts inside each draw.
Require simultaneous 95% intervals wholly within limits using Bonferroni
tails across the family. Indeterminate precision fails. Pilot plug-in
variances can miss rare events. Zero observed spread cannot certify zero
error. Candidate variance, cost and refinement remain unknown.

Price setup, control, reference and all sensitivity solves from measured
wall times. Include candidate and analysis work in the feasibility
decision. If reference alone projects above 3,600 s even giving all other
work zero cost, reject. Otherwise require credible upper bounds for the
whole evaluation within that limit or stop as unpriced. Never concatenate
runs to fit. No precision claim from throughput at 128 alone.
