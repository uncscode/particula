# Synthetic atomic oxygen box

How much can repeated cycling amplify a small diversion of O(³P)? This
offline control implements the chemistry needed to ask that question.
The imposed histories and central rate choices replicate earlier exploratory
calculations. The inputs and interventions were fixed before this evaluation.
They carry no measured or modeled sunlight, atmospheric prediction or
physical rate qualification. The existing synthetic cycle retains its own
inputs, including its separate fixed titration coefficient.

See the [24-hour comparison](comparison.md) for the paired results,
uncertainty stresses and offline replay command.

Run `python -m pytest -Werror scripts/tests/sunlight_chemistry_test.py` from
the repository root. To inspect a single trajectory in Python use

```python
from studies.sunlight.high_altitude.chemistry import Case, integrate

run = integrate(Case("all", "background", 0.01), samples=[43200])
print(run.states[-1, :6], run.stored_by_source[-1], run.pressure_pa[-1])
```

## Fixed inputs

[Case](chemistry.py) defines `particula.sunlight.synthetic-oxygen/1`. Start
at 2025-07-01 06:00 UTC (midnight at fixed UTC−06) and advance 86400 SI
seconds. In a dry 0.25 m³ ideal gas box hold temperature, volume and
balance N₂ inventory fixed. Start with 0.2095 O₂ mole fraction. The
reference is 275.154 K and 79397 Pa. The separate 1, 2 and 3 km labels
select (281.7 K, 89879.999 Pa), (275.2 K, 79500 Pa) and
(268.7 K, 70120.001 Pa) under identical forcing. These are prescribed
sensitivity inputs without weather or altitude attribution.

Start NO, NO₂ and O₃ at (0, 20, 0) ppb for clean, (0, 20, 40) for
background and (5, 20, 40) for dark. O and NO₃ start at zero. Use zero
J in darkness and a half-sine between elapsed seconds 21600 and 64800
for lit cases with peak 0.001 or 0.01 s⁻¹. Branching is included once.
A ppb always means 10⁻⁹ of the initial air inventory. For pressure P₀
in Pa, C = 10⁻¹⁵ P₀/(k_B T) molecules cm⁻³ per ppb. Multiply a molecular
pair coefficient by C and both ppb amounts for ppb/s. Current total
density is C(10⁹ + Δgas), including changes in O₂ and all traces.

## Rate provenance and interventions

[Burkholder et al., JPL Publication 25-1, Evaluation 20 (2025)](https://doi.org/10.48577/jpl.KFQ0TZ)
provides the convention in [rates.py](rates.py).
[Deposit v1.0](https://dataverse.jpl.nasa.gov/api/datasets/:persistentId/versions/1.0?persistentId=doi:10.48577/jpl.KFQ0TZ)
lists [file 100158](https://dataverse.jpl.nasa.gov/api/access/datafile/100158)
as unrestricted under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
The downloaded PDF SHA256 was
`835496c8fd180b29ff9fc456e038dc8fd34e829e5f6e00346b0837ad71b4169c`.
The deposit lists MD5 `fe4c9048ec4e113e27c7eac31f2fd8fb`. The PDF
itself carries a 2025 California Institute of Technology copyright notice.
We use selected equations and numerical parameters for calculation.
No third-party tables or figures are distributed.

Use the Arrhenius fits for O + O₃, NO + O₃ and NO₂ + O₃ (PDF pages
19 and 85, A1, C19 and C21). The dry inputs lie inside their respective
220–409, 195–443 and 231–362 K experimental ranges. Apply Eqs. 2.1–2.6
(pages 464–465) with the 298 K reference in the formulas despite the
300 sublabels on page 468. Use air low-limit stabilization for O + O₂,
with no inferred high limit, and full falloff for O + NO and O + NO₂
(pages 468, 473, 475, 518–519). Multiply k₀ in cm⁶ molecule⁻² s⁻¹ by
current M once. Effective coefficients are in cm³ molecule⁻¹ s⁻¹.
The stabilization note A1 on page 473 averages studies in N₂ and Ar
at 200 < T < 268 K. All four dry pairs extrapolate above that range.
The evaluation also reports agreement with Hippler et al. and a fit
to their lower-pressure N₂ data down to 100 K. That comparison leaves
transfer to these dry boxes, low-limit applicability and falloff uncertain.

Prompt combines light and stabilization into NO₂ + O₂ → NO + O₃ with
rate J[NO₂]. Delay resolves the intermediate. Both include NO titration.
Return, abstraction and association each add just one sink to delay.
All adds those three and O + O₃. The seventh mode omits only association
from all. These switches suppress fluxes without renormalizing. In every
case K1 abstraction uses the intercept times (1 − k_assoc/k∞), even with
association switched off.

The stress factors come from C19 on PDF page 85 (titration), A1 on
468 (stabilization), K1 on 518 (total rate at low pressure) and the
K1 note on 519 (NO₃ formation).
For F(f,g) = f exp(g |1/T − 1/298|), g in K, slow and fast divide or
multiply titration alone by F(1.07,130). Separate loss stresses divide
stabilization by F(1.10,50)ᵖ and multiply the K1 intercept by F(1.06,80)ᵖ
and post-falloff association by F(1.35,100)^(±p), p = 1 or 2. Recompute
abstraction with unchanged k∞. At fixed state the derivative of
2 k_abs + k_assoc with respect to k_assoc is 1 − 2 k_int/k∞.
This weighting follows from the O₃ deficit after removing the NO
change. It can reverse sign when the intercept increases.
K1 notes about 2.2-fold disagreement
between pressure studies. The intercept stress borrows low-pressure
total-rate factors. These choices give no statistical interval, pressure
covariance or worst case.

Thermal NO₂ + O₃ → NO₃ + O₂ is off by default. Its separate central
reference challenge can sequester NOₓ and obscure diversion. Report NO₃
from association and thermal events separately. Terminal storage is a
bookkeeping choice with no physical bounding interpretation. Missing
processes include ozone photolysis as an atom source, NO₃ photolysis,
recycling and N₂O₅ chemistry.

## Numerical controls

SciPy Radau splits at light edges. Prompt uses an exact Jacobian to avoid
finite differences probing inactive species outside the density domain.
The native photolysis budget uses
RK23 and excludes ROS3. Native mechanism tests check signed changes and
orders only. State columns follow SPECIES with ΔO₂ in place of O₂,
then CHANNELS gross extents in ppb and dimensionless integrated J.
Implicit stages may be signed. Check nodes and requested dense samples
without clipping. Concentrations must be at least −10 absolute tolerances
(10⁻¹¹ ppb for traces and ΔO₂, 10⁻¹⁷ for atoms). O₂ may drop at most
20 ppb plus 64 inventory ulps. Gross integrals allow 64 ulps at their
own scale with a unit floor for roundoff.

For extents e (O + O₃), g (abstraction), w (association), h (thermal)
and atom amount u, require Δgas = u + e + g, ΔNOₓ = −w − h and
Δ(NO₂ + O₃) = −u − 2(e + g + w + h). Check these, N, O, mass in
equivalent mol and reconstruction within 10⁻⁹ of initial NOₓ mol in
changes. Only the additional inventory checks allow 64 inventory ulps.
Require exact zeros for light and atom channels through sunrise and for
the entire dark control. Residual atoms may decay after sunset.
Require relative dose
error ≤10⁻¹² for lit days and absolute refinement agreement ≤2×10⁻⁵ ppb.

The separate prompt criteria require competition below 0.1%, lifetime
below 1 ms and 0.001 times the shortest forcing or bulk timescale,
and cumulative trace effects below 0.1 ppb. Numerical agreement alone
cannot establish these criteria. The comparison does not clear physical use.
