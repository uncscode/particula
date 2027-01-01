# Los Alamos sunlight case v1

How would sunlight redistribute 20 ppb of NO₂ among NO, NO₂ and O₃ in
a closed box over a day? [The input contract](case-v1.json) fixes that
question before evaluation. **Only the invented fixture is admitted.**
The [source and rights ledger](sources.md) explains why there is no
physical day or field validation. Check the specification offline from
the repository root with `python -m pytest scripts/tests/sunlight*py -Werror`.

A [separate atomic oxygen comparison](high_altitude/comparison.md)
tests how repeated cycling affects the prompt approximation under
imposed light. It has its own dry box, rate convention and input contract.
The v1 admission and results below remain unchanged.

The [worked CPU example](../../docs/studies/examples/custom-processes/no2_day.py)
takes the prompt limit of that separate comparison. It uses five-minute
linear segments for the imposed half-sine and the C19 temperature law.
It does not use the v1 radiative fixture or its fixed titration coefficient.

The [sky integration controls](high_altitude/sky.md) test angular weights,
beam geometry and polarization on manufactured fields. They supply no light
to either chemistry study.

## Air and clock

Use both endpoints, local midnight July 1 to local midnight July 2, 2025
(MDT, UTC−06). The primary interface is immediately above the rounded
2 km ground for comparison with the [prior supplied histories](../../docs/data/gas-chemistry/daylight.txt).
Keep the station elevation (2185.7208 m) as a separate sensitivity. Rebuild
pressure, temperature, density and gas depths consistently there before
use. Record box minus column surface T and P even in the primary case.
Coordinates describe the station, not the forecast grid.

The primary ideal gas box has fixed T, P and volume. Treat the remaining
mole fraction as inert N₂ for collisions. Use the initial air concentration
P/(RT) throughout reporting. Multiply wet ppb by 10⁻⁹ and this concentration
for mol/m³, then by kg/mol for GasData or by m³ for inventory in mol.
For a separate humid case multiply dry fractions by (1 − water mole
fraction) first. The background and all-dark controls are synthetic choices.
The latter starts with 5 ppb NO to exercise titration at J = 0.

In species order from the file, net changes are products minus reactants
per event. The light rate is J[NO₂] with branching included once.
NO₂ → NO + O(³P) followed by O + O₂ + M → O₃ + M consumes O₂ even
at zero kinetic order in O₂. Titration returns NO₂ and O₂ at k[NO][O₃].
Require minimum O₂ fraction ≥ 0.2095 − 20×10⁻⁹ (allow roundoff) and
a worst-case O lifetime below 1 ms and below 0.001 of the shortest
forcing or bulk chemical timescale. Require competing losses below 0.1%
of atom removal across bounded input uncertainties and verify their
cumulative trace effect below 0.1 ppb. These are study tolerances.
Repeated cycling can exceed the cumulative limit even when the
instantaneous screen passes. Failure or missing bounds stop physical
interpretation.

Use an inert particle carrier. Exclude particle processes, emissions,
transport, deposition, VOC and HOₓ chemistry, other photolyses, evolving
weather and feedback. Prescribe overlying ozone once, independently of
box ozone. The cycle conserves NOₓ and O₃ + NO₂ and cannot establish
regional ozone production. The prior isolated exponential decay is
inapplicable to the cycle.

## Original fixture

All three contiguous cells are constant on their interiors, left closed
and right open with the final endpoint included. Use only the stated
box T and P. The field is spectral actinic flux density (W m⁻² m⁻¹),
integrated over all directions per metre of vacuum wavelength.
Absorption excludes branching. The last illuminated
cell has zero yield. No support outside the edges is implied. Use the
listed field, its double and exact darkness. The synthetic k is constant
only for this fixture. All values are invented, exact by construction,
with no instrument, calibration or physical uncertainty.
The [daily forcing replay](day.md) uses the separately frozen
[optical fixture](optics-v1.md). The [closed cycle](cycle.md)
checks the reaction solver separately. Any synthetic column calculation must
use original synthetic optical inputs only, including illumination,
gas depths, scattering and surface properties. Version that optical
fixture separately before evaluation. Keep AFGL and reference solar
data outside the synthetic case.

## Convert the invented spectrum to J

Run this short conversion check from the repository root. Elapsed times
label the three controls. They have no relation to actual illumination
at local midnight.

```python
from itertools import pairwise
from studies.sunlight.spectral import Cell, Spectrum, integrate, load_case

case = load_case()
fixture = case["fixture"]
field = tuple(fixture["scalar_energy_W_m2_m"])
spec = Spectrum(
    cells=tuple(Cell(a, b) for a, b in pairwise(fixture["vacuum_edges_nm"])),
    source="original-synthetic",
    coordinates="vacuum-nm",
    angular_basis="actinic-4pi-at-box",
    temperature_k=case["temperature_K"],
    pressure_pa=case["pressure_Pa"],
    branching_included=False,
    kind="density",
    units="W/m^2/m",
    times_s=(0, 10, 20),
    flux=(field, (0, 0, 0), tuple(2*x for x in field)),
)
result = integrate(spec)
print(result.bands_per_s, result.history["series"]["values"])
print(result.history_sha256)
```

Use built-in tuples for times, cells, flux rows, the collection of rows,
quadrature nodes and weights. This keeps the order used for integration
identical to the order recorded in the input digest.

Each row covers 350–356 nm without gaps or overlaps. Split cells at
352 and 355 nm and at every change in the field. Use the scalar field
over all directions without a cosine factor. Only vacuum coordinates
are accepted. Air densities would require a Jacobian or conserved
photon totals. Never relabel external spectra as invented inputs.

For spectral actinic flux density F in W m⁻² m⁻¹, use F λ/(hc) × 10⁻¹³
with λ in metres to get photons/cm²/s/nm. This is a flux per wavelength,
distinct from energy per volume. The midpoint is exact for constant F
because the conversion is linear in wavelength. For spectral photon flux
use `kind="density", units="photons/cm^2/s/nm"` directly. Multiply by
width in nm, absorption in cm²/molecule and the branch fraction once.
For photon totals use `kind="integral", units="photons/cm^2/s"` with
one value per cell. These already include the width.

For sampled densities replace a cell with, for example,
`Quadrature(350, 352, (350.1, 351.4), (0.5e-9, 1.5e-9))` from the same
module. Supply one value per increasing node in each row, in cell order.
Each interior boundary belongs to the cell on its right. Positive metre
weights replace widths. Their sum must match the interval length within
10⁻¹⁴ relative using either the shortest decimal spellings of the edges
or the exact difference of their binary64 values. For example,
`(351.001 - 351.0) * 1e-9` and `1e-12` both describe a 0.001 nm cell.
The adapter scales accepted weights proportionally to the decimal width
so a constant integrand gives the same result under either convention.
The nodes and weights must still resolve the spectral product.

The adapter rejects subnormal inputs. It sums contributions as exact
fractions within each band and across bands before conversion to
binary64. A tiny node contribution can therefore enter a normal band.
Every reported band and total must be zero or positive, finite and
normal. A large total cannot hide an unrepresentable band.

The [adapter](spectral.py) checks the case against a fixed SHA-256 and
the ledger. It keeps per-band J in s⁻¹ in fixture order and returns a
linear `light` history starting at zero with gaps up to 300 s. Provenance
binds the case and input spectrum. The separate digest covers the entire
history as UTF-8 JSON with sorted keys and compact separators. Keep the
input and digest with any saved results. The digest detects changes
when compared with a trusted copy.

## Acceptance criteria fixed before evaluation

- For a future physical case begin with a cloudless, aerosol-free AFGL
  column from 120 km down, Lambertian albedo 0.1, geometric center
  horizon and zero dark sky.
  Treat aerosol, terrain, twilight and cutoff changes separately. Compare
  against independent geometry and matched UV transfer at dawn, noon and
  dusk. Check energy closure with irradiance. Keep low-light absolute
  residuals. In the guide's separate [10 s horizon sensitivity](../../docs/guide/processes/gas-chemistry.md#check-sensitivity-to-the-sunrise-cutoff),
  the isolated aerosol-free 06:30 MDT result fell from 6.316 to 5.736 ppb
  when integration began at 05:00 instead of sunrise. Resolve both
  crossings explicitly.
- Require verified common vacuum support throughout 300–422 nm including
  the threshold, plus independent upper envelopes of scalar photons and
  branch action over **both** omitted tails at every time. Include gaps,
  edge fractions and wavelength uncertainty. Never fill missing support
  with zero. Sum bounds before comparison. Require omitted dose and
  maximum instantaneous error each below 1% of the corresponding retained
  dose and peak J, and rerun with the envelopes for <0.1 ppb maximum
  trace change. Without bounds a partial integral is diagnostic only.
  Require a second independent transcription and unit check at both edges,
  398, 399, 400, 420 and 422 nm and every temperature before admission.
- Require nonzero analytic integrals within 10⁻¹² relative and exact dark
  zeros. Compare each trace gas with an independent reduced ODE at every
  saved time within 2×10⁻⁵ ppb absolute. For each molar invariant allow
  10⁻⁹ times initial NOₓ moles plus 64 ulps of its own initial inventory.
  Test trace budgets separately from bulk oxygen, reconstruct changes
  from both extents and require identical same-schedule restart.
  Tighten solver tolerances tenfold and halve outer steps separately.
- Compare 300, 150 and 75 s sampling plus one-sided horizon refinement
  to 10 s. Refine streams, layers and spectrum independently over at least
  three levels each. Final two levels must agree within 1% of finer dose
  and peak J, 0.1 ppb per trace at common times and 60 s in peak timing.
  Check cancellation or nonmonotone changes with another level. Stop if
  unresolved. Profile three solar angles first. Per investigation cap
  usage at one CPU worker, two hours wall time and 5 GiB saved. Log cost.
- Separate numerical error from systematic shifts. Carry coherent
  calibration and molecular shifts across wavelengths and time, varying
  T jointly with both molecular functions and k. Vary column ozone,
  aerosol optical properties and height, albedo, altitude and horizon
  separately and in joint bounding cases through J and chemistry.
  Report ranges and dominant effects. Unknown bounds block qualification.
  No probability model or observational holdout is assigned. Require a
  new version before tuning or changing criteria, inputs or holdouts.
