---
description: Convert sphere cross sections and a size distribution into bulk optical coefficients, path optical depth and direct transmission.
---

# Calculate population extinction and optical depth

How much light passes directly through a sample? First weight each particle cross section (m²) by its number density (m⁻³) to obtain extinction per metre. Then multiply by the distance light travels through the sample.

## Population coefficients and path geometry

For native CPU particle state, `population_optics` uses each box's current
volume and distribution. An independent extinction check is the sum of
cross section times integrated number density. For a discrete sample at a
550 nm wavelength, compare the bulk extinction in m⁻¹ as follows.

```python
import numpy as np
from particula.optics import OpticalConfig, particle_optics, population_optics
from particula.particles import create_particle_data_from_radii

sample = create_particle_data_from_radii(
    radii=[50e-9, 120e-9], concentration=[4.0, 8.0], volume=0.25,
    distribution_type="discrete",
)
config = OpticalConfig([550e-9], particle_index=1.5 + 0.02j)
_, cross = particle_optics(sample, config)
expected = np.sum(cross.extinction[0, 0] * np.array([4.0, 8.0]))
np.testing.assert_allclose(population_optics(sample, config).extinction[0, 0],
                           expected, atol=0)
```

### Check extinction on an uneven radius grid

A continuous PDF gives number density per metre of radius. Integrate the
product of that density and the cross section over radius to recover bulk
extinction. Here the 80–150 nm interval spans more particles than the
50–80 nm interval even though the density per metre is constant. Using the
same 550 nm optical configuration as above, check both the total number
density and the extinction coefficient:

```python
radius = np.array([50, 80, 150]) * 1e-9  # m
dn_dr = np.full(3, 2e15)  # particles per m³ of air per m of radius
pdf = create_particle_data_from_radii(
    radii=radius, concentration=dn_dr, volume=0.25,
    distribution_type="continuous_pdf",
)
_, cross = particle_optics(pdf, config)
np.testing.assert_allclose(np.trapezoid(dn_dr, radius), 2e8)
expected = np.trapezoid(cross.extinction[0, 0] * dn_dr, radius)
np.testing.assert_allclose(population_optics(pdf, config).extinction[0, 0],
                           expected, atol=0)
```

The two intervals contain 6 × 10⁷ and 1.4 × 10⁸ particles per m³ of air.
Their optical contributions also depend on how the cross section varies
across each interval. An optical path length enters only when converting
bulk extinction to optical depth.
[Particle units and quadrature](../migration/v0.4.0/index.md#check-integration-mass-and-diameter-spectra)

For independent measurement arrays, `get_population_weights` retains its
input conventions. Choose the input that matches the measurement:

| Distribution | Input | Required information |
| --- | --- | --- |
| `discrete` | Bin number density [m⁻³] | None |
| `particle_resolved` | Represented particle count | Representative volume [m³] |
| `continuous_pdf` | Radius density dn/dr [m⁻⁴] | Increasing radius grid [m] |

### Convert a measured size channel into a bin weight

A mobility sizer may report $dN/d\log_{10}D$ in cm⁻³ per decade of
diameter. For a bin-average value of 1,000 between 100 and 200 nm diameter,
the width is $\log_{10}(200/100)=0.3010$ decades. The bin therefore
contributes 301 cm⁻³, or 3.01 × 10⁸ m⁻³, to the `discrete` weights.
If the instrument already reports counts per unit volume in each bin,
convert those units directly to m⁻³.

For a representative-sphere estimate, use half the reported channel
diameter as the optical radius. Using the geometric midpoint of these
edges gives a diameter of 141.4 nm and a radius of 70.7 nm. Multiply the
extinction cross section at that radius by the bin density to obtain the
bin's contribution in m⁻¹. This approximation assumes a cross section
evaluated at one radius adequately represents the particles across the bin.
[Read the units of an exported size spectrum](../data-model/measurements.md#work-with-spectra-and-matrices).

Use the exact distribution names in the API. PDF weights apply trapezoidal
quadrature to the product of number density and optical cross section.
Numerical GPU PDF integration does not imply support for native GPU PDF
microphysics simulations.

`get_population_optics(cross_sections, asymmetry, weights, particle_axis=-1)`
sums particle cross sections times density. Bulk single-scattering albedo is
summed scattering / summed extinction. Bulk `g` is weighted by scattering,
not by particle count alone. `get_population_mueller_matrix` sums differential
matrices in a common reference frame; amplitudes are never coherently summed.

`get_column_optics(extinction, path_length, layer_axis=-1)` multiplies each
layer's coefficient by its explicit length and sums optical depth. It returns
layer depth, total depth and `exp(-tau)`. Representative particle volume does
not define a light path. Direct transmission describes the unscattered beam;
it is not total flux transmission through a multiply scattering cloud.

To include light scattered back into the radiation field, continue to [solar flux through a parcel or column](solar-flux.md).

### Compare extinction per unit aerosol mass

Pass the extinction coefficient in m⁻¹ and the aerosol mass concentration
in kg/m³ of air to `get_mass_specific_opacity`. The function divides the
coefficient by that concentration. The material density used
to calculate a particle radius has the same units but refers to a cubic
metre of the material itself.

Suppose a humidified sample has extinction of 100 Mm⁻¹ (10⁻⁴ m⁻¹),
20 µg/m³ of dry material and 5 µg/m³ of particle water. Using dry mass
alone gives 10⁻⁴ / (20 × 10⁻⁹) = 5,000 m²/kg. Including water gives
4,000 m²/kg. Both values describe the same humidified spectrum. Report
which mass you used and the humidity at which you measured extinction.

For a native population, sum the relevant columns of
[`species_mass_density`](../data-model/construction.md#check-the-mass-of-a-mixture)
in each box. Zero mass and zero extinction return zero with a false
validity mask. Positive extinction with zero mass raises `ValueError`.

## Choose a statistical optical model

Use `population_optics(particles, config)` on a statistical snapshot.
Each wet sphere contributes its cross section times its represented count
divided by box volume. Supply `species_index` in dry material order followed
by liquid water. The default `statistical_quadrature="rank"` retains the
stored chemistry ranks. For a faster comparison use `"subgroup"`, which
evaluates one mean composition and mass per subgroup. Check absorption and
scattering separately because averaging composition can change both.
Both statistical paths process wavelength and particle blocks and sum
the coefficients before computing albedo and scattering-weighted asymmetry.
The number of evaluation nodes can approach the resolved population size
when a fit retains many distinct chemistry ranks.

By default the spheres are homogeneous. For a concentric core of dry
material 0, use `population_optics(particles, config, core_material=0)`.
All other materials, including water, form a Lorentz–Lorenz mixed shell.
This CPU calculation also accepts resolved particles with a species table.
The [Aden–Kerker solution](https://doi.org/10.1063/1.1699834) matches
electromagnetic fields at the core and outer surfaces. A vanishing core or
shell recovers a homogeneous sphere.

For coated particles the direct numerical solver requires an outer size
parameter at most 50 and a core size parameter at least 10⁻⁵. Both use
the surrounding medium. The imaginary part of each relative refractive
index times the corresponding size parameter must stay at or below 30
for the core and 3 for the shell. The solver rejects cases outside these
bounds. Use [column radiation](solar-flux.md#heat-statistical-air-parcels)
to translate absorption into an air heating rate.
