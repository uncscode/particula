---
description: Convert particle cross sections and a size distribution into bulk optical coefficients, path optical depth and direct transmission.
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

### Choose the sphere radius after condensation or evaporation

For a native `continuous_pdf`, the default `pdf_radius="grid"` in
`OpticalConfig` treats each radius node as the sphere radius. Use this
when the grid specifies the measured sizes and masses only describe
composition. With `species_index`, the index follows current volume
fractions even when the optical size stays fixed.

After [condensation or evaporation](../processes/condensation.md#native-data-contract)
changes the mass of each particle at a fixed node, choose
`pdf_radius="material"` to calculate the new sphere size. To isolate
the size effect, double the mass of each particle in a copy of the PDF
above and keep the same refractive index.

```python
grown = pdf.copy()
grown.masses *= 2
wet = OpticalConfig([550e-9], particle_index=1.5 + 0.02j, pdf_radius="material")
_, cross = particle_optics(grown, wet)
expected = np.trapezoid(cross.extinction[0, 0] * dn_dr, radius)
np.testing.assert_allclose(population_optics(grown, wet).extinction[0, 0],
                           expected, atol=0)
```

Both functions use `grown.radii` in metres, derived from the sum of each
material's mass divided by its density. Here the radii increase by a factor
of $2^{1/3}$. For a mixture such as solute and water, supply
[`species_index`](optical-history.md#choose-the-sampling-interval-and-optical-properties)
with `pdf_radius="material"` to follow composition and size together.

In material mode, empty nodes and fully evaporated particles contribute
zero area. This also applies if the material volume rounds to zero in
float64. Overflow at an occupied node raises `FloatingPointError`.
The [number-weighted sum](../../theory/optics/population-extinction.md#theory-8.3.1-eq1)
still uses trapezoidal widths on the full original `pdf.radius_grid`,
including empty tails. Replacing the grid with the new sizes would
change the number represented by the stored ordinates. The choice affects
only native CPU radius PDFs.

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

How much can one radius miss? Suppose the 100–200 nm channel contains
lossless spheres of refractive index 1.5 in a host of index 1, with equal
numbers in equal intervals of log diameter. At 550 nm, the midpoint gives
**44% less extinction** than the converged value of 8.16 × 10⁻⁷ m⁻¹.
Divide the channel into 16 equal slices in log diameter and give each
slice one sixteenth of the original 301 cm⁻³. Using each slice’s midpoint
reduces the shortfall to 0.23%.

To repeat the test, run the
[code in Section 8.3.2](../../theory/optics/population-extinction.md#theory-8.3.2-p8)
with `bin_edges = np.array([100e-9, 200e-9])` and `slices_per_bin = 1`.
Add `print(total_extinction)` to see the result in m⁻¹ before rounding.
Double the slice count until successive estimates agree within your
tolerance. The error can change sign in other channels. Refining the
calculation cannot tell you how the particles were distributed within
a measured channel, so test other plausible distributions if that
assumption matters.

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

### Integrate a lidar return over range gates

Reversing a column leaves its direct transmission unchanged. A lidar
echo depends on layer order because the light crosses all nearer material
twice. For each gate, `get_lidar_gate_integral` integrates the
[single-scattering term](../../theory/measurements/elastic-lidar.md#theory-10.27.1-eq2)
$\beta(r) T^2(r)$, including loss inside the gate. Here $T(r)$ is one-way
transmission from the instrument to range $r$.

For one wavelength, supply constant extinction (m⁻¹) and differential
backscatter (m⁻¹ sr⁻¹) per layer, nearest first. Divide particle
`PopulationOptics.backscatter` by $4\pi$ to convert from the radar
convention. Add [molecular backscatter](solar-flux.md#calculate-molecular-scattering-at-one-altitude)
directly and include molecular scattering in extinction.

Measure all distances along the beam in metres, starting the layer edges
at zero. Each gate is a pair of increasing ranges within the profile.
Gates can cross layer boundaries, overlap or leave gaps. Try two 1 km
layers with lidar ratios of 40 and 50 sr.

```python
import numpy as np
from particula.optics import get_lidar_gate_integral

alpha = np.array([0.00015, 0.00004])
beta = alpha / np.array([40, 50])
edges = [0, 1000, 2000]
gates = np.array([[0, 1000], [1000, 2000]])
integral = get_lidar_gate_integral(alpha, beta, edges, gates)
mean = integral / (gates[:, 1] - gates[:, 0])
```

The integrals are 0.003240 and 0.000570 sr⁻¹ in the requested order.
Dividing by each gate width gives the mean in m⁻¹ sr⁻¹. Reverse both
coefficient arrays to view these equal-width layers from the other end.
The integrals become 0.000769 and 0.002991 sr⁻¹. For unequal layers,
also rebuild the edges from the reversed thicknesses. These values
exclude geometric spreading, detector response, overlap and multiple
scattering.

### Use areas from a nonspherical calculation

Particula's own optical solvers assume spheres. If another program or formula
gives you the areas of a nonspherical particle, put them in
`OpticalCrossSections` and let `get_population_optics` do the
[sum over the population](../../theory/optics/population-extinction.md).
You need five areas per particle, all in m², and the asymmetry.

| Input | Meaning |
| --- | --- |
| `extinction` | Power removed from the beam per unit incident irradiance |
| `scattering` | Scattered power per unit incident irradiance |
| `absorption` | Absorbed power per unit incident irradiance, so extinction = scattering + absorption |
| `backscatter` | Radar convention, 4π times the differential cross section straight back, summed over both outgoing polarizations |
| `radiation_pressure` | Extinction − asymmetry × scattering |
| asymmetry | Mean cosine of the scattering angle, weighted by scattered power (dimensionless) |

If your solver reports backscatter in m² sr⁻¹, multiply it by 4π. For random
orientations, average the areas over orientation first and weight the
asymmetry by scattering.

Compare two populations of the lossless particles from
[Section 8.2.4](../../theory/optics/sphere-limits.md#theory-8.2.4). One contains
10 nm spheres. The other contains randomly oriented spheroids of the same
volume, twice as long as wide. Both have index 1.5 in a host of index 1 at 550 nm. The areas come
from the small-particle [dipole formula](../../theory/optics/sphere-limits.md#theory-8.2.4-eq4),
worked out outside Particula. A dipole scatters equally forward and backward,
so its asymmetry is zero.

```python
import numpy as np
from particula.optics import (
    OpticalCrossSections, get_cross_sections, get_mie_efficiencies,
    get_population_optics,
)

# Rows: sphere, spheroid. The single column is the particle axis.
scattering = np.array([[1.928633e-22], [1.993201e-22]])  # m²
backscatter = np.array([[2.892949e-22], [2.979604e-22]])  # m², radar
asymmetry = np.zeros_like(scattering)
absorption = np.zeros_like(scattering)
extinction = scattering + absorption
cross_sections = OpticalCrossSections(
    extinction=extinction, scattering=scattering, absorption=absorption,
    backscatter=backscatter,
    radiation_pressure=extinction - asymmetry * scattering,
)
number_density = 1e9  # particles per m³ of air, in each population
bulk = get_population_optics(cross_sections, asymmetry, number_density)
np.testing.assert_allclose(
    bulk.extinction, number_density * extinction[:, 0], rtol=1e-10, atol=0
)
print(bulk.extinction)  # m⁻¹: [1.928633e-13 1.993201e-13]

# Compare the imported sphere with Particula's full sphere series.
radius = np.array([5e-9])  # m
full_sphere = get_cross_sections(
    get_mie_efficiencies(radius, 550e-9, 1.5), radius
)
difference = scattering[0] / full_sphere.scattering - 1
print(f"{100 * difference[0]:.3f}%")  # -0.023%
```

At equal volume and number, the spheroids remove 3.3% more light. The −0.023%
checks the imported sphere only. It does not test the dipole formula for the
spheroid, and neither percentage carries over to larger particles. There, use
a solver for finite nonspherical particles. Record its version, check
convergence and confirm that it recovers the full sphere series when the
length and width are equal. The sum also assumes that the particles scatter
independently.

<details>
<summary>Where the backscatter areas come from</summary>

Let $\alpha_{\parallel}$ and $\alpha_{\perp}$ be the
[polarizability volumes](../../theory/optics/sphere-limits.md#theory-8.2.4-eq3)
in m³ along and across the long axis. Use the values from that equation
without dividing by $4\pi$. Let $k$ be the wavenumber in the host in m⁻¹.
Light travelling along $z$ with its field along $x$ induces a dipole
moment. The part along $z$ sends nothing straight back. For a unit vector
$\mathbf{u}$ along the long axis, that part is proportional to
$(\alpha_{\parallel}-\alpha_{\perp})u_xu_z$, and the random average of
$u_x^2u_z^2$ is $1/15$ (Bohren and Huffman, 1983, p. 155). Removing it from
the total and applying the radar factor of 4π (their Eq. 4.82, p. 121) gives

$$
C_{\mathrm{back}}=\frac{3}{2}\left[C_{\mathrm{sca}}
-\frac{k^4}{6\pi}
\frac{(\alpha_{\parallel}-\alpha_{\perp})^2}{15}\right].
$$

For a sphere the two polarizabilities are equal and
$C_{\mathrm{back}}=1.5\,C_{\mathrm{sca}}$. The backscatter area can exceed the
scattering area because the radar convention multiplies the power sent
straight back by a full sphere of solid angle.

</details>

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
