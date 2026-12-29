---
description: Compute transmitted and reflected shortwave flux for a parcel or atmospheric column on CPU or Warp.
---

# Solar flux through a parcel or column

How much sunlight reaches the surface, and how much returns to the top of an
aerosol layer? The answer depends on the light entering the layer and the
surface underneath it. For a whole atmospheric column, include the air above
the aerosol and let sunlight enter at the top of the atmosphere. For a bounded
parcel, prescribe the light at its upper face. Specify the height of any
irradiance measurement and supply direct-normal and diffuse-horizontal
irradiance separately in `SolarInput`.

Use horizontal irradiances for the energy budget. For photolysis, the CPU
solver also returns [actinic flux](#convert-actinic-flux-to-photons).
It counts light from every direction without weighting it by the angle
at which it strikes a plane.

To see how the fluxes at the top and bottom give the heating rate, start with
[one layer over black ground](../../theory/optics/radiative-transfer.md).

## Calculate reflected flux over two surfaces

Start with the same cloud-free column over ocean and dusty ground. Holding
the Sun and atmosphere fixed isolates the effect of changing the surface.
This offline reference uses the TSIS-1 solar spectrum and a fixed US standard
atmospheric profile. Set latitude, east longitude, UTC time and descending
interface heights in metres. Here the column extends from 120 km to sea level
at 20° N. Local weather and surface conditions require additional inputs.

```python
from datetime import UTC, datetime

from particula.optics import dusty_ground, earth_reference, ocean_surface

earth = earth_reference(
    20.0, 0.0, datetime(2022, 6, 21, 12, tzinfo=UTC), [120_000, 1_000, 0]
)
wave = earth.sun.wavelength_m
surfaces = [ocean_surface(wave), dusty_ground(wave)]
```

The NumPy solver gives direct-down, diffuse-down and upward spectral flux at
every interface. Select the upward flux at the top (interface 0) and integrate
with the solver’s wavelength weights to obtain reflected power per unit area.

```python
from particula.optics.radiative_transfer import solve_shortwave

ocean, soil = [
    solve_shortwave(earth.column, earth.sun, surface) for surface in surfaces
]
contrast = soil.difference(ocean)
print(f"{contrast.integrate(contrast.up[0]):+.1f} W/m²")
```

Dusty ground returns 258.2 W/m² more sunlight to the top of this clear column
than the ocean does. To trace where that energy came from, integrate the
same difference at the ground and across the air layers.

```python
ground_change = contrast.integrate(contrast.net_down[-1])
air_change = contrast.integrate(contrast.absorption.sum(axis=0))
print(f"Ground {ground_change:+.1f} W/m², air {air_change:+.1f} W/m²")
```

The ground absorbs 284.2 W/m² less over dusty ground. Of that difference,
258.2 W/m² leaves the column at the top and 26.0 W/m² is absorbed in the
air as reflected sunlight travels back through it. With identical incoming
sunlight, these three signed changes sum to zero within rounding.

What fraction of the sunlight reaching the dusty ground does it reflect?
For broadband surface albedo over the modeled wavelength range, use the
bottom interface (`-1`) of the `soil` solution for both irradiances. The
solver already reports horizontal fluxes, so add the direct and diffuse
components without applying another cosine factor.

```python
incident = soil.integrate(soil.direct_down[-1] + soil.diffuse_down[-1])
reflected = soil.integrate(soil.up[-1])
albedo = reflected / incident if incident > 0 else None
```

Here the ground reflects 331.7 W/m² of the 1075.9 W/m² it receives.
The dimensionless ratio gives an albedo of 0.308. Integrating before
dividing gives more weight to bands that receive more sunlight. A simple
average of spectral albedos misses that weighting. In darkness the
incident irradiance is zero, so albedo is undefined (`None`).

For a broadband calculation, the reference provides
reduced quadrature. Full REPTRAN quadrature gives finer band averages.
To check angular convergence, increase the stream count while holding the
spectral grid fixed. A satellite sees a directional radiance. Match its
viewing direction and resolve its spectral response before comparing a sensor
measurement. [Surface and sensor geometry](../../theory/optics/surface-and-sensor.md)

## Look up at the sky from the ground

To sample one direction, pass `include_sky_radiance=True` to the CPU solver.
Measure `view_zenith_deg` from the upward normal at the ground, from 0°
straight up to just under 90° at the horizon. Measure `relative_azimuth_deg`
from the Sun. At the solar zenith angle, zero relative azimuth looks
straight at the Sun. Avoid angles so close to 90° that the zenith cosine
approaches machine precision. Roundoff in the slant path calculation can
then affect both radiances and fluxes.

Try a thin, nonabsorbing layer over black ground at 870 nm. Keep the Sun
and the view 60° from vertical. Turn 30° away from the Sun in azimuth.

```python
import numpy as np
from particula.optics import (
    SolarInput, SpectralColumn, lambertian_surface, solve_shortwave,
)

wave = np.array([870e-9])
g = 0.5  # Henyey–Greenstein asymmetry parameter
layer = SpectralColumn(
    wave, [1000, 0], [[1e-4]], [[1.0]], (g ** np.arange(65))[None, None]
)
sun = SolarInput(wave, 0.5, 1.0, 0.0)  # unit direct-normal irradiance density
result = solve_shortwave(
    layer, sun, lambertian_surface(wave, 0.0), streams=16,
    view_zenith_deg=60, relative_azimuth_deg=30, include_sky_radiance=True,
)
print(result.sky_radiance[0])
```

The downward diffuse radiance is about 5.75 × 10⁻⁵ W m⁻² sr⁻¹ m⁻¹.
`sky_radiance` holds one value per wavelength and excludes the unscattered
beam in `direct_down`. It is `None` by default and on Warp downloads.
`radiance` and `sensor_band_radiance` still describe light leaving the top.

For strongly forward-scattering particles, exclude views inside the
unresolved peak around the Sun. Delta-M puts that peak into the scaled
beam. Its energy contributes to `diffuse_down`, but integrating the
resolved sky radiance alone misses it. There is no near-Sun correction
or universal cutoff angle. Truncating the phase function can also distort
radiance far from the Sun. Check each angle by increasing the stream
count and supplying moments through at least order `2 * streams`.
For example, change `g` to 0.9
and the azimuth to 0° above. With the same 65 moments, increasing from
16 to 32 streams changes the radiance from 0.00201 to 0.00292 W m⁻² sr⁻¹ m⁻¹.
That direction remains unresolved.

## Convert actinic flux to photons

`solve_shortwave` returns `actinic_flux` in W m⁻² m⁻¹ with shape
`(interface, wavelength)`, from the top down. It includes the direct-normal
beam and diffuse light from above and below. With delta-M scaling, the
scaled beam counts the unresolved forward light once. At or below the
horizon, set `mu0=0` to remove the beam. A prescribed diffuse sky can
still light the column. Warp downloads leave `actinic_flux` as `None`.

Try a beam at 60° from vertical above a transparent layer and black ground.
Divide the energy spectrum at the ground by the photon energy $hc/\lambda$
using vacuum wavelength in metres. Multiply by $10^{-4}$ for each square
centimetre and $10^{-9}$ for each nanometre of wavelength.

```python
import numpy as np
from scipy.constants import c, h
from particula.optics import (
    SolarInput, SpectralColumn, lambertian_surface, solve_shortwave,
)

vacuum_m = np.array([350e-9, 400e-9])
clear = SpectralColumn(
    vacuum_m, [1000, 0], [[0, 0]], [[0, 0]], np.ones((1, 2, 1))
)
beam = SolarInput(vacuum_m, 0.5, 2e9, 0.0)
flux = solve_shortwave(clear, beam, lambertian_surface(vacuum_m, 0.0))
photons_cm2_s_nm = flux.actinic_flux[-1] * vacuum_m / (h * c) * 1e-13
print(photons_cm2_s_nm)
```

The horizontal irradiance is half the actinic energy flux at both
wavelengths. Each joule buys more photons at 400 nm, so the two values
are 3.52 × 10¹⁴ and 4.03 × 10¹⁴ photons cm⁻² s⁻¹ nm⁻¹, respectively.
[Compare the beam with a uniform sky](../../theory/chemistry/actinic-flux.md#theory-2.2.2).

These are spectral densities. For a photolysis rate, resolve the spectrum
across the absorption and yield features. The solver supplies no molecular
absorption cross sections or quantum yields for photolysis. The
[spectral chemistry helper](../processes/gas-chemistry.md#calculate-a-synthetic-branch-frequency)
accepts synthetic tests only. Keep modeled atmospheric spectra out of it.

## Isolate the effect of adding particles

To measure the aerosol effect, keep the surface fixed and change the particle
population. Use `SpectralColumn.from_population` to map population boxes to
layers explicitly. The default `hg_order` of 64 supports delta-M scaling at any
`solve_shortwave` stream count (2–32). If you override it, use at least
`2 * streams` to keep that scaling active.

Add the resulting slab optical depths to the atmosphere
with `earth.column.plus(particles)`. Subtract the aerosol-free solution at
the same site, time and surface. With the incident light held fixed, the changes
in reflected power, surface absorption and atmospheric absorption should sum
to zero. [Spectral transfer and the energy budget](../../theory/optics/spectral-transport.md)

![Cumulative aerosol-induced change in upwelling flux, reaching +3.73 W/m² over ocean and −3.36 W/m² over dusty ground.](../../../website/results/shortwave-parcel-surfaces/figure-5-2.png)

In the parcel example, each point includes the change in reflected flux from one more wavelength band. Over dusty ground the total is still positive at 500 nm and turns negative when the band ending at 550 nm is included. Integrated through 4 µm, adding the aerosol increases reflected flux by 3.73 W/m² over ocean and decreases it by 3.36 W/m² over dusty ground. A one-layer calculation shows [why the same haze can change sign over a brighter surface](../../theory/climate/aerosol-radiative-effects.md#theory-9.1.2). [Inputs and energy budget](../../studies/examples/coupled-populations/radiation/parcel_surfaces.py)

## Calculate molecular scattering at one altitude

For a point measurement, supply vacuum wavelength in metres, dry-air
pressure in Pa and temperature in K. These three wavelengths share one
surface pressure and temperature. Both functions also accept arrays that
broadcast together.

```python
from particula.optics import (
    get_molecular_backscatter_coefficient,
    get_molecular_scattering_coefficient,
)

wavelength = [355e-9, 386.7e-9, 532e-9]
alpha = get_molecular_scattering_coefficient(wavelength, 101325, 288.15)
beta = get_molecular_backscatter_coefficient(wavelength, 101325, 288.15)
```

At 532 nm, scattering is 1.3210 × 10⁻⁵ m⁻¹ and backscatter at 180° is
1.5768 × 10⁻⁶ m⁻¹ sr⁻¹. Multiply each by 1000 for values per kilometre.
The [Hansen–Travis depth](https://doi.org/10.1007/BF00168069) includes
air depolarization. For the angular distribution, Particula uses the ideal
dipole approximation without depolarization, so `beta = alpha * 3 / (8π)`.
Particle `PopulationOptics.backscatter` uses the radar convention. Divide
that field by 4π before comparing or adding it to `beta`.

For a layer mean, use `molecular_column` with descending heights and
pressures increasing toward the ground. Divide the layer's scattering
optical depth (`optical_depth * single_scattering_albedo`) by its thickness
in metres. This excludes prescribed gas absorption and averages over the
air in the layer, which can be less dense than the air at the surface.

## Supply a measured atmosphere or surface

For a sounding or reanalysis profile, supply `pressure_pa` and
`gas_optical_depth` to `earth_reference` with a descriptive `profile_name`.
You can compute the latter with `profile_gas_optical_depth` using interface
temperatures in K, gas mole fractions in mol/mol and layer absorption cross
sections in m² per molecule. Supplying pressure alone changes Rayleigh
scattering and retains the reference gas absorption. Specify the lowest
interface at the site's elevation. The reference spans −500 to 120,000 m,
with the lowest standard layer extrapolated below sea level.

For a cloud-free land pixel, `particula.data.mcd43.read_mcd43_surface` reads
matching local Collection 6.1 MCD43A1 and A2 tiles using optional `pyhdf`.
Supply the row, column and an explicit MODIS band for each wavelength. The
reader accepts full inversions (band quality 0 or 1) and records the tile
and retrieval window. For ocean, `ocean_surface` accepts an optional isotropic
water-leaving spectral radiance in W m⁻² sr⁻¹ m⁻¹. Its wind-dependent option
models glint and omits whitecaps. [MODIS band quality definitions](https://ladsweb.modaps.eosdis.nasa.gov/filespec/MODIS/61/MCD43A2)

NASA POWER supplies optional hourly surface irradiance. CAMS also offers
historical global clear-sky series and regional all-sky series. Preserve
the requested time interval, sky condition, direct-normal convention,
and units. For CAMS irradiation reported in Wh/m², divide by the interval
in hours to obtain mean W/m². The user-supplied spectral shape and band
fractions then specify how the measured energy enters the calculation.
[CAMS coverage and access](https://ads.atmosphere.copernicus.eu/datasets/cams-solar-radiation-timeseries?tab=overview)

### Combine unequal irradiance intervals

To prescribe a mean direct-normal irradiance over one hour, add the
energy received during that hour before dividing by its duration.
For example, 150 Wh/m² in the first 15 minutes and 225 Wh/m² in the
remaining 45 minutes give 375 Wh/m² over the hour, or 375 W/m² on
average. The individual means are 600 and 300 W/m². Giving those two
values equal weight would overstate the hourly mean by 75 W/m².

If the solar angle changes appreciably, project each interval's direct
beam onto the horizontal plane using its own solar zenith angle before
combining horizontal energies. Add diffuse-horizontal energy directly.
Keep the direct-normal and diffuse-horizontal inputs separate when
running the solver for each interval.

### Choose the reflecting surface

Surface choices include Lambertian ocean and dusty-ground references, Ross–Li
land reflection and wind-dependent Cox–Munk ocean glint. The
[layer altitude example](../../studies/examples/coupled-populations/radiation/layer_altitude.py)
connects a site comparison to the optional data workflow. Check the
[solver benchmarks](../../studies/validation/spectral-radiation/benchmark.md)
for accuracy and low-Sun limits.

## Compare several columns on a Warp device

Continue with the clear column, sunlight and two surfaces from the CPU
calculation above. The following examples require NVIDIA Warp and a CUDA device.

Prepare both cases together on CUDA. A batch shares its wavelength grid
and layer count. Warp supports 2–16 angular ordinates per hemisphere
and the NumPy solver supports 2–32. Paired differences also require matching
interface heights, spectral weights and band edges. Set case 0 (ocean)
as the reference for both. `enqueue()` solves, integrates over wavelength,
and subtracts the requested reference on the device. Check the result and
read the top-interface flux change
for case 1 (soil). Component 2 is the flux reflected upward.

```python
from particula.optics.gpu.shortwave import prepare_shortwave

columns = [earth.column, earth.column]
batch = prepare_shortwave(
    columns, earth.sun, surfaces, device="cuda:0", reference_cases=[0, 0]
)
batch.enqueue()
batch.check()
top = batch.broadband_delta[1, :1].numpy()[0]
print(f"{top[2]:+.1f} W/m² at the column top")
```

The dusty ground returns 258.2 W/m² more sunlight to the top of the
clear column than the ocean does. To use the result in another device
kernel, pass its CUDA stream as `stream=` during preparation. Subsequent
work on that stream can read `batch.broadband` and `batch.broadband_delta`
directly. Both have axes (case, interface) and components direct downward,
diffuse downward and upward in W/m². Use `batch.download()` for the full
spectral results on the host. For a satellite band, also pass
`view_zenith_deg`, `relative_azimuth_deg` and a `sensor_response` on the
wavelength grid. The device array `batch.band_radiance` then gives one
response-weighted radiance per case in W m⁻² sr⁻¹ m⁻¹.

To follow changing particles, bind a diagnostic to a prepared simulation.
The following uses the one-box aerosol and condensation settings from the
[optical history example](../../studies/validation/material-properties/optical-recording/dense_optical_history.py).
Run it from a checkout after running the setup and CUDA batch above. Both cases treat the live
particles in box 0 as uniform throughout the lowest kilometre. The upper
layer keeps its reference molecular optics. A `-1` in the top-first box
map skips particle contributions to that layer.

```python
from runpy import run_path

from particula.optics import OpticalConfig
from particula.optics.gpu.shortwave_resident import ResidentShortwave

setup = run_path(
    "docs/studies/validation/material-properties/optical-recording/"
    "dense_optical_history.py"
)
aerosol, condensation = setup["chamber"]()
config = OpticalConfig(wave, particle_index=1.5 + 0.02j)
with condensation.prepare(aerosol, time_step=0.1, device="cuda:0") as sim:
    diagnostic = ResidentShortwave(
        sim, config, columns, earth.sun, surfaces,
        box_indices=[[-1, 0], [-1, 0]], reference_cases=[0, 0],
        coefficient_capacity=48,
    )
    sim.run(steps=1)
    diagnostic.enqueue()
    diagnostic.check()
    wet_top = diagnostic.workspace.broadband_delta[1, :1].numpy()[0]
    print(f"{wet_top[2]:+.1f} W/m² at the column top")
```

With the absorbing particles present, the contrast between surfaces falls
to 113.4 W/m². Reuse the diagnostic after later simulation steps to
recompute the particle optics and fluxes on the simulation stream. The
[batch timing study](../../studies/validation/spectral-radiation/benchmark.md#how-many-columns-benefit-from-cuda)
compares prepared transfer time across different numbers of columns.

For particle cross sections and the population properties used in these
layers, see [Optical calculations](index.md). To predict how an illuminated
particle changes temperature and loses water, see [Optical heating](optical-heating.md).

## Heat statistical air parcels

Use `get_statistical_heating` from `particula.dynamics.statistical_heating`
on CPU with a statistical population, an optical configuration, solar input
and surface. Supply descending `interface_height` values in metres and
each physical box ID once in `layer_box_ids`, top first. Supply volumetric
air `heat_capacity` (J m⁻³ K⁻¹) in storage order. The model assumes one
uniform aerosol layer per box with immediate local heat transfer to air.

Fluxes follow the interfaces. The loss of net downward flux across each
layer, integrated over wavelength and divided by layer thickness, gives
`power_density` (W/m³). Both power and `temperature_rate` (K/s) follow
box storage order. For explicit feedback between CPU cycles, pass
`temperature=temperature + dt * result.temperature_rate` to
`update_statistical_forcing`, with the forcing interval `dt` in seconds.
Refresh any prescribed saturation ratios consistently with the updated
temperature. The calculation leaves the snapshot unchanged. It does not
track individual droplet temperatures or evaporate water.

For homogeneous spheres on a coupled prepared owner, `ResidentShortwave`
uses live weighted nodes on Warp CPU or CUDA. Its `box_indices` are
positional indices. Map physical IDs to those positions before binding.
