# particula.optics.radiative_transfer

*module*

Plane-parallel shortwave transport by scalar discrete ordinates.

A matrix exponential solves a thin homogeneous slab. Matrix adding/doubling
avoids propagating growing upward solutions through optically thick layers.
See Hansen & Travis (1974), doi:10.1007/BF00168069, and Stamnes et al.
(1988), doi:10.1364/AO.27.002502. Azimuthal Fourier modes are independent
for the randomly oriented particles and isotropic surface textures used here.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L1-L1)

## particula.optics.radiative_transfer.ShortwaveFlux

*class* · *dataclass*

```python
class ShortwaveFlux
```

Spectral shortwave fluxes and optional boundary radiances.

**Attributes**

- `wavelength_m` (`np.ndarray`) — Increasing vacuum wavelengths [m].
- `interface_height_m` (`np.ndarray`) — Top-first interface heights [m].
- `direct_down` (`np.ndarray`) — Direct downward horizontal irradiance density [W m⁻² m⁻¹], shape (interface, wavelength).
- `diffuse_down` (`np.ndarray`) — Diffuse downward horizontal irradiance density on the same grid and in the same units as direct_down.
- `up` (`np.ndarray`) — Hemispheric upward irradiance density [W m⁻² m⁻¹] with axes (interface, wavelength).
- `radiance` (`np.ndarray | None`) — Optional spectral radiance [W m⁻² sr⁻¹ m⁻¹] leaving the top interface toward the requested observer, one per wavelength.
- `quadrature_weights_m` (`np.ndarray | None`) — Optional integration widths [m] per node.
- `sources` (`tuple`) — Provenance of solar input, surface and layer optics.
- `view` (`tuple | None`) — Optional (view zenith, solar-relative azimuth) in degrees.
- `band_bounds_m` (`np.ndarray | None`) — Optional quadrature band edges [m], shape (wavelength, 2).
- `actinic_flux` (`np.ndarray | None`) — Spectral actinic energy flux [W m⁻² m⁻¹], shape (interface, wavelength). The CPU solver includes the beam and both diffuse hemispheres. Absent from Warp downloads and optional for manually constructed results.
- `sky_radiance` (`np.ndarray | None`) — Optional downward diffuse radiance at the bottom interface [W m⁻² sr⁻¹ m⁻¹], one per wavelength. The ground observer looks along the direction specified by view.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L23-L196)

### particula.optics.radiative_transfer.ShortwaveFlux.actinic_flux

*attribute* · *class attribute* · *instance attribute*

```python
actinic_flux: np.ndarray | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L62-L62)

### particula.optics.radiative_transfer.ShortwaveFlux.band_bounds_m

*attribute* · *class attribute* · *instance attribute*

```python
band_bounds_m: np.ndarray | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L61-L61)

### particula.optics.radiative_transfer.ShortwaveFlux.diffuse_down

*attribute* · *instance attribute*

```python
diffuse_down: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L55-L55)

### particula.optics.radiative_transfer.ShortwaveFlux.direct_down

*attribute* · *instance attribute*

```python
direct_down: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L54-L54)

### particula.optics.radiative_transfer.ShortwaveFlux.interface_height_m

*attribute* · *instance attribute*

```python
interface_height_m: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L53-L53)

### particula.optics.radiative_transfer.ShortwaveFlux.quadrature_weights_m

*attribute* · *instance attribute*

```python
quadrature_weights_m: np.ndarray | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L58-L58)

### particula.optics.radiative_transfer.ShortwaveFlux.radiance

*attribute* · *instance attribute*

```python
radiance: np.ndarray | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L57-L57)

### particula.optics.radiative_transfer.ShortwaveFlux.sky_radiance

*attribute* · *class attribute* · *instance attribute*

```python
sky_radiance: np.ndarray | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L63-L63)

### particula.optics.radiative_transfer.ShortwaveFlux.sources

*attribute* · *instance attribute*

```python
sources: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L59-L59)

### particula.optics.radiative_transfer.ShortwaveFlux.up

*attribute* · *instance attribute*

```python
up: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L56-L56)

### particula.optics.radiative_transfer.ShortwaveFlux.view

*attribute* · *instance attribute*

```python
view: tuple | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L60-L60)

### particula.optics.radiative_transfer.ShortwaveFlux.wavelength_m

*attribute* · *instance attribute*

```python
wavelength_m: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L52-L52)

### particula.optics.radiative_transfer.ShortwaveFlux.absorption

*property*

```python
absorption
```

Absorbed shortwave energy per unit area, time and wavelength.

**Returns**

- (`ndarray`) — Net downward flux at each layer top minus that at its bottom [W m⁻² m⁻¹], shape (layer, wavelength). Surface absorption is outside the atmospheric layers.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L77-L85)

### particula.optics.radiative_transfer.ShortwaveFlux.net_down

*property*

```python
net_down
```

Net downward irradiance density [W m⁻² m⁻¹] at each interface.

**Returns**

- (`ndarray`) — Direct plus diffuse downward flux minus upward flux, shape (interface, wavelength). Positive values carry energy downward.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L66-L74)

### particula.optics.radiative_transfer.ShortwaveFlux.__init__

*method*

```python
def __init__(wavelength_m: np.ndarray, interface_height_m: np.ndarray, direct_down: np.ndarray, diffuse_down: np.ndarray, up: np.ndarray, radiance: np.ndarray | None, quadrature_weights_m: np.ndarray | None, sources: tuple, view: tuple | None, band_bounds_m: np.ndarray | None = None, actinic_flux: np.ndarray | None = None, sky_radiance: np.ndarray | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L0-L0)

### particula.optics.radiative_transfer.ShortwaveFlux.difference

*method*

```python
def difference(reference)
```

Calculate the signed effect of this case relative to a reference.

**Parameters**

- `reference` (`ShortwaveFlux`) — ShortwaveFlux with matching vertical and spectral coordinates, integration weights, band edges and view.

**Returns**

- (`ShortwaveFlux`) — Componentwise differences (this case minus reference), retaining spectral densities and both source records. Actinic flux and sky radiance are each included when both cases supply that quantity.

**Raises**

- `ValueError` — Coordinates, integration metadata or views differ.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L144-L196)

### particula.optics.radiative_transfer.ShortwaveFlux.integrate

*method*

```python
def integrate(spectrum, *, band_m=None)
```

Integrate a spectral density over the grid or a selected interval.

**Parameters**

- `spectrum` (`ArrayLike`) — Spectral densities with wavelength on the final axis. An irradiance input in W m⁻² m⁻¹ integrates to W m⁻².
- `band_m` (`tuple[float, float] | None`) (default: `None`) — Optional (lower, upper) wavelength limits [m]. Sampled spectra use trapezoids with linearly interpolated endpoints. For representative nodes the limits must match native band edges, and the integration uses the supplied quadrature widths.

**Returns**

- (`numpy.floating | ndarray`) — Integral over wavelength. All leading input axes are preserved.

**Raises**

- `ValueError` — The spectral axis or interval is invalid, a sampled
grid lacks spectral width, or quadrature band edges are absent
or incompatible with the requested interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L87-L142)

## particula.optics.radiative_transfer._angular_quadrature

*function*

```python
def _angular_quadrature(streams, view_zenith_deg, relative_azimuth_deg, fourier_order, include_sky_radiance)
```

Validate the view and append a zero-weight ordinate if requested.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L370-L403)

## particula.optics.radiative_transfer._integrate_interval

*function*

```python
def _integrate_interval(wave, spectrum, low, high)
```

Integrate a sampled spectrum with linearly interpolated edges.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L199-L215)

## particula.optics.radiative_transfer._mode_interfaces

*function*

```python
def _mode_interfaces(slabs, surface_boundary, diffuse, direct, leaving, n)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L318-L345)

## particula.optics.radiative_transfer._phase_basis

*function*

```python
def _phase_basis(mu, order, count)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L218-L223)

## particula.optics.radiative_transfer._slab

*function*

```python
def _slab(depth, albedo, moments, basis, mu, weight, mu0)
```

Return reflection, transmission, beam sources and beam transmission.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L242-L278)

## particula.optics.radiative_transfer._surface_modes

*function*

```python
def _surface_modes(surface, mu, weight, mu0, modes, wave_slice)
```

Compute azimuth moments of the diffuse and direct surface response.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L281-L315)

## particula.optics.radiative_transfer._thin_exponential

*function*

```python
def _thin_exponential(generator, depth)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L226-L239)

## particula.optics.radiative_transfer._transport_optics

*function*

```python
def _transport_optics(column, index, streams, delta_m)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L348-L367)

## particula.optics.radiative_transfer.sensor_band_radiance

*function*

```python
def sensor_band_radiance(result, response)
```

Calculate the energy-response-weighted mean top-of-column radiance.

**Parameters**

- `result` (`ShortwaveFlux`) — ShortwaveFlux with a directional radiance spectrum.
- `response` (`ArrayLike`) — Nonnegative energy response, one value per solved wavelength. Its normalization cancels in the mean. For a photon-counting detector supply the calibrated energy response or include the instrument's required photon weighting.

**Returns**

- (`numpy.floating`) — Band-mean radiance density [W m⁻² sr⁻¹ m⁻¹], the integral of radiance times response divided by the integrated response.

**Raises**

- `ValueError` — Radiance is absent, the response has invalid shape,
sign or values, or the integrated response lacks positive width.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L580-L612)

## particula.optics.radiative_transfer.solve_shortwave

*function*

```python
def solve_shortwave(column: SpectralColumn, sun: SolarInput, surface: Surface, *, streams=8, view_zenith_deg=None, relative_azimuth_deg=0.0, fourier_order=None, delta_m=True, include_sky_radiance=False)
```

Solve scalar plane-parallel shortwave transfer through a layered column.

The discrete-ordinate solver includes multiple scattering and surface
reflection. Returned direct irradiance uses the unscaled extinction depth.
With delta-M scaling, unresolved forward-scattered light contributes to
diffuse downward irradiance. Actinic flux integrates radiance over all
directions without cosine weighting, counting that forward light once
in the scaled direct-normal beam. At or below the horizon (mu0 = 0),
only diffuse light and independent surface emission contribute.

**Parameters**

- `column` (`SpectralColumn`) — Top-first layer optical properties on a common wavelength grid.
- `sun` (`SolarInput`) — Spectral direct-normal and diffuse-horizontal irradiance densities [W m⁻² m⁻¹] at the upper interface, with the solar zenith cosine.
- `surface` (`Surface`) — Reflecting lower boundary on the column wavelength grid.
- `streams` (`int`) (default: `8`) — Number of Gauss–Legendre ordinates per hemisphere, 2–32.
- `view_zenith_deg` (`float | None`) (default: `None`) — Optional angle [degrees] from the upward normal in [0, 90). A zero-weight ordinate resolves the direction toward the top observer and the ground observer's line of sight into the sky. Extremely close to 90 degrees, roundoff can affect radiances and fluxes.
- `relative_azimuth_deg` (`float`) (default: `0.0`) — Azimuth of that upward direction [degrees] measured from the direction toward the Sun. At 180 the top observer lies across the surface normal from the Sun, in the specular plane.
- `fourier_order` (`int | None`) (default: `None`) — Highest azimuthal harmonic for a directional solve, 0–64. The default is 2 * streams - 1. Flux alone uses order zero.
- `delta_m` (`bool`) (default: `True`) — Apply delta-M scaling using the phase moment of order ``2 * streams`` if available.
- `include_sky_radiance` (`bool`) (default: `False`) — Also return downward diffuse radiance at the ground. Requires view_zenith_deg. At zero relative azimuth and equal solar and view zeniths the observer looks at the Sun. The direct beam and any unresolved delta-M peak are excluded. For strongly forward-scattering layers, check angular convergence at every view and exclude directions within the unresolved peak around the Sun.

**Returns**

- (`ShortwaveFlux`) — Spectral irradiances and actinic energy flux [W m⁻² m⁻¹] at each interface and optionally the spectral radiances at the top and ground [W m⁻² sr⁻¹ m⁻¹], each with shape (wavelength,).

**Raises**

- `ValueError` — Spectral grids differ or the stream count, viewing
geometry or Fourier order is invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/radiative_transfer.py#L406-L577)
