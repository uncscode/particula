# particula.optics.polarized_rayleigh

*module*

Axisymmetric vector radiative transfer for an ideal Rayleigh layer.

The overhead beam leaves only the azimuth-independent I,Q mode in local
meridian axes. See Emde et al. (2015), IPRT phase A, case A1,
https://doi.org/10.1016/j.jqsrt.2015.05.007 and Hansen & Travis (1974),
https://doi.org/10.1007/BF00168069 for adding and doubling.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/polarized_rayleigh.py#L1-L1)

## particula.optics.polarized_rayleigh.PolarizedRayleighResult

*class* · *dataclass*

```python
class PolarizedRayleighResult
```

Radiance and hemispheric fluxes divided by incident irradiance.

**Attributes**

- `stokes` (`NDArray[np.float64]`) — Top outgoing (I, Q, U, V) radiance [sr⁻¹], shape (4,).
- `reflectance` (`float`) — Upward irradiance fraction at the layer top.
- `transmittance` (`float`) — Downward irradiance fraction reaching black ground, including the unscattered beam.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/polarized_rayleigh.py#L17-L30)

### particula.optics.polarized_rayleigh.PolarizedRayleighResult.reflectance

*attribute* · *instance attribute*

```python
reflectance: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/polarized_rayleigh.py#L29-L29)

### particula.optics.polarized_rayleigh.PolarizedRayleighResult.stokes

*attribute* · *instance attribute*

```python
stokes: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/polarized_rayleigh.py#L28-L28)

### particula.optics.polarized_rayleigh.PolarizedRayleighResult.transmittance

*attribute* · *instance attribute*

```python
transmittance: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/polarized_rayleigh.py#L30-L30)

### particula.optics.polarized_rayleigh.PolarizedRayleighResult.__init__

*method*

```python
def __init__(stokes: NDArray[np.float64], reflectance: float, transmittance: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/polarized_rayleigh.py#L0-L0)

## particula.optics.polarized_rayleigh._is_scalar_kind

*function*

```python
def _is_scalar_kind(value: object, kinds: str) -> bool
```

Check the scalar dtype without converting arrays or truncating floats.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/polarized_rayleigh.py#L87-L89)

## particula.optics.polarized_rayleigh._outgoing

*function*

```python
def _outgoing(depth: float, mu: NDArray[np.float64], weight: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

Return the reflected and transmitted fields for a unit beam.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/polarized_rayleigh.py#L55-L84)

## particula.optics.polarized_rayleigh._scattering_source

*function*

```python
def _scattering_source(mu: NDArray[np.float64], weight: NDArray[np.float64]) -> NDArray[np.float64]
```

Map one hemisphere's I, Q and direct beam to the diffuse source.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/polarized_rayleigh.py#L33-L52)

## particula.optics.polarized_rayleigh.solve_polarized_rayleigh

*function*

```python
def solve_polarized_rayleigh(optical_depth: float, view_zenith_deg: float, *, streams: int = 16) -> PolarizedRayleighResult
```

Calculate top polarized radiance for an unpolarized overhead beam.

Assumes one plane-parallel, nonabsorbing layer of ideal Rayleigh
scatterers (zero depolarization) over black ground. In the outgoing
ray's vertical plane, Q is parallel minus perpendicular radiance.
U and V vanish by symmetry. Multiply the returned values by incident
irradiance [W m⁻²] to obtain radiance [W m⁻² sr⁻¹] and fluxes [W m⁻²].

**Parameters**

- `optical_depth` (`float`) — Vertical scattering optical depth, 0 to 100.
- `view_zenith_deg` (`float`) — Outgoing angle from upward vertical, 0 to 89.99 degrees. Zero is a nadir view.
- `streams` (`int`) (default: `16`) — Gauss–Legendre nodes per hemisphere, 2 to 32.

**Returns**

- (`PolarizedRayleighResult`) — Irradiance-normalized Stokes radiance and reflected and transmitted
- (`PolarizedRayleighResult`) — fractions for the same layer.

**Raises**

- `ValueError` — If a scalar input is invalid or outside its range.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/polarized_rayleigh.py#L92-L138)
