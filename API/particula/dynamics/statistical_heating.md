# particula.dynamics.statistical_heating

*module*

Column shortwave heating of air boxes containing statistical particles.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_heating.py#L1-L1)

## particula.dynamics.statistical_heating.StatisticalHeating

*class*

```python
class StatisticalHeating(NamedTuple)
```

Bases: `NamedTuple`

Top-first fluxes and air heating in the original physical box order.

**Attributes**

- `flux` (`ShortwaveFlux`) — Spectral flux at each interface in W m⁻² m⁻¹.
- `power_density` (`np.ndarray`) — Absorption in W/m³ by box.
- `temperature_rate` (`np.ndarray`) — Air temperature tendency in K/s by box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_heating.py#L15-L26)

### particula.dynamics.statistical_heating.StatisticalHeating.flux

*attribute* · *instance attribute*

```python
flux: ShortwaveFlux
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_heating.py#L24-L24)

### particula.dynamics.statistical_heating.StatisticalHeating.power_density

*attribute* · *instance attribute*

```python
power_density: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_heating.py#L25-L25)

### particula.dynamics.statistical_heating.StatisticalHeating.temperature_rate

*attribute* · *instance attribute*

```python
temperature_rate: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_heating.py#L26-L26)

## particula.dynamics.statistical_heating.get_statistical_heating

*function*

```python
def get_statistical_heating(particles, config, sun, surface, *, interface_height, layer_box_ids, heat_capacity, core_material=None, statistical_quadrature='rank', streams=8)
```

Return aerosol shortwave heating assuming local transfer to air.

Each box represents one uniform layer. The net downward flux lost across
that layer heats its air. No individual temperatures or evaporative
response are inferred. This CPU calculation leaves the snapshot unchanged.

**Parameters**

- `particles` — Statistical particle data for the column.
- `config` — OpticalConfig for the wet aerosol, water last.
- `sun` — SolarInput on the same spectral grid as the aerosol.
- `surface` — Lower boundary on that grid.
- `interface_height` — Descending interface heights (m), length boxes + 1.
- `layer_box_ids` — Permutation of physical box IDs, top first.
- `heat_capacity` — Air heat capacity per volume (J m⁻³ K⁻¹), common or per box in particle storage order.
- `core_material` (default: `None`) — Optional dry core material index.
- `statistical_quadrature` (default: `'rank'`) — Use rank or subgroup optical integration.
- `streams` (default: `8`) — Angular ordinates per hemisphere for solve_shortwave.

**Returns**

- StatisticalHeating. Multiply the rate by the forcing interval (s)
- to obtain the explicit temperature increment (K) for each box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_heating.py#L29-L105)
