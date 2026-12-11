# particula.dynamics.statistical_parcel

*module*

Handoff between one statistical aerosol box and the wet rising-parcel law.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_parcel.py#L1-L1)

## particula.dynamics.statistical_parcel.StatisticalParcelHandoff

*class*

```python
class StatisticalParcelHandoff
```

Bind statistical flanks to physical classes of one closed wet parcel.

Pass `initial` to `run_parcel` and pass its trajectory back to
`aerosol_at` for an owned statistical snapshot. Each quadrature node
carries a physical count, individual material masses and liquid water.
The parcel integrator owns the pressure, temperature and vapor feedback.

**Attributes**

- `initial` — Wet multi-vapor initial state with finite gas reservoirs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_parcel.py#L65-L242)

### particula.dynamics.statistical_parcel.StatisticalParcelHandoff.initial

*attribute* · *instance attribute*

```python
initial = MultiVaporParcelInitialState(masses=self._nodes.masses[0], number=self._nodes.population[0], vapor=gas.concentration[0] * volume / dry_air_mass, material_names=tuple(materials), density=self._nodes.density, vapors=vapors, activity_strategy=activity_strategy, pressure=pressure, temperature=temperature, dry_air_mass=dry_air_mass, height=height, surface_tension=surface_tension)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_parcel.py#L158-L171)

### particula.dynamics.statistical_parcel.StatisticalParcelHandoff.__init__

*method*

```python
def __init__(aerosol: Aerosol[StatisticalParticleData], *, vapors: tuple[ParcelVapor, ...], activity_strategy: ActivityStrategy, flank_intervals: int = 1, quadrature: str = 'auto', height: float = 0.0, surface_tension: float = 0.072)
```

Bind the parcel and infer dry-air mass from its initial gas law.

**Parameters**

- `aerosol` (`Aerosol[StatisticalParticleData]`) — One statistical box with pressure (Pa), temperature (K), volume (m³) and gas mass concentrations (kg/m³). The gas law determines humidity from the finite inventories.
- `vapors` (`tuple[ParcelVapor, ...]`) — One entry per gas, in the native gas order with matching molar mass and partitioning flag. The vapor named `water` determines the liquid-water material lane. The remaining material lanes follow the statistical dry-species order.
- `activity_strategy` (`ActivityStrategy`) — Activity model for that wet material order.
- `flank_intervals` (`int`) (default: `1`) — Minimum integration intervals per fitted flank.
- `height` (`float`) (default: `0.0`) — Initial height (m).
- `surface_tension` (`float`) (default: `0.072`) — Constant liquid surface tension (N/m).

**Raises**

- `ValueError` — The layout, gas bindings or gas law is incompatible.
- `TypeError` — The supplied population is not statistical.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_parcel.py#L77-L177)

### particula.dynamics.statistical_parcel.StatisticalParcelHandoff.aerosol_at

*method*

```python
def aerosol_at(trajectory: MultiVaporParcelTrajectory, sample: int) -> Aerosol[StatisticalParticleData]
```

Restore an accepted sample with parcel-local volume and humidity.

**Parameters**

- `trajectory` (`MultiVaporParcelTrajectory`) — Output of the wet parcel solver for this binding.
- `sample` (`int`) — Time-index into that trajectory, including negative indices.

**Returns**

- (`Aerosol[StatisticalParticleData]`) — Owned statistical aerosol with conserved physical counts, evolved
- (`Aerosol[StatisticalParticleData]`) — particle composition and parcel clocks in seconds. Vapor mass
- (`Aerosol[StatisticalParticleData]`) — concentrations (kg/m³) use the volume at the observation.
- (`Aerosol[StatisticalParticleData]`) — Saturation ratios use each vapor's pure saturation pressure.

**Raises**

- `ValueError` — The trajectory belongs to another initial state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_parcel.py#L179-L242)

## particula.dynamics.statistical_parcel._bind_parcel_layout

*function*

```python
def _bind_parcel_layout(particles, vapors, water_index, flank_intervals, quadrature)
```

Select and bind parcel quadrature within the 32 MiB dense ROS3 cap.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_parcel.py#L25-L62)
