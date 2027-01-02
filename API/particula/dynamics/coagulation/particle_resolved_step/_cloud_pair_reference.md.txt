# particula.dynamics.coagulation.particle_resolved_step._cloud_pair_reference

*module*

Instantaneous collection reference for small, pure-water CPU samples.

Each distinct physical pair is an alternative first event. In a well-mixed
volume V, its probability in dt is K dt / V to first order for collection
kernel K (Gillespie, 1972, Eqs. 3–4,
https://doi.org/10.1175/1520-0469(1972)029%3C1496:TSCMFC%3E2.0.CO;2).

Here we divide the one-merger inventory change by the box's dry air mass
Md and multiply by the pair rate K / V. The resulting contribution to the
expected specific tendency is the inventory change times K / (V Md).
This quadratic enumeration neither samples nor evolves the box. A supplied
manufactured kernel checks bookkeeping only, without qualifying a closure.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_cloud_pair_reference.py#L1-L1)

## particula.dynamics.coagulation.particle_resolved_step._cloud_pair_reference.CloudPairTendencies

*class*

```python
class CloudPairTendencies(NamedTuple)
```

Bases: `NamedTuple`

Liquid (kg) and number (#) per kg dry air per second, by category.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_cloud_pair_reference.py#L28-L34)

### particula.dynamics.coagulation.particle_resolved_step._cloud_pair_reference.CloudPairTendencies.cloud_liquid

*attribute* · *instance attribute*

```python
cloud_liquid: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_cloud_pair_reference.py#L31-L31)

### particula.dynamics.coagulation.particle_resolved_step._cloud_pair_reference.CloudPairTendencies.cloud_number

*attribute* · *instance attribute*

```python
cloud_number: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_cloud_pair_reference.py#L32-L32)

### particula.dynamics.coagulation.particle_resolved_step._cloud_pair_reference.CloudPairTendencies.rain_liquid

*attribute* · *instance attribute*

```python
rain_liquid: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_cloud_pair_reference.py#L33-L33)

### particula.dynamics.coagulation.particle_resolved_step._cloud_pair_reference.CloudPairTendencies.rain_number

*attribute* · *instance attribute*

```python
rain_number: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_cloud_pair_reference.py#L34-L34)

## particula.dynamics.coagulation.particle_resolved_step._cloud_pair_reference._as_float

*function*

```python
def _as_float(value: Fraction) -> float
```

Reject overflow and loss of a nonzero tendency on final rounding.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_cloud_pair_reference.py#L48-L56)

## particula.dynamics.coagulation.particle_resolved_step._cloud_pair_reference._kernel_value

*function*

```python
def _kernel_value(value: float) -> Fraction
```

Keep the binary64 value exact through weighting and summation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_cloud_pair_reference.py#L37-L45)

## particula.dynamics.coagulation.particle_resolved_step._cloud_pair_reference.cloud_pair_tendencies

*function*

```python
def cloud_pair_tendencies(particles: ParticleData, *, materials: tuple[tuple[str, float], ...], dry_air_mass: NDArray[np.float64], liquid_mass_cutoff: float, kernel: Callable[[float, float], float]) -> CloudPairTendencies
```

Sum initial expected changes over unordered occupied slots.

The projection validates the initial inventory. Changes are computed
locally so that unrelated drops cannot obscure small transfers. Compare
the exact sum of the two binary64 masses with the cutoff before rounding.
Charge does not enter this mass-only comparison. Inputs are read-only.

**Parameters**

- `particles` (`ParticleData`) — One resolved CPU box of volume V (m³) with one water lane, unit counts and optionally empty slots.
- `materials` (`tuple[tuple[str, float], ...]`) — Single ("water", density in kg/m³) entry identifying the lane as in project_cloud_moments.
- `dry_air_mass` (`NDArray[np.float64]`) — Positive float64 array of shape (1,) with Md in kg.
- `liquid_mass_cutoff` (`float`) — Positive finite float64 mass (kg). Drops below it are cloud and drops at or above it are rain.
- `kernel` (`Callable[[float, float], float]`) — Pure symmetric function of two drop masses (kg), returning finite nonnegative float64 K (m³/s). Both orders are checked for each physical pair, including pairs of equal-sized drops.

**Returns**

- (`CloudPairTendencies`) — (dqc/dt, dNc/dt, dqr/dt, dNr/dt) per kg dry air per second.
- (`CloudPairTendencies`) — Water is in kg and number is a physical count.

**Raises**

- `TypeError` — Expected native ParticleData and a callable kernel.
- `ValueError` — Invalid sample, kernel values or arithmetic range.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_cloud_pair_reference.py#L59-L141)
