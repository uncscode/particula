# particula.dynamics._forced_parcel

*module*

CPU input boundary for single-water parcel growth on carried particles.

Use the growth law in dynamics.parcel directly at a supplied atmospheric
state. These private rates describe an instant, before stepping, enforcing
donor limits or accepting transfers. They cannot be applied as an exchange.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L1-L1)

## particula.dynamics._forced_parcel._Carried

*class* · *dataclass*

```python
class _Carried
```

Occupied slots, radii in m and liquid volume divided by 4π/3 in m³.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L195-L202)

### particula.dynamics._forced_parcel._Carried.dry

*attribute* · *instance attribute*

```python
dry: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L200-L200)

### particula.dynamics._forced_parcel._Carried.slots

*attribute* · *instance attribute*

```python
slots: NDArray[np.intp]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L199-L199)

### particula.dynamics._forced_parcel._Carried.water_r3

*attribute* · *instance attribute*

```python
water_r3: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L202-L202)

### particula.dynamics._forced_parcel._Carried.wet

*attribute* · *instance attribute*

```python
wet: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L201-L201)

### particula.dynamics._forced_parcel._Carried.__init__

*method*

```python
def __init__(slots: NDArray[np.intp], dry: FloatArray, wet: FloatArray, water_r3: FloatArray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L0-L0)

## particula.dynamics._forced_parcel._CellRates

*class* · *dataclass*

```python
class _CellRates
```

Occupied slots and their instantaneous growth at one air state.

Radii are in m. Water rates are kg/s per particle. The liquid mixing
ratio rate is kg/(kg dry s) for the whole cell, positive for uptake.
Slot indices address the original box, including gaps from padding.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L74-L88)

### particula.dynamics._forced_parcel._CellRates.dry_radius

*attribute* · *instance attribute*

```python
dry_radius: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L84-L84)

### particula.dynamics._forced_parcel._CellRates.growth

*attribute* · *instance attribute*

```python
growth: _WaterGrowth
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L86-L86)

### particula.dynamics._forced_parcel._CellRates.liquid_mixing_rate

*attribute* · *instance attribute*

```python
liquid_mixing_rate: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L88-L88)

### particula.dynamics._forced_parcel._CellRates.slots

*attribute* · *instance attribute*

```python
slots: NDArray[np.intp]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L83-L83)

### particula.dynamics._forced_parcel._CellRates.water_rate

*attribute* · *instance attribute*

```python
water_rate: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L87-L87)

### particula.dynamics._forced_parcel._CellRates.wet_radius

*attribute* · *instance attribute*

```python
wet_radius: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L85-L85)

### particula.dynamics._forced_parcel._CellRates.__init__

*method*

```python
def __init__(slots: NDArray[np.intp], dry_radius: FloatArray, wet_radius: FloatArray, growth: _WaterGrowth, water_rate: FloatArray, liquid_mixing_rate: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L0-L0)

## particula.dynamics._forced_parcel._WaterParcel

*class* · *dataclass*

```python
class _WaterParcel
```

Bind the ordered native lanes and gas constants for a warm carrier.

Particle materials have no names in ParticleData. The caller identifies
the dry and liquid lanes, checked against their densities (kg/m³).
The air model supplies dry and vapor gas constants in J/(kg K). Only
the particle law uses the parcel module's own water vapor constant.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L29-L71)

### particula.dynamics._forced_parcel._WaterParcel.dry_density

*attribute* · *instance attribute*

```python
dry_density: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L40-L40)

### particula.dynamics._forced_parcel._WaterParcel.dry_lane

*attribute* · *instance attribute*

```python
dry_lane: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L41-L41)

### particula.dynamics._forced_parcel._WaterParcel.gas_names

*attribute* · *instance attribute*

```python
gas_names: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L43-L43)

### particula.dynamics._forced_parcel._WaterParcel.kappa

*attribute* · *instance attribute*

```python
kappa: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L39-L39)

### particula.dynamics._forced_parcel._WaterParcel.liquid_lane

*attribute* · *instance attribute*

```python
liquid_lane: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L42-L42)

### particula.dynamics._forced_parcel._WaterParcel.rd

*attribute* · *instance attribute*

```python
rd: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L45-L45)

### particula.dynamics._forced_parcel._WaterParcel.rv

*attribute* · *instance attribute*

```python
rv: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L46-L46)

### particula.dynamics._forced_parcel._WaterParcel.vapor_lane

*attribute* · *instance attribute*

```python
vapor_lane: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L44-L44)

### particula.dynamics._forced_parcel._WaterParcel.__init__

*method*

```python
def __init__(kappa: float, dry_density: float, dry_lane: int, liquid_lane: int, gas_names: tuple[str, ...], vapor_lane: int, rd: float, rv: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L0-L0)

### particula.dynamics._forced_parcel._WaterParcel.__post_init__

*method*

```python
def __post_init__() -> None
```

Validate process parameters independently of the borrowed state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L48-L71)

## particula.dynamics._forced_parcel._carried

*function*

```python
def _carried(state: Aerosol, process: _WaterParcel, box: int) -> _Carried
```

Recover each class from the stored masses before evaluating any box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L205-L224)

## particula.dynamics._forced_parcel._cell_rates

*function*

```python
def _cell_rates(state: Aerosol, process: _WaterParcel, box: int, dry_mass: float, rh: float, carried: _Carried) -> _CellRates | None
```

Evaluate only populated slots, without re-equilibrating the water.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L227-L262)

## particula.dynamics._forced_parcel._check_air

*function*

```python
def _check_air(state: Aerosol, process: _WaterParcel, dry_mass: FloatArray) -> FloatArray
```

Cross-check the carrier EOS and humidity against native gas density.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L137-L192)

## particula.dynamics._forced_parcel._check_binding

*function*

```python
def _check_binding(state: Aerosol, process: _WaterParcel, *, host: bool = False) -> None
```

Check mutable storage again before any class enters the rate law.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L91-L134)

## particula.dynamics._forced_parcel._initial_rates

*function*

```python
def _initial_rates(state: Aerosol, *, process: _WaterParcel, dry_mass: FloatArray) -> tuple[_CellRates | None, ...]
```

Read native CPU boxes with physical volumes and dry air masses (kg).

This test diagnostic probes the law independently of interval stepping.
Validate the whole batch, then return one detached rate record per box
in input order. Empty boxes return None and never enter the growth law.
No state is advanced or written. The caller owns the air history.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L265-L287)
