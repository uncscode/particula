# particula.gpu.kernels._statistical_coagulation

*module*

Exact weighted event races on resident statistical collision cohorts.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L1-L1)

## particula.gpu.kernels._statistical_coagulation._COUNTER_LIMIT

*attribute* · *module attribute*

```python
_COUNTER_LIMIT = wp.constant(wp.uint64(18446744073709551615))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L21-L21)

## particula.gpu.kernels._statistical_coagulation._DEBIT_TOLERANCE

*attribute* · *module attribute*

```python
_DEBIT_TOLERANCE = wp.constant(wp.float64(DEBIT_RELATIVE_TOLERANCE))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L17-L17)

## particula.gpu.kernels._statistical_coagulation._GOLDEN

*attribute* · *module attribute*

```python
_GOLDEN = wp.constant(wp.uint64(11400714819323198485))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L18-L18)

## particula.gpu.kernels._statistical_coagulation._MAX_CHARGE

*attribute* · *module attribute*

```python
_MAX_CHARGE = wp.constant(wp.int64(2 ** 63 - 1))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L22-L22)

## particula.gpu.kernels._statistical_coagulation._MIN_CHARGE

*attribute* · *module attribute*

```python
_MIN_CHARGE = wp.constant(wp.int64(-2 ** 63))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L23-L23)

## particula.gpu.kernels._statistical_coagulation._MIX_FIRST

*attribute* · *module attribute*

```python
_MIX_FIRST = wp.constant(wp.uint64(13787848793156543929))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L19-L19)

## particula.gpu.kernels._statistical_coagulation._MIX_SECOND

*attribute* · *module attribute*

```python
_MIX_SECOND = wp.constant(wp.uint64(10723151780598845931))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L20-L20)

## particula.gpu.kernels._statistical_coagulation._SPHERE

*attribute* · *module attribute*

```python
_SPHERE = wp.constant(wp.float64(4.1887902047863905))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L24-L24)

## particula.gpu.kernels._statistical_coagulation.Cohorts

*class*

```python
class Cohorts
```

Per-box member kg, physical multiplicity and signed elementary charge.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L27-L35)

### particula.gpu.kernels._statistical_coagulation.Cohorts.charge

*attribute* · *instance attribute*

```python
charge: wp.array2d(dtype=wp.int64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L33-L33)

### particula.gpu.kernels._statistical_coagulation.Cohorts.count

*attribute* · *instance attribute*

```python
count: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L32-L32)

### particula.gpu.kernels._statistical_coagulation.Cohorts.mass

*attribute* · *instance attribute*

```python
mass: wp.array3d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L31-L31)

### particula.gpu.kernels._statistical_coagulation.Cohorts.origin

*attribute* · *instance attribute*

```python
origin: wp.array2d(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L34-L34)

### particula.gpu.kernels._statistical_coagulation.Cohorts.subgroup

*attribute* · *instance attribute*

```python
subgroup: wp.array2d(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L35-L35)

## particula.gpu.kernels._statistical_coagulation.Forcing

*class*

```python
class Forcing
```

Per-box temperature, pressure, dissipation, fluid density and m³.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L54-L63)

### particula.gpu.kernels._statistical_coagulation.Forcing.dissipation

*attribute* · *instance attribute*

```python
dissipation: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L60-L60)

### particula.gpu.kernels._statistical_coagulation.Forcing.fluid_density

*attribute* · *instance attribute*

```python
fluid_density: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L61-L61)

### particula.gpu.kernels._statistical_coagulation.Forcing.max_batch_size

*attribute* · *instance attribute*

```python
max_batch_size: wp.float64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L63-L63)

### particula.gpu.kernels._statistical_coagulation.Forcing.pressure

*attribute* · *instance attribute*

```python
pressure: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L59-L59)

### particula.gpu.kernels._statistical_coagulation.Forcing.temperature

*attribute* · *instance attribute*

```python
temperature: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L58-L58)

### particula.gpu.kernels._statistical_coagulation.Forcing.volume

*attribute* · *instance attribute*

```python
volume: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L62-L62)

## particula.gpu.kernels._statistical_coagulation.Race

*class*

```python
class Race
```

Per-box status, accepted events, elapsed seconds and row hazard sums.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L38-L51)

### particula.gpu.kernels._statistical_coagulation.Race.elapsed

*attribute* · *instance attribute*

```python
elapsed: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L45-L45)

### particula.gpu.kernels._statistical_coagulation.Race.events

*attribute* · *instance attribute*

```python
events: wp.array(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L43-L43)

### particula.gpu.kernels._statistical_coagulation.Race.extent

*attribute* · *instance attribute*

```python
extent: wp.array(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L44-L44)

### particula.gpu.kernels._statistical_coagulation.Race.radius

*attribute* · *instance attribute*

```python
radius: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L46-L46)

### particula.gpu.kernels._statistical_coagulation.Race.rate

*attribute* · *instance attribute*

```python
rate: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L49-L49)

### particula.gpu.kernels._statistical_coagulation.Race.row_rate

*attribute* · *instance attribute*

```python
row_rate: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L48-L48)

### particula.gpu.kernels._statistical_coagulation.Race.settling_density

*attribute* · *instance attribute*

```python
settling_density: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L50-L50)

### particula.gpu.kernels._statistical_coagulation.Race.status

*attribute* · *instance attribute*

```python
status: wp.array(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L42-L42)

### particula.gpu.kernels._statistical_coagulation.Race.subgroup_count

*attribute* · *instance attribute*

```python
subgroup_count: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L51-L51)

### particula.gpu.kernels._statistical_coagulation.Race.wet_mass

*attribute* · *instance attribute*

```python
wet_mass: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L47-L47)

## particula.gpu.kernels._statistical_coagulation._admit_pairs

*function*

```python
def _admit_pairs(box: wp.int32, state: Cohorts, race: Race, pair_budget: wp.int64, density_override: wp.float64)
```

Bound the live upper triangle and obtain its settling density.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L106-L144)

## particula.gpu.kernels._statistical_coagulation._charge_fits

*function*

```python
def _charge_fits(first_charge: wp.int64, second_charge: wp.int64)
```

Check integer addition bounds before calculating the daughter charge.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L490-L500)

## particula.gpu.kernels._statistical_coagulation._compact_masses

*function*

```python
def _compact_masses(box: wp.int32, first: wp.int32, second: wp.int32, daughter: wp.int32, state: Cohorts, extent: wp.int32)
```

Pack surviving masses in order and append the species-wise sum (kg).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L460-L487)

## particula.gpu.kernels._statistical_coagulation._debit

*function*

```python
def _debit(box: wp.int32, first: wp.int32, second: wp.int32, state: Cohorts)
```

Debit the selected parents and return the physical collision count.

A negative result marks a parent decrement below fp64 resolution.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L447-L457)

## particula.gpu.kernels._statistical_coagulation._debit_packet

*function*

```python
def _debit_packet(box: wp.int32, first: wp.int32, second: wp.int32, state: Cohorts, transfer: wp.float64)
```

Debit both parent legs, returning a negative value on precision loss.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L422-L444)

## particula.gpu.kernels._statistical_coagulation._event_weight

*function*

```python
def _event_weight(first_count: wp.float64, second_count: wp.float64, same: wp.bool)
```

Physical collision multiplicity consumed by one selected packet event.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L160-L167)

## particula.gpu.kernels._statistical_coagulation._insert_daughter

*function*

```python
def _insert_daughter(box: wp.int32, first: wp.int32, second: wp.int32, transfer: wp.float64, state: Cohorts, extent: wp.int32)
```

Keep survivor order stable and append one immediately eligible product.

Returns a zero status on success, or a negative code for a capacity,
charge or species-mass failure within the staged update.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L503-L548)

## particula.gpu.kernels._statistical_coagulation._member_properties

*function*

```python
def _member_properties(box: wp.int32, slot: wp.int32, state: Cohorts, density: wp.array(dtype=wp.float64), race: Race)
```

Calculate wet member mass (kg) and volume-equivalent radius (m).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L66-L93)

## particula.gpu.kernels._statistical_coagulation._packet_weight

*function*

```python
def _packet_weight(first_count: wp.float64, second_count: wp.float64, same: wp.bool, cap: wp.float64)
```

Use the same bounded transfer for both selection and parent debit.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L170-L186)

## particula.gpu.kernels._statistical_coagulation._propensity

*function*

```python
def _propensity(box: wp.int32, first: wp.int32, second: wp.int32, state: Cohorts, race: Race, forcing: Forcing, mask: wp.int32, capture: CaptureData, use_optimized: wp.int32)
```

Return this unordered cohort pair's event intensity (s⁻¹).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L230-L286)

## particula.gpu.kernels._statistical_coagulation._row_hazards

*function*

```python
def _row_hazards(box: wp.int32, first: wp.int32, state: Cohorts, race: Race, forcing: Forcing, mask: wp.int32, capture: CaptureData, use_optimized: wp.int32)
```

Sum exact upper-triangle intensities using one worker per live row.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L289-L322)

## particula.gpu.kernels._statistical_coagulation._scaled_pair_rate

*function*

```python
def _scaled_pair_rate(kernel: wp.float64, first_count: wp.float64, second_count: wp.float64, volume: wp.float64)
```

Scale a material kernel by two physical counts and parcel volume.

The ordinary calculation scales the larger weight by parcel volume. When
an intermediate overflows or underflows, log scaling recovers a finite
representable product across the extended fp64 input range.

**Parameters**

- `kernel` (`wp.float64`) — Brownian or other material collision kernel (m³/s).
- `first_count` (`wp.float64`) — First nonnegative count factor.
- `second_count` (`wp.float64`) — Second nonnegative count factor.
- `volume` (`wp.float64`) — Positive parcel air volume (m³).

**Returns**

- Scaled pair rate (s⁻¹).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L189-L227)

## particula.gpu.kernels._statistical_coagulation._select_and_collide

*function*

```python
def _select_and_collide(box: wp.int32, state: Cohorts, race: Race, forcing: Forcing, mask: wp.int32, capture: CaptureData, use_optimized: wp.int32, key: wp.array(dtype=wp.uint64), counter: wp.array(dtype=wp.uint64), duration: wp.float64, max_events: wp.int32)
```

Advance one Gillespie race per box, conserving wet material and charge.

Only staged arrays are writable. A positive status finishes this parcel;
negative codes reject the enclosing transaction without publishing a draw.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L590-L646)

## particula.gpu.kernels._statistical_coagulation._select_pair

*function*

```python
def _select_pair(box: wp.int32, target: wp.float64, state: Cohorts, race: Race, forcing: Forcing, mask: wp.int32, capture: CaptureData, use_optimized: wp.int32)
```

Invert the ordered row and pair CDFs at one event-rate threshold.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L375-L419)

## particula.gpu.kernels._statistical_coagulation._sum_hazards

*function*

```python
def _sum_hazards(box: wp.int32, race: Race)
```

Sum rows in physical slot order, retaining one intensity per parcel.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L340-L352)

## particula.gpu.kernels._statistical_coagulation._ticket

*function*

```python
def _ticket(key: wp.uint64, counter: wp.uint64)
```

Return one open-interval uniform from a box-local SplitMix64 counter.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L363-L372)

## particula.gpu.kernels._statistical_coagulation._wait_for_event

*function*

```python
def _wait_for_event(box: wp.int32, race: Race, key: wp.uint64, counter: wp.array(dtype=wp.uint64), duration: wp.float64)
```

Consume the waiting ticket; reject work or mark a completed time span.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L551-L587)

## particula.gpu.kernels._statistical_coagulation.admit_pairs

*function*

```python
def admit_pairs(state: Cohorts, race: Race, pair_budget: wp.int64, density_override: wp.float64)
```

Bound the live upper triangle and obtain its settling density.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L147-L157)

## particula.gpu.kernels._statistical_coagulation.member_properties

*function*

```python
def member_properties(state: Cohorts, density: wp.array(dtype=wp.float64), race: Race)
```

Calculate wet member mass (kg) and volume-equivalent radius (m).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L96-L103)

## particula.gpu.kernels._statistical_coagulation.row_hazards

*function*

```python
def row_hazards(state: Cohorts, race: Race, forcing: Forcing, mask: wp.int32, capture: CaptureData, use_optimized: wp.int32)
```

Sum exact upper-triangle intensities using one worker per live row.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L325-L337)

## particula.gpu.kernels._statistical_coagulation.run_statistical_races

*function*

```python
def run_statistical_races(state: Cohorts, density: wp.array(dtype=wp.float64), race: Race, forcing: Forcing, mask: wp.int32, capture: CaptureData, use_optimized: wp.int32, key: wp.array(dtype=wp.uint64), counter: wp.array(dtype=wp.uint64), duration: wp.float64, max_events: wp.int32, pair_budget: wp.int64, density_override: wp.float64)
```

Run bounded full-pair races without polling the host between events.

One worker owns a parcel for the interval. The same ordered propensities
and ticket draws as the parallel single-process sampler are used.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L697-L759)

## particula.gpu.kernels._statistical_coagulation.select_and_collide

*function*

```python
def select_and_collide(state: Cohorts, race: Race, forcing: Forcing, mask: wp.int32, capture: CaptureData, use_optimized: wp.int32, key: wp.array(dtype=wp.uint64), counter: wp.array(dtype=wp.uint64), duration: wp.float64, max_events: wp.int32)
```

Advance one Gillespie event per box with charge and mass closure.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L649-L677)

## particula.gpu.kernels._statistical_coagulation.sum_hazards

*function*

```python
def sum_hazards(race: Race)
```

Sum rows in physical slot order, retaining one intensity per parcel.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L355-L360)

## particula.gpu.kernels._statistical_coagulation.validate_forcing

*function*

```python
def validate_forcing(forcing: Forcing, status: wp.array(dtype=wp.int32))
```

Reject nonphysical or nonfinite parcel forcing before sampling.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation.py#L680-L694)
