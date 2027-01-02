# particula.coupling.surface_emission

*module*

Finite-bed dust emission under a prescribed piecewise-linear wind.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L1-L1)

## particula.coupling.surface_emission._MASS_UNIT

*attribute* · *module attribute*

```python
_MASS_UNIT = Fraction(ulp(0.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L20-L20)

## particula.coupling.surface_emission.BedPatch

*class* · *dataclass*

```python
class BedPatch
```

A bottom cell's erodible slope area (m²) and initial kg per class.

Set start_threshold to the sand's starting friction velocity (m/s)
to share motion across dust classes. Between stop and start the patch
begins at rest unless initially_moving is True. Omit start_threshold
to use independent class thresholds without memory.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L69-L124)

### particula.coupling.surface_emission.BedPatch.area

*attribute* · *instance attribute*

```python
area: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L81-L81)

### particula.coupling.surface_emission.BedPatch.available

*attribute* · *instance attribute*

```python
available: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L82-L82)

### particula.coupling.surface_emission.BedPatch.cell

*attribute* · *instance attribute*

```python
cell: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L80-L80)

### particula.coupling.surface_emission.BedPatch.initially_moving

*attribute* · *class attribute* · *instance attribute*

```python
initially_moving: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L84-L84)

### particula.coupling.surface_emission.BedPatch.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L79-L79)

### particula.coupling.surface_emission.BedPatch.start_threshold

*attribute* · *class attribute* · *instance attribute*

```python
start_threshold: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L83-L83)

### particula.coupling.surface_emission.BedPatch.__init__

*method*

```python
def __init__(name: str, cell: int, area: float, available: tuple, start_threshold: float | None = None, initially_moving: bool = False) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L0-L0)

### particula.coupling.surface_emission.BedPatch.__post_init__

*method*

```python
def __post_init__()
```

Check patch identity, physical surface area and inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L86-L117)

### particula.coupling.surface_emission.BedPatch._configuration

*method*

```python
def _configuration()
```

Keep existing replay signatures for memoryless patches.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L119-L124)

## particula.coupling.surface_emission.DustClass

*class* · *dataclass*

```python
class DustClass
```

Properties of an emitted dry spherical class in SI units.

threshold is friction velocity (m/s), coefficient is kg/m²/s above
normalized excess shear, diameter is m, density is kg/m³, slip is
prescribed downward terminal speed (m/s), fractions are dry mass fractions.
With patch motion enabled, all classes share the sand's stopping threshold.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L23-L66)

### particula.coupling.surface_emission.DustClass.coefficient

*attribute* · *instance attribute*

```python
coefficient: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L35-L35)

### particula.coupling.surface_emission.DustClass.density

*attribute* · *instance attribute*

```python
density: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L37-L37)

### particula.coupling.surface_emission.DustClass.diameter

*attribute* · *instance attribute*

```python
diameter: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L36-L36)

### particula.coupling.surface_emission.DustClass.fractions

*attribute* · *instance attribute*

```python
fractions: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L38-L38)

### particula.coupling.surface_emission.DustClass.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L33-L33)

### particula.coupling.surface_emission.DustClass.slip

*attribute* · *class attribute* · *instance attribute*

```python
slip: float = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L39-L39)

### particula.coupling.surface_emission.DustClass.threshold

*attribute* · *instance attribute*

```python
threshold: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L34-L34)

### particula.coupling.surface_emission.DustClass.mass

*property*

```python
mass
```

Return kg per physical grain of the emitted diameter.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L64-L66)

### particula.coupling.surface_emission.DustClass.__init__

*method*

```python
def __init__(name: str, threshold: float, coefficient: float, diameter: float, density: float, fractions: tuple, slip: float = 0.0) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L0-L0)

### particula.coupling.surface_emission.DustClass.__post_init__

*method*

```python
def __post_init__()
```

Validate the dry mass and material partition.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L41-L61)

## particula.coupling.surface_emission.SurfaceEmission

*class*

```python
class SurfaceEmission
```

Prescribed bed exchange integrated over accepted replay intervals.

Each interval's integrated release enters at its left endpoint. Refining
accepted intervals refines the resulting transport timing. Forcing and
emission have independent outputs and share the same fixed grid and clock.
The bed balance for each patch and class retains every computed debit
across wind segments. For demands finer than the smallest positive
float64 mass, each boundary balance rounds to the nearest multiple of
that unit, with ties kept on the bed. The frame releases the difference
between those balances. Both outputs are stored as float64 kg.

Near underflow, binned mode keeps separate patch contributions when
they pass the local checks. If they fail, it pools the releases for
that cell and class in that frame and retries the material split.
It then checks accumulated rounding error across the whole class.
If that check fails, it rejects the schedule without regrouping cells
that passed locally, even if another grouping could work. Each resolved
slot must carry its own material shares.

At the float64 ceiling, only the release that empties the bed can be
reduced to avoid overflow. If the partition or a positive closing
release cannot be represented, schedule construction fails before
record allocation.

For patches with a start threshold, moving[boundary, patch] records
sand motion at accepted replay times. Other columns are False, and
moving is None when all patches use the memoryless law. Contact
decisions use squared shear from the supplied binary wind and drag
values. The rounded friction_velocity diagnostic can hide a near miss.
It reports the preceding frame's end sample at a shared time. A frame
starting at a different precision samples its own wind there. If the
squared speed overflows or underflows in float16 or float32, the
diagnostic uses float64 for that patch.

For custom float16 or float32 winds, the memoryless flux calculation
retries in float64 when a shear factor or intermediate loses range.
If a retry places an endpoint near threshold, it checks contact using
the original binary values. Small drag coefficients and changing
float16 winds can trigger frequent retries. Changed releases can
require more resolved slots and invalidate older checkpoints.

Construct the schedule inside `citations.collect()` to record the
emission law, even for a gust that releases zero mass. A later grid
run uses the stored releases without evaluating the law again.
Collection covers the native constructor and subclasses inheriting it.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L644-L1084)

### particula.coupling.surface_emission.SurfaceEmission.forcing_id

*attribute* · *instance attribute*

```python
forcing_id = forcing.identity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L752-L752)

### particula.coupling.surface_emission.SurfaceEmission.identity

*attribute* · *instance attribute*

```python
identity = digest.hexdigest()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L802-L802)

### particula.coupling.surface_emission.SurfaceEmission.materials

*attribute* · *instance attribute*

```python
materials = tuple(materials)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L720-L720)

### particula.coupling.surface_emission.SurfaceEmission.records

*attribute* · *instance attribute*

```python
records = np.argwhere(self.emitted > 0) if representation == 'resolved' else np.empty((0, 3), dtype=int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L757-L761)

### particula.coupling.surface_emission.SurfaceEmission.representation

*attribute* · *instance attribute*

```python
representation = representation
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L751-L751)

### particula.coupling.surface_emission.SurfaceEmission.__init__

*method*

```python
def __init__(forcing, flow, patches, classes, materials, *, drag_coefficient, reference_height, ejection_height, representation, capacity=None, device='cpu')
```

Sample wind above the bed, integrate gusts and reserve record slots.

reference_height and ejection_height are physical metres above bed.
capacity limits all resolved source records across the recording.
Per-class rates use piecewise linear horizontal winds between knots.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L692-L802)

### particula.coupling.surface_emission.SurfaceEmission._check_delivery

*method*

```python
def _check_delivery(initial, forcing)
```

Check both float64 limits before allocating slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L971-L1034)

### particula.coupling.surface_emission.SurfaceEmission._integrate

*method*

```python
def _integrate(forcing, segments, schedules, drag_coefficient)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L908-L969)

### particula.coupling.surface_emission.SurfaceEmission._motion_schedules

*method*

```python
def _motion_schedules(knots, records, samples, starts, drag_coefficient)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L881-L906)

### particula.coupling.surface_emission.SurfaceEmission._reference_points

*method*

```python
def _reference_points(grid, ejection_height, reference_height)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L804-L829)

### particula.coupling.surface_emission.SurfaceEmission._sample_and_integrate

*method*

```python
def _sample_and_integrate(forcing, flow, grid, ref, device, cd)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L831-L879)

### particula.coupling.surface_emission.SurfaceEmission.bind

*method*

```python
def bind(forcing, layout)
```

Check compatibility and construct stable weighted resolved slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L1036-L1062)

### particula.coupling.surface_emission.SurfaceEmission.field_increment

*method*

```python
def field_increment(index, layout, n)
```

Convert emitted kg to count and dry-material lanes.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L1064-L1084)

## particula.coupling.surface_emission._binary_fraction

*function*

```python
def _binary_fraction(value)
```

Preserve the supplied binary scalar without narrowing it.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L234-L238)

## particula.coupling.surface_emission._cell_totals

*function*

```python
def _cell_totals(cells, kg, pooled)
```

Combine only cells where direct material delivery would fail.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L302-L308)

## particula.coupling.surface_emission._check_ceiling

*function*

```python
def _check_ceiling(kg, bed, dust, resolved)
```

Check one active patch and class near the float64 ceiling.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L458-L488)

## particula.coupling.surface_emission._check_counts

*function*

```python
def _check_counts(kg, grain, forcing, cells, grouped)
```

Check binned counts known to coexist before outward transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L491-L508)

## particula.coupling.surface_emission._check_drift

*function*

```python
def _check_drift(errors)
```

Bound each material after all contributions at a boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L311-L314)

## particula.coupling.surface_emission._check_partition

*function*

```python
def _check_partition(kg, dust, resolved, drift, *, pooled=None)
```

Carry coarse rounding of material shares across releases.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L317-L370)

## particula.coupling.surface_emission._complete_schedule

*function*

```python
def _complete_schedule(source)
```

A custom constructor can still reject a finished base schedule.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L634-L641)

## particula.coupling.surface_emission._debit

*function*

```python
def _debit(stock, area, coefficient, duration, integral)
```

Subtract the segment demand in kg, capped by the available stock.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L241-L259)

## particula.coupling.surface_emission._emitted_prefixes

*function*

```python
def _emitted_prefixes(emitted)
```

Round each cumulative release once, independently of later frames.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L282-L299)

## particula.coupling.surface_emission._excess_integral

*function*

```python
def _excess_integral(u0, u1, threshold, cd)
```

Integrate positive normalized excess shear over unit linear-wind time.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L127-L179)

## particula.coupling.surface_emission._frame_balance

*function*

```python
def _frame_balance(stock)
```

Round only fractions of the smallest float64 kg, ties to the bed.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L262-L269)

## particula.coupling.surface_emission._horizontal_speed

*function*

```python
def _horizontal_speed(wind)
```

Return diagnostic wind speeds without losing narrow squared norms.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L598-L610)

## particula.coupling.surface_emission._integrate_shear

*function*

```python
def _integrate_shear(terms)
```

Integrate positive shear before dividing by the squared threshold.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L212-L231)

## particula.coupling.surface_emission._limit_frame_totals

*function*

```python
def _limit_frame_totals(releases, stock, closing)
```

Keep both exact and sequential sums finite near float64 overflow.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L426-L455)

## particula.coupling.surface_emission._linear_winds

*function*

```python
def _linear_winds(knots, records, wind, p)
```

Interpolate the original binary inputs without rounding contacts.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L511-L527)

## particula.coupling.surface_emission._motion_schedule

*function*

```python
def _motion_schedule(knots, records, samples, starts, p, stop, patch, cd)
```

Yield the initial state, then mean excess and state at each knot.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L573-L595)

## particula.coupling.surface_emission._motion_step

*function*

```python
def _motion_step(left, right, low, high, drag, moving)
```

Return normalized release and end state, resting at stop equality.

Keep squared speeds and contact decisions exact for the supplied
binary data. Rounding a near miss to contact can alter all later
intervals. Only the integrated flux needs floating point roots.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L545-L570)

## particula.coupling.surface_emission._partition_frames

*function*

```python
def _partition_frames(kg, dust, cells, resolved)
```

Try direct delivery first, then combine only failing cell bins.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L383-L423)

## particula.coupling.surface_emission._shear_quadratic

*function*

```python
def _shear_quadratic(u0, u1, threshold, cd, *, tiny=None)
```

Return excess shear coefficients and the crossing discriminant.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L182-L209)

## particula.coupling.surface_emission._small_payloads

*function*

```python
def _small_payloads(kg, dust)
```

Flag positive releases with a possible subnormal conversion.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L373-L380)

## particula.coupling.surface_emission._surface_sum

*function*

```python
def _surface_sum(values)
```

Sum a float64 surface lane, resolving intermediate overflow exactly.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L272-L279)

## particula.coupling.surface_emission._to_crossing

*function*

```python
def _to_crossing(a, b, c, level, stop_sq)
```

Integrate from above a level to the first contact on unit time.

The squared speed is a t² + 2 b t + c, with b < 0. For the smaller
root r, use r = (c - level) / (-b + sqrt(discriminant)). Eliminate
a r² with the root equation to integrate without cancellation.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L530-L542)

## particula.coupling.surface_emission._wind_segments

*function*

```python
def _wind_segments(forcing, knots, wind, starts)
```

Use a common wind dtype and clock within each accepted frame.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L613-L631)
