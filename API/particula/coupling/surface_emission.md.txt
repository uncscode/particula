# particula.coupling.surface_emission

*module*

Finite-bed dust emission under a prescribed piecewise-linear wind.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L1-L1)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L66-L121)

### particula.coupling.surface_emission.BedPatch.area

*attribute* · *instance attribute*

```python
area: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L78-L78)

### particula.coupling.surface_emission.BedPatch.available

*attribute* · *instance attribute*

```python
available: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L79-L79)

### particula.coupling.surface_emission.BedPatch.cell

*attribute* · *instance attribute*

```python
cell: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L77-L77)

### particula.coupling.surface_emission.BedPatch.initially_moving

*attribute* · *class attribute* · *instance attribute*

```python
initially_moving: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L81-L81)

### particula.coupling.surface_emission.BedPatch.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L76-L76)

### particula.coupling.surface_emission.BedPatch.start_threshold

*attribute* · *class attribute* · *instance attribute*

```python
start_threshold: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L80-L80)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L83-L114)

### particula.coupling.surface_emission.BedPatch._configuration

*method*

```python
def _configuration()
```

Keep existing replay signatures for memoryless patches.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L116-L121)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L20-L63)

### particula.coupling.surface_emission.DustClass.coefficient

*attribute* · *instance attribute*

```python
coefficient: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L32-L32)

### particula.coupling.surface_emission.DustClass.density

*attribute* · *instance attribute*

```python
density: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L34-L34)

### particula.coupling.surface_emission.DustClass.diameter

*attribute* · *instance attribute*

```python
diameter: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L33-L33)

### particula.coupling.surface_emission.DustClass.fractions

*attribute* · *instance attribute*

```python
fractions: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L35-L35)

### particula.coupling.surface_emission.DustClass.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L30-L30)

### particula.coupling.surface_emission.DustClass.slip

*attribute* · *class attribute* · *instance attribute*

```python
slip: float = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L36-L36)

### particula.coupling.surface_emission.DustClass.threshold

*attribute* · *instance attribute*

```python
threshold: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L31-L31)

### particula.coupling.surface_emission.DustClass.mass

*property*

```python
mass
```

Return kg per physical grain of the emitted diameter.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L61-L63)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L38-L58)

## particula.coupling.surface_emission.SurfaceEmission

*class*

```python
class SurfaceEmission
```

Prescribed bed exchange integrated over accepted replay intervals.

Each interval's integrated release enters at its left endpoint. Refining
accepted intervals refines the resulting transport timing. Forcing and
emission have independent outputs and share the same fixed grid and clock.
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

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L371-L693)

### particula.coupling.surface_emission.SurfaceEmission.forcing_id

*attribute* · *instance attribute*

```python
forcing_id = forcing.identity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L460-L460)

### particula.coupling.surface_emission.SurfaceEmission.identity

*attribute* · *instance attribute*

```python
identity = digest.hexdigest()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L507-L507)

### particula.coupling.surface_emission.SurfaceEmission.materials

*attribute* · *instance attribute*

```python
materials = tuple(materials)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L428-L428)

### particula.coupling.surface_emission.SurfaceEmission.records

*attribute* · *instance attribute*

```python
records = np.argwhere(self.emitted > 0) if representation == 'resolved' else np.empty((0, 3), dtype=int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L465-L469)

### particula.coupling.surface_emission.SurfaceEmission.representation

*attribute* · *instance attribute*

```python
representation = representation
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L459-L459)

### particula.coupling.surface_emission.SurfaceEmission.__init__

*method*

```python
def __init__(forcing, flow, patches, classes, materials, *, drag_coefficient, reference_height, ejection_height, representation, capacity=None, device='cpu')
```

Sample wind above the bed, integrate gusts and reserve record slots.

reference_height and ejection_height are physical metres above bed.
capacity limits all resolved source records across the recording.
Per-class rates use piecewise linear horizontal winds between knots.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L400-L507)

### particula.coupling.surface_emission.SurfaceEmission._integrate

*method*

```python
def _integrate(forcing, segments, schedules, drag_coefficient)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L613-L651)

### particula.coupling.surface_emission.SurfaceEmission._motion_schedules

*method*

```python
def _motion_schedules(knots, records, samples, starts, drag_coefficient)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L586-L611)

### particula.coupling.surface_emission.SurfaceEmission._reference_points

*method*

```python
def _reference_points(grid, ejection_height, reference_height)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L509-L534)

### particula.coupling.surface_emission.SurfaceEmission._sample_and_integrate

*method*

```python
def _sample_and_integrate(forcing, flow, grid, ref, device, cd)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L536-L584)

### particula.coupling.surface_emission.SurfaceEmission.bind

*method*

```python
def bind(forcing, layout)
```

Check compatibility and construct stable weighted resolved slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L653-L679)

### particula.coupling.surface_emission.SurfaceEmission.field_increment

*method*

```python
def field_increment(index, layout, n)
```

Convert emitted kg to count and dry-material lanes.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L681-L693)

## particula.coupling.surface_emission._binary_fraction

*function*

```python
def _binary_fraction(value)
```

Preserve the supplied scalar exactly when locating a crossing.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L231-L235)

## particula.coupling.surface_emission._complete_schedule

*function*

```python
def _complete_schedule(source)
```

A custom constructor can still reject a finished base schedule.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L361-L368)

## particula.coupling.surface_emission._excess_integral

*function*

```python
def _excess_integral(u0, u1, threshold, cd)
```

Integrate positive normalized excess shear over unit linear-wind time.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L124-L176)

## particula.coupling.surface_emission._horizontal_speed

*function*

```python
def _horizontal_speed(wind)
```

Return diagnostic wind speeds without losing narrow squared norms.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L325-L337)

## particula.coupling.surface_emission._integrate_shear

*function*

```python
def _integrate_shear(terms)
```

Integrate positive shear before dividing by the squared threshold.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L209-L228)

## particula.coupling.surface_emission._linear_winds

*function*

```python
def _linear_winds(knots, records, wind, p)
```

Interpolate the original binary inputs without rounding contacts.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L238-L254)

## particula.coupling.surface_emission._motion_schedule

*function*

```python
def _motion_schedule(knots, records, samples, starts, p, stop, patch, cd)
```

Yield the initial state, then mean excess and state at each knot.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L300-L322)

## particula.coupling.surface_emission._motion_step

*function*

```python
def _motion_step(left, right, low, high, drag, moving)
```

Return normalized release and end state, resting at stop equality.

Keep squared speeds and contact decisions exact for the supplied
binary data. Rounding a near miss to contact can alter all later
intervals. Only the integrated flux needs floating point roots.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L272-L297)

## particula.coupling.surface_emission._shear_quadratic

*function*

```python
def _shear_quadratic(u0, u1, threshold, cd, *, tiny=None)
```

Return excess shear coefficients and the crossing discriminant.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L179-L206)

## particula.coupling.surface_emission._to_crossing

*function*

```python
def _to_crossing(a, b, c, level, stop_sq)
```

Integrate from above a level to the first contact on unit time.

The squared speed is a t² + 2 b t + c, with b < 0. For the smaller
root r, use r = (c - level) / (-b + sqrt(discriminant)). Eliminate
a r² with the root equation to integrate without cancellation.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L257-L269)

## particula.coupling.surface_emission._wind_segments

*function*

```python
def _wind_segments(forcing, knots, wind, starts)
```

Use a common wind dtype and clock within each accepted frame.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/surface_emission.py#L340-L358)
