# particula.gpu.kernels._forced_air

*module*

Carrier feedback and shared donor checks for forced parcel stages.

Each thread reduces one box in ascending packed class ID order. Counts
weight kg per particle into kg per box before division by dry air mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_air.py#L1-L1)

## particula.gpu.kernels._forced_air.ERRORS

*attribute* · *module attribute*

```python
ERRORS = {-1: 'gross demand exceeds starting vapor', -2: 'unresolved donor depletion', -3: 'invalid per-particle water inventory', -4: 'unsupported wet radius or unresolved film', -5: 'invalid vapor or temperature after exchange', -6: 'nonphysical air state', -7: 'invalid RK23 error norm', -8: 'nonfinite Warp growth or water proposal'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_air.py#L34-L43)

## particula.gpu.kernels._forced_air._MAX_RADIUS

*attribute* · *module attribute*

```python
_MAX_RADIUS = wp.constant(F(3e-05))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_air.py#L18-L18)

## particula.gpu.kernels._forced_air._MAX_TEMP

*attribute* · *module attribute*

```python
_MAX_TEMP = wp.constant(F(308.15))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_air.py#L20-L20)

## particula.gpu.kernels._forced_air._MIN_TEMP

*attribute* · *module attribute*

```python
_MIN_TEMP = wp.constant(F(273.15))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_air.py#L19-L19)

## particula.gpu.kernels._forced_air._WATER

*attribute* · *module attribute*

```python
_WATER = wp.constant(F(WATER_FACTOR))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_air.py#L17-L17)

## particula.gpu.kernels._forced_air._accumulate

*function*

```python
def _accumulate(total: F, correction: F, term: F)
```

Add one signed class contribution with Neumaier compensation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_air.py#L23-L31)

## particula.gpu.kernels._forced_air._scaled

*function*

```python
def _scaled(error: F, before: F, after: F, rtol: F, atol: F)
```

Prevent a nonfinite component disappearing in a maximum.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_air.py#L208-L220)

## particula.gpu.kernels._forced_air.air

*function*

```python
def air(offsets: IntVector, counts: FloatVector, dry_r3: FloatVector, initial: FloatVector, start: FloatVector, water: FloatVector, mass: FloatVector, density: FloatVector, t_blank: FloatVector, q_blank: FloatVector, q_start: FloatVector, rd: F, rv: F, cp: F, temp: FloatVector, q: FloatVector, pressure: FloatVector, rh: FloatVector, wet: FloatVector, class_temp: FloatVector, class_pressure: FloatVector, class_rh: FloatVector, status: FloatVector)
```

Construct trial radii (m) and air (K, kg/kg dry, Pa, RH) per box.

Compare gross demand to step-start vapor without credit for release.
Apply net exchange since the interval start to the current blank.
Negative status invalidates all outputs for the batch.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_air.py#L93-L205)

## particula.gpu.kernels._forced_air.check_growth

*function*

```python
def check_growth(offsets: IntVector, counts: FloatVector, mass: FloatVector, saturation: FloatVector, diffusion: FloatVector, conductivity: FloatVector, activity: FloatVector, kelvin: FloatVector, equilibrium: FloatVector, resistance: FloatVector, dr2: FloatVector, rate: FloatVector, updated: FloatVector, status: FloatVector)
```

Reject an invalid stage before recording it or using its rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_air.py#L46-L90)

## particula.gpu.kernels._forced_air.error_norm

*function*

```python
def error_norm(offsets: IntVector, counts: FloatVector, mass: FloatVector, start: FloatVector, candidate: FloatVector, q_start: FloatVector, q_end: FloatVector, temp_start: FloatVector, temp_end: FloatVector, defect: FloatVector, cp: F, rtol: F, atol_water: F, atol_q: F, atol_temperature: F, status: FloatVector)
```

Scale one signed RK23 defect in kg/particle, kg/kg dry and K.

Return the maximum over all components in each box or a negative
status for a nonfinite estimate.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_air.py#L223-L265)
