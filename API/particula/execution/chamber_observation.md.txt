# particula.execution.chamber_observation

*module*

Named differentiable measurements of a deterministic seeded chamber.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L1-L1)

## particula.execution.chamber_observation.ChamberResponse

*class* · *dataclass*

```python
class ChamberResponse
```

One external Warp kernel and the channels it predicts.

Launch dimension is the number of channels. The kernel takes the
declared fields in order, bound species indices, the response calibration
vector, and a writable output vector. All real arrays are float64. In the
state matrix row zero holds gas and subsequent rows hold suspended cohorts.
The first species columns contain mol/m³ air (already population weighted).
Geometry columns are suspended volume fraction, number/m³, diameter (m)
and total suspended mol/m³. Kernels must only write their output vector.
An explicitly absent species binds to -1 and must be handled by the kernel.
Calibration bounds are inclusive. Fitting requires differentiable=True and
an actual Warp adjoint throughout the kernel's parameter-dependent path.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L18-L51)

### particula.execution.chamber_observation.ChamberResponse.absent

*attribute* · *class attribute* · *instance attribute*

```python
absent: tuple[str, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L38-L38)

### particula.execution.chamber_observation.ChamberResponse.calibration_bounds

*attribute* · *class attribute* · *instance attribute*

```python
calibration_bounds: tuple[tuple[float, float], ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L37-L37)

### particula.execution.chamber_observation.ChamberResponse.channels

*attribute* · *instance attribute*

```python
channels: tuple[tuple[str, str], ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L34-L34)

### particula.execution.chamber_observation.ChamberResponse.differentiable

*attribute* · *class attribute* · *instance attribute*

```python
differentiable: bool = True
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L39-L39)

### particula.execution.chamber_observation.ChamberResponse.fields

*attribute* · *class attribute* · *instance attribute*

```python
fields: tuple[str, ...] = ('state', 'geometry')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L40-L40)

### particula.execution.chamber_observation.ChamberResponse.kernel

*attribute* · *instance attribute*

```python
kernel: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L36-L36)

### particula.execution.chamber_observation.ChamberResponse.species

*attribute* · *instance attribute*

```python
species: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L35-L35)

### particula.execution.chamber_observation.ChamberResponse.__init__

*method*

```python
def __init__(channels: tuple[tuple[str, str], ...], species: tuple[str, ...], kernel: Any, calibration_bounds: tuple[tuple[float, float], ...] = (), absent: tuple[str, ...] = (), differentiable: bool = True, fields: tuple[str, ...] = ('state', 'geometry')) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L0-L0)

### particula.execution.chamber_observation.ChamberResponse.__post_init__

*method*

```python
def __post_init__()
```

Validate the chamber fields expected by the external kernel.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L42-L51)

## particula.execution.chamber_observation.GasPurge

*class* · *dataclass*

```python
class GasPurge
```

First-order gas-only removal in [start_s, stop_s), in inverse seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L54-L77)

### particula.execution.chamber_observation.GasPurge.rate_s

*attribute* · *instance attribute*

```python
rate_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L60-L60)

### particula.execution.chamber_observation.GasPurge.start_s

*attribute* · *instance attribute*

```python
start_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L58-L58)

### particula.execution.chamber_observation.GasPurge.stop_s

*attribute* · *instance attribute*

```python
stop_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L59-L59)

### particula.execution.chamber_observation.GasPurge.__init__

*method*

```python
def __init__(start_s: float, stop_s: float, rate_s: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L0-L0)

### particula.execution.chamber_observation.GasPurge.__post_init__

*method*

```python
def __post_init__()
```

Check the finite physical forcing interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L62-L73)

### particula.execution.chamber_observation.GasPurge.rate_at

*method*

```python
def rate_at(time)
```

Return the gas loss coefficient after an exact grid boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L75-L77)

## particula.execution.chamber_observation.bind_species

*function*

```python
def bind_species(response, names)
```

Resolve declared species once, including explicit structural zeros.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L98-L109)

## particula.execution.chamber_observation.channel_layout

*function*

```python
def channel_layout(chamber, responses)
```

Return default and external channel names and units.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L80-L95)

## particula.execution.chamber_observation.copy_channel

*function*

```python
def copy_channel(source: FloatVector, offset: int, out: FloatVector)
```

Write response channels into their contiguous segment.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L187-L191)

## particula.execution.chamber_observation.exposure_add

*function*

```python
def exposure_add(signal: FloatVector, samples: IntVector, channels: IntVector, source_indices: IntVector, weights: FloatVector, prediction: FloatMatrix)
```

Accumulate trapezoidal contributions in the measured channel order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L194-L210)

## particula.execution.chamber_observation.extract_values

*function*

```python
def extract_values(source: FloatVector, offset: int, result: FloatVector)
```

Read this response’s contiguous calibration parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L236-L240)

## particula.execution.chamber_observation.gaussian_loss

*function*

```python
def gaussian_loss(residual: FloatMatrix, loss: FloatVector)
```

Accumulate squared whitened residuals on device.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L228-L233)

## particula.execution.chamber_observation.sample_grid

*function*

```python
def sample_grid(times, starts, channels, max_step, purge)
```

Build exact boundaries and piecewise-linear exposure weights.

The returned sparse rows hold (sample, channel, weight) indices. A finite
exposure uses composite trapezoids over every accepted midpoint step.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L122-L163)

## particula.execution.chamber_observation.selected_channels

*function*

```python
def selected_channels(layout, channels)
```

Resolve requested (name, unit) pairs in measurement covariance order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L112-L119)

## particula.execution.chamber_observation.whiten_residual

*function*

```python
def whiten_residual(prediction: FloatMatrix, observed: FloatMatrix, whiten: FloatTensor, output: FloatMatrix)
```

Apply masked inverse Cholesky factors to predicted residuals.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L213-L225)

## particula.execution.chamber_observation.whitening

*function*

```python
def whitening(series, channels)
```

Pad inverse Cholesky rows with zeros for absent observations.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_observation.py#L166-L184)
