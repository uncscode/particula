# particula.gpu.kernels._statistical_loss

*module*

Resident wet-flank survival, physical-member draws and sink inventories.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L1-L1)

## particula.gpu.kernels._statistical_loss._INVERSE_RESCALE

*attribute* · *module attribute*

```python
_INVERSE_RESCALE = wp.constant(wp.float64(2.0 ** -512))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L39-L39)

## particula.gpu.kernels._statistical_loss._LOG_RESCALE

*attribute* · *module attribute*

```python
_LOG_RESCALE = wp.constant(wp.float64(512 * log(2.0)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L38-L38)

## particula.gpu.kernels._statistical_loss._LOG_TWO

*attribute* · *module attribute*

```python
_LOG_TWO = wp.constant(wp.float64(0.6931471805599453))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L37-L37)

## particula.gpu.kernels._statistical_loss._MAX_EXACT

*attribute* · *module attribute*

```python
_MAX_EXACT = wp.constant(wp.float64(2 ** 53))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L41-L41)

## particula.gpu.kernels._statistical_loss._MAX_GAPS

*attribute* · *module attribute*

```python
_MAX_GAPS = wp.constant(MAX_BINOMIAL_GAPS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L40-L40)

## particula.gpu.kernels._statistical_loss.Chamber

*class*

```python
class Chamber
```

Validated dilution rate or chamber dimensions and electric field.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L44-L59)

### particula.gpu.kernels._statistical_loss.Chamber.charged

*attribute* · *instance attribute*

```python
charged: wp.int32
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L51-L51)

### particula.gpu.kernels._statistical_loss.Chamber.coefficient

*attribute* · *instance attribute*

```python
coefficient: wp.float64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L52-L52)

### particula.gpu.kernels._statistical_loss.Chamber.eddy

*attribute* · *instance attribute*

```python
eddy: wp.float64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L53-L53)

### particula.gpu.kernels._statistical_loss.Chamber.field

*attribute* · *instance attribute*

```python
field: wp.float64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L58-L58)

### particula.gpu.kernels._statistical_loss.Chamber.height

*attribute* · *instance attribute*

```python
height: wp.float64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L57-L57)

### particula.gpu.kernels._statistical_loss.Chamber.kind

*attribute* · *instance attribute*

```python
kind: wp.int32
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L48-L50)

### particula.gpu.kernels._statistical_loss.Chamber.length

*attribute* · *instance attribute*

```python
length: wp.float64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L55-L55)

### particula.gpu.kernels._statistical_loss.Chamber.radius

*attribute* · *instance attribute*

```python
radius: wp.float64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L54-L54)

### particula.gpu.kernels._statistical_loss.Chamber.scale

*attribute* · *instance attribute*

```python
scale: wp.float64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L59-L59)

### particula.gpu.kernels._statistical_loss.Chamber.width

*attribute* · *instance attribute*

```python
width: wp.float64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L56-L56)

## particula.gpu.kernels._statistical_loss._attenuate

*function*

```python
def _attenuate(value: wp.float64, depth: wp.float64)
```

Return the remaining quantity at the fp64 limit of survival.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L251-L262)

## particula.gpu.kernels._statistical_loss._sample_survival

*function*

```python
def _sample_survival(count: wp.float64, depth: wp.float64, key: wp.uint64, start: wp.uint64)
```

Sample the independent geometric gaps between rare outcomes.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L215-L248)

## particula.gpu.kernels._statistical_loss._wall_rate

*function*

```python
def _wall_rate(chamber: Chamber, temperature: wp.float64, pressure: wp.float64, radius: wp.float64, density: wp.float64, charge: wp.float64)
```

Return the native wet-member wall coefficient (s⁻¹) for one chamber.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L62-L127)

## particula.gpu.kernels._statistical_loss.apply_survival

*function*

```python
def apply_survival(count: wp.array2d(dtype=wp.float64), depth: wp.array2d(dtype=wp.float64), key: wp.array(dtype=wp.uint64), start: wp.array2d(dtype=wp.uint64), stochastic: wp.int32, status: wp.array(dtype=wp.int32), survivors: wp.array2d(dtype=wp.float64))
```

Advance cohort multiplicity and retain per-member material.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L265-L288)

## particula.gpu.kernels._statistical_loss.gas_survival

*function*

```python
def gas_survival(gas: wp.array2d(dtype=wp.float64), volume: wp.array(dtype=wp.float64), depth: wp.float64, remaining: wp.array2d(dtype=wp.float64), sink: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Dilute resident gas and report removed gas mass (kg).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L327-L350)

## particula.gpu.kernels._statistical_loss.integrated_loss

*function*

```python
def integrated_loss(chamber: Chamber, temperature: wp.array(dtype=wp.float64), pressure: wp.array(dtype=wp.float64), radius: wp.array2d(dtype=wp.float64), density: wp.array2d(dtype=wp.float64), charge: wp.array2d(dtype=wp.int64), count: wp.array2d(dtype=wp.float64), duration: wp.float64, depth: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Evaluate integrated loss for each live flank.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L130-L167)

## particula.gpu.kernels._statistical_loss.reduce_sink

*function*

```python
def reduce_sink(count: wp.array2d(dtype=wp.float64), survivors: wp.array2d(dtype=wp.float64), mass: wp.array3d(dtype=wp.float64), charge: wp.array2d(dtype=wp.int64), sink: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Sum the lost members, dry/wet materials and elementary charges.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L291-L324)

## particula.gpu.kernels._statistical_loss.reserve_tickets

*function*

```python
def reserve_tickets(count: wp.array2d(dtype=wp.float64), depth: wp.array2d(dtype=wp.float64), counter: wp.array(dtype=wp.uint64), start: wp.array2d(dtype=wp.uint64), status: wp.array(dtype=wp.int32))
```

Reserve nonoverlapping per-cohort ticket ranges in stable slot order.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss.py#L170-L212)
