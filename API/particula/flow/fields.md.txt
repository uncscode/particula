# particula.flow.fields

*module*

Sample uniform and vertically stratified atmospheric fields in SI units.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L1-L1)

## particula.flow.fields.SoundingAir

*class* · *dataclass*

```python
class SoundingAir
```

Steady horizontally uniform measured or synthetic vertical profile.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L57-L69)

### particula.flow.fields.SoundingAir.sounding

*attribute* · *instance attribute*

```python
sounding: Sounding
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L61-L61)

### particula.flow.fields.SoundingAir.__init__

*method*

```python
def __init__(sounding: Sounding) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L0-L0)

### particula.flow.fields.SoundingAir.sample

*method*

```python
def sample(xyz, time, *, device='cpu')
```

Interpolate wind and thermodynamics against geometric height.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L63-L69)

## particula.flow.fields.UniformAir

*class* · *dataclass*

```python
class UniformAir
```

Uniform velocity (m/s), T (K), p (Pa) and dry-air vapor ratio.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L22-L54)

### particula.flow.fields.UniformAir.pressure

*attribute* · *instance attribute*

```python
pressure: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L28-L28)

### particula.flow.fields.UniformAir.temperature

*attribute* · *instance attribute*

```python
temperature: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L27-L27)

### particula.flow.fields.UniformAir.vapor

*attribute* · *instance attribute*

```python
vapor: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L29-L29)

### particula.flow.fields.UniformAir.velocity

*attribute* · *instance attribute*

```python
velocity: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L26-L26)

### particula.flow.fields.UniformAir.__init__

*method*

```python
def __init__(velocity: tuple, temperature: float, pressure: float, vapor: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L0-L0)

### particula.flow.fields.UniformAir.__post_init__

*method*

```python
def __post_init__()
```

Check velocity and positive thermodynamic inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L31-L44)

### particula.flow.fields.UniformAir.sample

*method*

```python
def sample(xyz, time, *, device='cpu')
```

Broadcast uniform air to each world point.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L46-L54)

## particula.flow.fields._points

*function*

```python
def _points(xyz, time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L10-L19)

## particula.flow.fields._profile

*function*

```python
def _profile(sounding, z, eta, jac, gradient, device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L72-L97)
