# particula.particles._statistical.rate_interpolation

*module*

Select local interpolation points for single-vapor condensation proposals.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/rate_interpolation.py#L1-L1)

## particula.particles._statistical.rate_interpolation.RateInterpolation

*class* · *dataclass*

```python
class RateInterpolation
```

Exact node indices and a pair of weighted anchors for every live node.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/rate_interpolation.py#L8-L15)

### particula.particles._statistical.rate_interpolation.RateInterpolation.anchors

*attribute* · *instance attribute*

```python
anchors: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/rate_interpolation.py#L12-L12)

### particula.particles._statistical.rate_interpolation.RateInterpolation.left

*attribute* · *instance attribute*

```python
left: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/rate_interpolation.py#L13-L13)

### particula.particles._statistical.rate_interpolation.RateInterpolation.right

*attribute* · *instance attribute*

```python
right: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/rate_interpolation.py#L14-L14)

### particula.particles._statistical.rate_interpolation.RateInterpolation.weight

*attribute* · *instance attribute*

```python
weight: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/rate_interpolation.py#L15-L15)

### particula.particles._statistical.rate_interpolation.RateInterpolation.__init__

*method*

```python
def __init__(anchors: np.ndarray, left: np.ndarray, right: np.ndarray, weight: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/rate_interpolation.py#L0-L0)

## particula.particles._statistical.rate_interpolation.get_rate_interpolation

*function*

```python
def get_rate_interpolation(mass, group, volatile)
```

Select short, nearly linear chords in wet mass and composition.

**Parameters**

- `mass` — Positive live-node material masses (kg/member) in packet order.
- `group` — Source subgroup for each node, contiguous or interleaved.
- `volatile` — The single mapped material column in the same order.

**Returns**

- Node indices and fixed interpolation weights. Pure-volatile nodes
- remain exact because an evaporation front can retire their counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/rate_interpolation.py#L18-L78)
