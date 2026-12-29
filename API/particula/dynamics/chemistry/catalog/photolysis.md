# particula.dynamics.chemistry.catalog.photolysis

*module*

Channel frequencies in inverse seconds on the native elapsed clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/photolysis.py#L1-L1)

## particula.dynamics.chemistry.catalog.photolysis._Photolysis

*class* · *dataclass*

```python
class _Photolysis
```

One branch-inclusive J history, separate from concentration targets.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/photolysis.py#L66-L110)

### particula.dynamics.chemistry.catalog.photolysis._Photolysis.linear

*attribute* · *instance attribute*

```python
linear: bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/photolysis.py#L72-L72)

### particula.dynamics.chemistry.catalog.photolysis._Photolysis.times

*attribute* · *instance attribute*

```python
times: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/photolysis.py#L70-L70)

### particula.dynamics.chemistry.catalog.photolysis._Photolysis.values

*attribute* · *instance attribute*

```python
values: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/photolysis.py#L71-L71)

### particula.dynamics.chemistry.catalog.photolysis._Photolysis.__deepcopy__

*method*

```python
def __deepcopy__(memo)
```

Share the frozen tuples across native cycle copies.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/photolysis.py#L74-L76)

### particula.dynamics.chemistry.catalog.photolysis._Photolysis.__init__

*method*

```python
def __init__(times: tuple[float, ...], values: tuple[float, ...], linear: bool) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/photolysis.py#L0-L0)

### particula.dynamics.chemistry.catalog.photolysis._Photolysis.from_binding

*method* · *classmethod*

```python
def from_binding(bound)
```

Compile from the immutable inputs used for CPU restart.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/photolysis.py#L78-L81)

### particula.dynamics.chemistry.catalog.photolysis._Photolysis.from_history

*method* · *classmethod*

```python
def from_history(history)
```

Compile a validated channel history for stage interpolation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/photolysis.py#L83-L91)

### particula.dynamics.chemistry.catalog.photolysis._Photolysis.segments

*method*

```python
def segments(start, stop)
```

Clip at knots before switching to local solver offsets in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/photolysis.py#L93-L110)

## particula.dynamics.chemistry.catalog.photolysis._checked_history

*function*

```python
def _checked_history(bound)
```

Rebuild the pinned channel and layout before caching any stage J.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/photolysis.py#L33-L63)

## particula.dynamics.chemistry.catalog.photolysis._frequency

*function*

```python
def _frequency(a, b, time, start, end)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/photolysis.py#L113-L117)

## particula.dynamics.chemistry.catalog.photolysis._read_photolysis

*function*

```python
def _read_photolysis(data, channel, duration)
```

Validate one complete series and detach its replayable source data.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/photolysis.py#L120-L156)
