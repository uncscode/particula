# particula.dynamics._settling

*module*

Shared CPU process controls for settling at volume-equivalent radii.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L1-L1)

## particula.dynamics._settling.SettlingBuilder

*class*

```python
class SettlingBuilder(BuilderABC)
```

Bases: `particula.abc_builder.BuilderABC`

Accept an optional drag ratio alongside required process settings.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L58-L81)

### particula.dynamics._settling.SettlingBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L61-L61)

### particula.dynamics._settling.SettlingBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics._settling.SettlingBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Allow the optional dimensionless setting alongside required keys.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L68-L72)

### particula.dynamics._settling.SettlingBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict) -> Self
```

Load the dimensionless shape factor and required settings.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L74-L81)

### particula.dynamics._settling.SettlingBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L63-L66)

### particula.dynamics._settling.SettlingBuilder.__init__

*method*

```python
def __init__(required_parameters: Optional[list[str]] = None) -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Initialize builder with required parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L49-L51)

### particula.dynamics._settling.SettlingBuilder.build

*method* · *abstract*

```python
def build() -> Any
```

Inherited from: `particula.abc_builder.BuilderABC`

Build and return the strategy object with the set parameters.

**Returns**

- `Any` (`Any`) — The built strategy object.

**Examples**

```py
builder = Builder()
strategy = builder.build()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L153-L165)

### particula.dynamics._settling.SettlingBuilder.pre_build_check

*method*

```python
def pre_build_check() -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Check if all required attribute parameters are set before building.

**Raises**

- `ValueError` — If any required parameter is missing.

**Examples**

```py
builder = Builder()
builder.pre_build_check()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L132-L151)

## particula.dynamics._settling.SettlingShape

*class*

```python
class SettlingShape
```

Own a fixed drag ratio for each size bin, or one for all particles.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L15-L55)

### particula.dynamics._settling.SettlingShape.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L18-L18)

### particula.dynamics._settling.SettlingShape.shape_factor

*property* · *writable*

```python
shape_factor: ShapeFactor
```

Return the dimensionless settling drag multiplier.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L28-L31)

### particula.dynamics._settling.SettlingShape._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L45-L55)

### particula.dynamics._settling.SettlingShape._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)
