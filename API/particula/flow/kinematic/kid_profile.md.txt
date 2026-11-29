# particula.flow.kinematic.kid_profile

*module*

KiD-A model atmospheres from revision dcaf19a5.

The pinned Fortran sets a smoothed reference density for mass transport.
The tabulated values are the full-level diagnosed model fields. Generation
and the source revision are documented in studies/kinematic-clouds/.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_profile.py#L1-L1)

## particula.flow.kinematic.kid_profile.KidProfile

*class* · *dataclass*

```python
class KidProfile
```

Interpolate the source temperature, pressure, vapor and density.

Heights are metres. Linear interpolation continues to the physical
boundaries across the source's staggered half-cell or ghost layer.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_profile.py#L15-L82)

### particula.flow.kinematic.kid_profile.KidProfile.case

*attribute* · *instance attribute*

```python
case: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_profile.py#L23-L23)

### particula.flow.kinematic.kid_profile.KidProfile.table

*property* · *cached*

```python
table
```

Return immutable z, T, p, dry-basis vapor, and density columns.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_profile.py#L26-L36)

### particula.flow.kinematic.kid_profile.KidProfile.__init__

*method*

```python
def __init__(case: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_profile.py#L0-L0)

### particula.flow.kinematic.kid_profile.KidProfile._segment

*method*

```python
def _segment(z)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_profile.py#L38-L47)

### particula.flow.kinematic.kid_profile.KidProfile._value

*method*

```python
def _value(z, column)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_profile.py#L49-L54)

### particula.flow.kinematic.kid_profile.KidProfile.column_mass

*method*

```python
def column_mass(bottom, top)
```

Integrate layer reference air mass per area (kg/m²) exactly.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_profile.py#L70-L82)

### particula.flow.kinematic.kid_profile.KidProfile.density

*method*

```python
def density(z)
```

Return the source reference air density in kg/m³.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_profile.py#L60-L62)

### particula.flow.kinematic.kid_profile.KidProfile.density_gradient

*method*

```python
def density_gradient(z)
```

Return the local vertical derivative of density, in kg/m⁴.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_profile.py#L64-L68)

### particula.flow.kinematic.kid_profile.KidProfile.sample

*method*

```python
def sample(z)
```

Return T (K), p (Pa) and vapor (kg/kg dry air) at height z (m).

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_profile.py#L56-L58)
