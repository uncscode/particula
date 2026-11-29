# particula.flow.profiles

*module*

Hydrostatic air in the VOCALS kinematic cloud benchmark.

Constants reproduce libcloudph++ revision 37967bce, including its molar
masses. See Arabas et al. (2015), https://doi.org/10.5194/gmd-8-1677-2015.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L1-L1)

## particula.flow.profiles._CP_D

*attribute* · *module attribute*

```python
_CP_D = 1005.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L14-L14)

## particula.flow.profiles._G

*attribute* · *module attribute*

```python
_G = 9.81
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L15-L15)

## particula.flow.profiles._P_REF

*attribute* · *module attribute*

```python
_P_REF = 100000.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L16-L16)

## particula.flow.profiles._RD

*attribute* · *module attribute*

```python
_RD = 8.3144621 / 0.02897
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L12-L12)

## particula.flow.profiles._RV

*attribute* · *module attribute*

```python
_RV = 8.3144621 / 0.018
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L13-L13)

## particula.flow.profiles.VocalsProfile

*class* · *dataclass*

```python
class VocalsProfile
```

Hydrostatic atmosphere at constant standard potential temperature.

**Attributes**

- `potential_temperature` (`float`) — Standard potential temperature (K).
- `surface_pressure` (`float`) — Total pressure at z=0 (Pa).
- `vapor_mixing_ratio` (`float`) — Water vapor mass per kg dry air (kg/kg).

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L19-L105)

### particula.flow.profiles.VocalsProfile.potential_temperature

*attribute* · *class attribute* · *instance attribute*

```python
potential_temperature: float = 289.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L29-L29)

### particula.flow.profiles.VocalsProfile.surface_pressure

*attribute* · *class attribute* · *instance attribute*

```python
surface_pressure: float = 101500.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L30-L30)

### particula.flow.profiles.VocalsProfile.vapor_mixing_ratio

*attribute* · *class attribute* · *instance attribute*

```python
vapor_mixing_ratio: float = 0.0075
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L31-L31)

### particula.flow.profiles.VocalsProfile._lapse

*property*

```python
_lapse
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L55-L58)

### particula.flow.profiles.VocalsProfile._surface_temperature

*property*

```python
_surface_temperature
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L49-L52)

### particula.flow.profiles.VocalsProfile.__init__

*method*

```python
def __init__(potential_temperature: float = 289.0, surface_pressure: float = 101500.0, vapor_mixing_ratio: float = 0.0075) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L0-L0)

### particula.flow.profiles.VocalsProfile.__post_init__

*method*

```python
def __post_init__()
```

Validate reference temperature, pressure, and vapor mixing ratio.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L33-L46)

### particula.flow.profiles.VocalsProfile._temperature

*method*

```python
def _temperature(z)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L60-L65)

### particula.flow.profiles.VocalsProfile.column_mass

*method*

```python
def column_mass(bottom, top)
```

Return integrated dry-air mass per area (kg/m²) between heights (m).

Bottom and top broadcast to the result shape. Hydrostatic pressure
difference gives the total air mass, divided by one plus vapor mixing
ratio to recover dry mass. Coincident bounds have zero mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L88-L105)

### particula.flow.profiles.VocalsProfile.density

*method*

```python
def density(z)
```

Return reference dry-air density (kg/m³) at heights z (m).

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L83-L86)

### particula.flow.profiles.VocalsProfile.sample

*method*

```python
def sample(z)
```

Return T (K), total p (Pa), and vapor (kg/kg dry air) at z (m).

Outputs have the shape of the supplied geometric height. Heights
must be finite and give positive absolute temperature.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/profiles.py#L67-L81)
