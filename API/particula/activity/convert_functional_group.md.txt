# particula.activity.convert_functional_group

*module*

OH equivalent for the oxygen to carbon ratio and molar mass ratio.

Gorkowski, K., Preston, T. C., &#38; Zuend, A. (2019).
Relative-humidity-dependent organic aerosol thermodynamics
Via an efficient reduced-complexity model.
Atmospheric Chemistry and Physics
https://doi.org/10.5194/acp-19-13383-2019

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/convert_functional_group.py#L1-L1)

## particula.activity.convert_functional_group.FloatArray

*attribute* · *module attribute*

```python
FloatArray = Union[float, NDArray[np.float64]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/convert_functional_group.py#L19-L19)

## particula.activity.convert_functional_group.SUPPORTED_FUNCTIONAL_GROUPS

*attribute* · *module attribute*

```python
SUPPORTED_FUNCTIONAL_GROUPS = (None, *tuple(_FUNCTIONAL_GROUP_ADJUSTMENTS.keys()))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/convert_functional_group.py#L28-L31)

## particula.activity.convert_functional_group._FUNCTIONAL_GROUP_ADJUSTMENTS

*attribute* · *module attribute*

```python
_FUNCTIONAL_GROUP_ADJUSTMENTS = {'alcohol': (1.0, 16.0), 'ether': (1.0, 16.0), 'carboxylic_acid': (2.0, 45.0)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/convert_functional_group.py#L21-L25)

## particula.activity.convert_functional_group.convert_to_oh_equivalent

*attribute* · *module attribute*

```python
convert_to_oh_equivalent = _deprecated_alias('convert_to_oh_equivalent', get_bat_hydroxyl_equivalent_descriptors)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/convert_functional_group.py#L107-L109)

## particula.activity.convert_functional_group._normalize_functional_group

*function*

```python
def _normalize_functional_group(functional_group: Optional[Union[str, Sequence[str]]]) -> Optional[str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/convert_functional_group.py#L34-L50)

## particula.activity.convert_functional_group.get_bat_hydroxyl_equivalent_descriptors

*function*

```python
def get_bat_hydroxyl_equivalent_descriptors(oxygen2carbon: FloatArray, molar_mass_ratio: FloatArray, functional_group: Optional[Union[str, Sequence[str]]] = None) -> Tuple[FloatArray, FloatArray]
```

Convert oxygen and molar mass ratios for BAT functional groups.

**Parameters**

- `oxygen2carbon` (`FloatArray`) — The oxygen to carbon ratio.
- `molar_mass_ratio` (`FloatArray`) — The molar mass ratio of water to organic matter.
- `functional_group` (`Optional[Union[str, Sequence[str]]]`) (default: `None`) — Optional functional group requiring adjustments. Supported values are ``None``, ``"alcohol"``, ``"ether"``, and ``"carboxylic_acid"``.

**Returns**

- (`FloatArray`) — Tuple containing the converted oxygen2carbon and molar_mass_ratio.
- (`FloatArray`) — Scalar inputs return scalars, array inputs return ``np.ndarray``.

**Raises**

- `ValueError` — If ``functional_group`` is not one of the supported values.

**Examples**

```pycon
>>> from particula.activity.convert_functional_group import (
...     get_bat_hydroxyl_equivalent_descriptors,
... )
>>> get_bat_hydroxyl_equivalent_descriptors(
...     oxygen2carbon=0.3,
...     molar_mass_ratio=0.1,
...     functional_group="carboxylic_acid",
... )
(2.3, 45.1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/convert_functional_group.py#L53-L103)
