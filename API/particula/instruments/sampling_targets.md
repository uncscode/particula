# particula.instruments.sampling_targets

*module*

Historical size-selective sampling targets for inert particles.

Hinds, Aerosol Technology, 2nd ed. (1999), pp. 246, 250–251 and 254,
Eqs. 11.7, 11.10–11 and 11.15–16, Table 11.5. These nominal ambient
fractions assume wind speeds below 4 m/s. They do not predict personal
deposition or instrument performance or establish regulatory compliance.

All input precisions share the inclusive float64 endpoint 100e-6 m so
promoting a valid float64 diameter to a wider type preserves its validity.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_targets.py#L1-L1)

## particula.instruments.sampling_targets._has_masked_diameter

*function*

```python
def _has_masked_diameter(value: ArrayLike) -> bool
```

Check masks before NumPy can discard them in a nested sequence.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_targets.py#L19-L25)

## particula.instruments.sampling_targets._sampling_fraction

*function*

```python
def _sampling_fraction(aerodynamic_diameter: ArrayLike, *, offset: float | None = None) -> float | NDArray[np.float64]
```

Apply inhalability once, with an optional conditional normal tail.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_targets.py#L28-L51)

## particula.instruments.sampling_targets.get_inhalable_fraction

*function*

```python
def get_inhalable_fraction(aerodynamic_diameter: ArrayLike) -> float | NDArray[np.float64]
```

Return the nominal ambient fraction entering the nose or mouth.

Hinds (1999), Eq. 11.7, for inert particles in winds below 4 m/s.

**Parameters**

- `aerodynamic_diameter` (`ArrayLike`) — Positive finite aerodynamic diameter in metres through 100 µm, scalar or array of any shape.

**Returns**

- (`float | NDArray[np.float64]`) — Dimensionless inhalable target as a float or same-shape array.

**Raises**

- `ValueError` — A diameter is masked, nonreal or outside the stated range.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_targets.py#L54-L71)

## particula.instruments.sampling_targets.get_respirable_fraction

*function*

```python
def get_respirable_fraction(aerodynamic_diameter: ArrayLike) -> float | NDArray[np.float64]
```

Return the nominal ambient fraction reaching the alveolar region.

Hinds (1999), Eqs. 11.10–11, for inert particles in winds below 4 m/s.
This target already includes inhalability.

**Parameters**

- `aerodynamic_diameter` (`ArrayLike`) — Positive finite aerodynamic diameter in metres through 100 µm, scalar or array of any shape.

**Returns**

- (`float | NDArray[np.float64]`) — Dimensionless respirable target as a float or same-shape array.

**Raises**

- `ValueError` — A diameter is masked, nonreal or outside the stated range.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_targets.py#L95-L113)

## particula.instruments.sampling_targets.get_thoracic_fraction

*function*

```python
def get_thoracic_fraction(aerodynamic_diameter: ArrayLike) -> float | NDArray[np.float64]
```

Return the nominal ambient fraction passing beyond the larynx.

Hinds (1999), Eqs. 11.15–16, for inert particles in winds below 4 m/s.
This target already includes inhalability.

**Parameters**

- `aerodynamic_diameter` (`ArrayLike`) — Positive finite aerodynamic diameter in metres through 100 µm, scalar or array of any shape.

**Returns**

- (`float | NDArray[np.float64]`) — Dimensionless thoracic target as a float or same-shape array.

**Raises**

- `ValueError` — A diameter is masked, nonreal or outside the stated range.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/sampling_targets.py#L74-L92)
