# particula.dynamics.ions.mobility_attachment

*module*

Coulomb transport approximation with independently specified ion mobility.

Low-field, constant collision-cross-section scaling gives Z proportional to
sqrt(T)/P (Mason--Schamp with ideal-gas number density). This is not LF2013:
image forces, hydration and three-body trapping are omitted. The transition
fit uses Gopalakrishnan and Hogan (2011), Eq. (14),
https://doi.org/10.1080/02786826.2011.601775, with the Coulomb limits and
scaling in their 2012 paper, https://doi.org/10.1103/PhysRevE.85.026410.
Stow et al., Eq. (1), https://doi.org/10.1021/acs.analchem.7b01729,
gives the low-field relation used to scale the supplied mobility.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/mobility_attachment.py#L1-L1)

## particula.dynamics.ions.mobility_attachment._NATIVE_LAWS

*attribute* · *module attribute*

```python
_NATIVE_LAWS = _laws()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/mobility_attachment.py#L52-L52)

## particula.dynamics.ions.mobility_attachment._TRANSPORT

*attribute* · *module attribute*

```python
_TRANSPORT = _AIR_VISCOSITY | {'ion.attachment.mobility.numpy', 'gas.mean_free_path', 'gas.mean_free_path.air_molar_mass', 'particle.transport.knudsen', 'particle.transport.slip.numpy', 'particle.transport.friction', 'particle.coulomb.continuum', 'particle.coulomb.diffusive_knudsen', 'coagulation.charged.hard_sphere', 'coagulation.charged.dimensional'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/mobility_attachment.py#L53-L64)

## particula.dynamics.ions.mobility_attachment._evaluate

*function*

```python
def _evaluate(*inputs)
```

Isolate intermediate slip and discarded transport from observation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/mobility_attachment.py#L158-L215)

## particula.dynamics.ions.mobility_attachment._laws

*function*

```python
def _laws()
```

Identify the dynamic dependencies of the native approximation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/mobility_attachment.py#L40-L49)

## particula.dynamics.ions.mobility_attachment._native

*function*

```python
def _native(inputs)
```

Withhold method claims for overloaded or replaced transport laws.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/mobility_attachment.py#L133-L155)

## particula.dynamics.ions.mobility_attachment._safe_pair

*function*

```python
def _safe_pair(left, right, *, product=False)
```

Bound integer sums and products before floating-point promotion.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/mobility_attachment.py#L123-L130)

## particula.dynamics.ions.mobility_attachment.get_ion_attachment_coefficient_via_mobility

*function*

```python
def get_ion_attachment_coefficient_via_mobility(radius, mass, charge, temperature, pressure, ion_mass, ion_mobility, ion_sign, ion_radius=2.5e-10)
```

Return broadcast ion-aerosol attachment coefficients [m^3/s].

**Parameters**

- `radius` — Aerosol volume-equivalent radius [m].
- `mass` — Aerosol total mass [kg].
- `charge` — Integer aerosol charge [elementary charges].
- `temperature` — Gas temperature [K].
- `pressure` — Air pressure [Pa].
- `ion_mass` — Singly charged ion mass [kg].
- `ion_mobility` — Mobility at 298.15 K, 101325 Pa [m^2/(V s)].
- `ion_sign` — +1 or -1.
- `ion_radius` (default: `2.5e-10`) — Ion contact radius [m], independent of mobility.

Coulomb potential ratios are clipped to [-200, 200], and kinetic
enhancement below 1e-80 is treated as zero, matching device guards.

**Returns**

- Broadcast nonnegative attachment coefficient array [m^3/s].

**Raises**

- `ValueError` — For invalid inputs or unrepresentable rates.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/mobility_attachment.py#L67-L120)

## particula.dynamics.ions.mobility_attachment.mobility_attachment

*function*

```python
def mobility_attachment(radius, mass, charge, temperature, pressure, ion_mass, ion_mobility, ion_sign, ion_radius=2.5e-10)
```

Deprecated alias for the mobility-based attachment coefficient.

Use ``get_ion_attachment_coefficient_via_mobility``.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/mobility_attachment.py#L218-L249)
