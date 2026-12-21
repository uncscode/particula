# particula.dynamics.chemistry.catalog.e3sm

*module*

Forward peroxynitric acid formation in E3SM v3.0.0 EAM only.

The pp_chemuci_linozv3_mam5_vbs generator assigns HO2NO2f to reaction 54.
See mo_setrxt.F90:128-148, mozart/mo_jpl.F90:33-37 and mo_adjrxt.F90:50,97
under https://github.com/E3SM-Project/E3SM/tree/v3.0.0/components/eam/src/chemistry
and share/util/shr_const_mod.F90:24 in the same release.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L1-L1)

## particula.dynamics.chemistry.catalog.e3sm.HO2NO2_LOCK

*attribute* · *module attribute*

```python
HO2NO2_LOCK = 'e097f03f93196d936398117971fc6a1a55b33a49995c925fb1afc507cfbbed22'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L16-L16)

## particula.dynamics.chemistry.catalog.e3sm._HOST_BOLTZMANN

*attribute* · *module attribute*

```python
_HOST_BOLTZMANN = 1.38065e-23
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L18-L18)

## particula.dynamics.chemistry.catalog.e3sm._Scalar

*attribute* · *module attribute*

```python
_Scalar = float | np.floating | np.integer
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L42-L42)

## particula.dynamics.chemistry.catalog.e3sm.HO2NO2Rate

*class* · *dataclass*

```python
class HO2NO2Rate
```

Low limit (cm⁶ molecule⁻² s⁻¹) and effective bimolecular rate.

The high limit and effective coefficient use cm³ molecule⁻¹ s⁻¹.
Reduced pressure and broadening are dimensionless.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L21-L39)

### particula.dynamics.chemistry.catalog.e3sm.HO2NO2Rate.air_molecules_cm3

*attribute* · *instance attribute*

```python
air_molecules_cm3: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L29-L29)

### particula.dynamics.chemistry.catalog.e3sm.HO2NO2Rate.broadening

*attribute* · *instance attribute*

```python
broadening: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L33-L33)

### particula.dynamics.chemistry.catalog.e3sm.HO2NO2Rate.effective

*attribute* · *instance attribute*

```python
effective: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L34-L34)

### particula.dynamics.chemistry.catalog.e3sm.HO2NO2Rate.high

*attribute* · *instance attribute*

```python
high: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L31-L31)

### particula.dynamics.chemistry.catalog.e3sm.HO2NO2Rate.low

*attribute* · *instance attribute*

```python
low: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L30-L30)

### particula.dynamics.chemistry.catalog.e3sm.HO2NO2Rate.reduced_pressure

*attribute* · *instance attribute*

```python
reduced_pressure: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L32-L32)

### particula.dynamics.chemistry.catalog.e3sm.HO2NO2Rate.m3_per_mol_s

*property*

```python
m3_per_mol_s: float
```

Coefficient for NO2 and HO2 in mol/m³, collider already included.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L37-L39)

### particula.dynamics.chemistry.catalog.e3sm.HO2NO2Rate.__init__

*method*

```python
def __init__(air_molecules_cm3: float, low: float, high: float, reduced_pressure: float, broadening: float, effective: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L0-L0)

## particula.dynamics.chemistry.catalog.e3sm._condition

*function*

```python
def _condition(value: _Scalar, name: str, low: int, high: int) -> float
```

Check real scalar bounds before narrowing to the solver precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L45-L55)

## particula.dynamics.chemistry.catalog.e3sm.ho2no2_rate

*function*

```python
def ho2no2_rate(temperature_k: _Scalar, pressure_pa: _Scalar) -> HO2NO2Rate
```

Evaluate only the pinned forward coefficient for a total air bath.

**Parameters**

- `temperature_k` (`_Scalar`) — Absolute temperature in K, 220 to 320 inclusive.
- `pressure_pa` (`_Scalar`) — Total pressure in Pa, 100 to 10⁷ inclusive.

**Returns**

- (`HO2NO2Rate`) — Separate limits, collider density, falloff terms and coefficient.
- (`HO2NO2Rate`) — Bounds delimit numerical checks, not physical validity.

**Raises**

- `ValueError` — Conditions outside the scalar comparison domain.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L58-L81)
