# particula.dynamics.chemistry.catalog.e3sm

*module*

Selected gas rates in E3SM v3.0.0 EAM only.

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

## particula.dynamics.chemistry.catalog.e3sm.HO2_SELF_LOCKS

*attribute* · *module attribute*

```python
HO2_SELF_LOCKS = {'eccbb32211f0b1a25a4daf108edc2edd858d5d9507f6bf948ca54c6c8264aa88': ('uci4'), '4d3e79e21ed517919beeba26994ffbaeae2f055721a4485ca28923c3c8faf955': ('uci5'), 'a32f902792bcda6dd8e3a556bc78a720a310cf7071bd436924d8f8ca6b1d4ed9': ('uci4', 'uci5')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L85-L96)

## particula.dynamics.chemistry.catalog.e3sm._HOST_BOLTZMANN

*attribute* · *module attribute*

```python
_HOST_BOLTZMANN = 1.38065e-23
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L18-L18)

## particula.dynamics.chemistry.catalog.e3sm._NATIVE_AIR

*attribute* · *module attribute*

```python
_NATIVE_AIR = _air_density
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L141-L141)

## particula.dynamics.chemistry.catalog.e3sm._NATIVE_CONVERSION

*attribute* · *module attribute*

```python
_NATIVE_CONVERSION = HO2NO2Rate.m3_per_mol_s
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L143-L143)

## particula.dynamics.chemistry.catalog.e3sm._NATIVE_FALLOFF

*attribute* · *module attribute*

```python
_NATIVE_FALLOFF = ho2no2_rate
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L139-L139)

## particula.dynamics.chemistry.catalog.e3sm._NATIVE_RATE

*attribute* · *module attribute*

```python
_NATIVE_RATE = HO2NO2Rate
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L142-L142)

## particula.dynamics.chemistry.catalog.e3sm._NATIVE_SELF

*attribute* · *module attribute*

```python
_NATIVE_SELF = ho2_self_rates
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L140-L140)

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

## particula.dynamics.chemistry.catalog.e3sm._air_density

*function*

```python
def _air_density(temperature_k, pressure_pa)
```

Total EAM air molecules per cm³ at the current T and P.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L99-L101)

## particula.dynamics.chemistry.catalog.e3sm._condition

*function*

```python
def _condition(value: _Scalar, name: str, low: float, high: float) -> float
```

Check real scalar bounds before narrowing to the solver precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L45-L55)

## particula.dynamics.chemistry.catalog.e3sm.ho2_self_rates

*function*

```python
def ho2_self_rates(temperature_k: _Scalar, pressure_pa: _Scalar, water_molecules_cm3: _Scalar) -> dict[str, float]
```

Evaluate EAM HO₂ self-reaction terms in cm³ molecule⁻¹ s⁻¹.

E3SM v3.0.0 mo_setrxt.F90:87–89, llnl_O1D_to_2OH_adj.F90:166–173
and mo_prod_loss.F90:163,175. The air collider is included once.
Each event consumes two HO₂ molecules. The bounds match the EAM
box comparison domain and do not establish atmospheric validity.

**Parameters**

- `temperature_k` (`_Scalar`) — Absolute temperature in K, 220 to 320.
- `pressure_pa` (`_Scalar`) — Total air pressure in Pa, 100 to 10⁷.
- `water_molecules_cm3` (`_Scalar`) — Prescribed water vapor in molecules/cm³.

**Returns**

- (`dict[str, float]`) — Effective coefficients keyed by uci4 and uci5, before summing.

**Raises**

- `ValueError` — Invalid conditions or water exceeding total air.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/e3sm.py#L104-L136)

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
