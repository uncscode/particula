# particula.gas.properties.vapor_pressure_module

*module*

Vapor pressure modules for calculating the vapor pressure of a gas.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/vapor_pressure_module.py#L1-L1)

## particula.gas.properties.vapor_pressure_module._buck_uses

*function*

```python
def _buck_uses(supplied, result)
```

Credit only surfaces selected in the returned pressure array.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/vapor_pressure_module.py#L135-L150)

## particula.gas.properties.vapor_pressure_module._validate_buck_phase

*function*

```python
def _validate_buck_phase(phase: str) -> str
```

Require one reference surface or the historical temperature switch.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/vapor_pressure_module.py#L128-L132)

## particula.gas.properties.vapor_pressure_module.get_antoine_vapor_pressure

*function*

```python
def get_antoine_vapor_pressure(a: Union[float, NDArray[np.float64]], b: Union[float, NDArray[np.float64]], c: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate vapor pressure using the Antoine equation.

Use coefficients for log10(P / mmHg) = a - b / (T - c), with T in K.
The function converts the resulting mmHg to Pa (1 mmHg ≈ 133.3224 Pa).

For the water fit at 1–100 °C, the denominator is T_C + 233.426.
Since T_C = T_K - 273.15, this becomes T_K - 39.724. The shift leaves
the coefficient b unchanged at 1730.63 K.

**Parameters**

- `a` (`Union[float, NDArray[np.float64]]`) — Antoine parameter a (dimensionless).
- `b` (`Union[float, NDArray[np.float64]]`) — Antoine temperature coefficient [K].
- `c` (`Union[float, NDArray[np.float64]]`) — Temperature offset subtracted from T [K].
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin [K].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Vapor pressure in Pascals [Pa].

**Examples**

```py title="Example usage"
import particula as par
pressure_pa = par.gas.get_antoine_vapor_pressure(
    8.07131, 1730.63, 39.724, 373.15
)
print(round(pressure_pa), "Pa")  # 101337 Pa
```

> **References**
>
> - Water coefficients in °C and mmHg, Table 1.1, University of Maribor,
>   Laboratory Manual for Thermodynamics.
>   https://www.fkkt.um.si/egradiva/fajli/english/laboratory_manual_for_thermodynamics.pdf#page=8
> - https://en.wikipedia.org/wiki/Antoine_equation
> - Kelvin conversion details:
>   https://onlinelibrary.wiley.com/doi/pdf/10.1002/9781118135341.app1

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/vapor_pressure_module.py#L14-L66)

## particula.gas.properties.vapor_pressure_module.get_buck_vapor_pressure

*function*

```python
def get_buck_vapor_pressure(temperature: Union[float, NDArray[np.float64]], phase: str = 'auto') -> Union[float, NDArray[np.float64]]
```

Calculate Buck saturation vapor pressure over liquid water or ice.

The fits use temperature T in °C and give pressure in Pa without a
moist-air enhancement factor.

- Ice: p = 6.1115 × exp((23.036 - T/333.7) × T / (279.82 + T)) × 100
- Liquid: p = 6.1121 × exp((18.678 - T/234.5) × T / (257.14 + T)) × 100

**Parameters**

- `temperature` (`Union[float, NDArray[np.float64]]`) — Positive absolute temperature in K, scalar or array.
- `phase` (`str`) (default: `'auto'`) — "auto" uses ice below 273.15 K and liquid at and above it. "liquid" includes supercooled water. "ice" always uses the ice fit, an extrapolation above 273.15 K.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Saturation vapor pressure in Pa with the input temperature shape.

**Raises**

- `ValueError` — If the phase is unknown or temperature is invalid.

> **References**
>
> Buck Research Instruments, CR-1A User's Manual, Appendix 1, Note 1.
> https://www.hygrometers.com/wp-content/uploads/CR-1A-users-manual-2009-12.pdf#page=21

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/vapor_pressure_module.py#L153-L195)

## particula.gas.properties.vapor_pressure_module.get_clausius_clapeyron_vapor_pressure

*function*

```python
def get_clausius_clapeyron_vapor_pressure(latent_heat: Union[float, NDArray[np.float64]], temperature_initial: Union[float, NDArray[np.float64]], pressure_initial: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]], gas_constant: float = GAS_CONSTANT) -> Union[float, NDArray[np.float64]]
```

Calculate vapor pressure using Clausius-Clapeyron equation.

Estimate vapor pressure from a reference temperature and pressure.
This approximation assumes an ideal vapor, constant molar heat of
vaporization and negligible liquid molar volume compared with the vapor.

- P_final = P_initial × exp( (L / R) × (1 / T_initial - 1 / T_final) )
    - P_final is Final vapor pressure [Pa].
    - P_initial is Initial vapor pressure [Pa].
    - L is Latent heat of vaporization [J/mol].
    - R is Universal gas constant [J/(mol·K)].
    - T_initial is Initial temperature [K].
    - T_final is Final temperature [K].

**Parameters**

- `latent_heat` (`Union[float, NDArray[np.float64]]`) — Latent heat of vaporization [J/mol].
- `temperature_initial` (`Union[float, NDArray[np.float64]]`) — Initial temperature [K].
- `pressure_initial` (`Union[float, NDArray[np.float64]]`) — Initial vapor pressure [Pa].
- `temperature` (`Union[float, NDArray[np.float64]]`) — Final temperature [K].
- `gas_constant` (`float`) (default: `GAS_CONSTANT`) — Gas constant (default 8.314 J/(mol·K)).

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Pure vapor pressure [Pa].

**Examples**

```py title="Example usage"
import particula as par
pressure_pa = par.gas.get_clausius_clapeyron_vapor_pressure(
    40660, 373.15, 101325, 300
)
print(round(pressure_pa), "Pa")  # 4149 Pa
```

> **References**
>
> - Flowers et al. (2019), Chemistry 2e, Section 10.3, two-point form.
>   https://openstax.org/books/chemistry-2e/pages/10-3-phase-transitions

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/vapor_pressure_module.py#L69-L125)
