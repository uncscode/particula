# particula.gas.vapor_pressure_strategies

*module*

Vapor Pressure Module.

This module calculates the vapor pressure of substances based on different
strategies. These strategies are interchangeable and can be used to calculate
the vapor pressure of a substance at a given temperature.

All units are in base SI units (kg, m, s).

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L1-L1)

## particula.gas.vapor_pressure_strategies._CLAUSIUS_HELPER

*attribute* · *module attribute*

```python
_CLAUSIUS_HELPER = get_clausius_clapeyron_vapor_pressure
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L749-L749)

## particula.gas.vapor_pressure_strategies._CLAUSIUS_METHOD

*attribute* · *module attribute*

```python
_CLAUSIUS_METHOD = ClausiusClapeyronStrategy.pure_vapor_pressure
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L748-L748)

## particula.gas.vapor_pressure_strategies._LIQUID_METHOD

*attribute* · *module attribute*

```python
_LIQUID_METHOD = ArblasterLiquidVaporPressureStrategy.pure_vapor_pressure
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L747-L747)

## particula.gas.vapor_pressure_strategies._hybrid_dispatch

*attribute* · *module attribute*

```python
_hybrid_dispatch: ContextVar[bool | None] = ContextVar('hybrid_dispatch', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L35-L37)

## particula.gas.vapor_pressure_strategies.AntoineVaporPressureStrategy

*class*

```python
class AntoineVaporPressureStrategy(VaporPressureStrategy)
```

Bases: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Vapor pressure strategy using the Antoine equation.

The fit gives log10(P / mmHg) = a - b / (T - c) for T in K.
The strategy returns pressure in Pa.

**Attributes**

- `a` — Dimensionless intercept for pressure in mmHg.
- `b` — Antoine temperature coefficient [K].
- `c` — Temperature offset subtracted from T [K].

Methods:
- partial_pressure: Compute partial pressure from concentration.
- concentration: Compute concentration from partial pressure.
- saturation_ratio: Compute ratio of partial pressure to saturation
  pressure.
- saturation_concentration: Compute concentration at saturation pressure.
- pure_vapor_pressure: Computes vapor pressure from the Antoine equation.

**Examples**

```py title="Water at 100 °C (fit range 1–100 °C)"
import particula as par
strategy = par.gas.AntoineVaporPressureStrategy(
    a=8.07131, b=1730.63, c=39.724
)
pressure_pa = strategy.pure_vapor_pressure(temperature=373.15)
print(round(pressure_pa), "Pa")  # 101337 Pa
```

> **References**
>
> - "Antoine Equation,"
>   [Wikipedia](https://en.wikipedia.org/wiki/Antoine_equation).
> - Kelvin-based adaptation:
>   https://onlinelibrary.wiley.com/doi/pdf/10.1002/9781118135341.app1

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L322-L403)

### particula.gas.vapor_pressure_strategies.AntoineVaporPressureStrategy.MMHG_TO_PA

*attribute* · *class attribute* · *instance attribute*

```python
MMHG_TO_PA = 133.322
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L358-L358)

### particula.gas.vapor_pressure_strategies.AntoineVaporPressureStrategy.a

*attribute* · *instance attribute*

```python
a = a
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L373-L373)

### particula.gas.vapor_pressure_strategies.AntoineVaporPressureStrategy.b

*attribute* · *instance attribute*

```python
b = b
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L374-L374)

### particula.gas.vapor_pressure_strategies.AntoineVaporPressureStrategy.c

*attribute* · *instance attribute*

```python
c = c
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L375-L375)

### particula.gas.vapor_pressure_strategies.AntoineVaporPressureStrategy.__init__

*method*

```python
def __init__(a: Union[float, NDArray[np.float64]] = 0.0, b: Union[float, NDArray[np.float64]] = 0.0, c: Union[float, NDArray[np.float64]] = 0.0)
```

Initialize the Antoine Vapor Pressure strategy.

**Parameters**

- `a` (`Union[float, NDArray[np.float64]]`) (default: `0.0`) — Coefficient 'a' in the Antoine equation.
- `b` (`Union[float, NDArray[np.float64]]`) (default: `0.0`) — Coefficient 'b' in the Antoine equation (K).
- `c` (`Union[float, NDArray[np.float64]]`) (default: `0.0`) — Coefficient 'c' in the Antoine equation (K).

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L360-L375)

### particula.gas.vapor_pressure_strategies.AntoineVaporPressureStrategy.pure_vapor_pressure

*method*

```python
def pure_vapor_pressure(temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate vapor pressure using the Antoine equation.

**Parameters**

- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Vapor pressure in Pascals.

**Examples**

``` py title="Antoine Vapor Pressure Calculation"
vapor_pressure = strategy.pure_vapor_pressure(
    temperature=300
)
```

> **References**
>
> - Equation: log10(P) = a - b / (T - c)
> - https://en.wikipedia.org/wiki/Antoine_equation (but in Kelvin)
> - Kelvin form:
>     https://onlinelibrary.wiley.com/doi/pdf/10.1002/9781118135341.app1

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L377-L403)

### particula.gas.vapor_pressure_strategies.AntoineVaporPressureStrategy.concentration

*method*

```python
def concentration(partial_pressure: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the concentration of the gas at a given pressure and
temperature.

**Parameters**

- `partial_pressure` (`Union[float, NDArray[np.float64]]`) — Pressure in Pascals.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The concentration of the gas in kg/m^3.

**Examples**

``` py title="Concentration Calculation"
concentration = strategy.concentration(
    partial_pressure=101325,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L157-L185)

### particula.gas.vapor_pressure_strategies.AntoineVaporPressureStrategy.partial_pressure

*method*

```python
def partial_pressure(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate partial pressure from concentration, molar mass, T.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Partial pressure of the gas in Pascals.

**Examples**

``` py title="Partial Pressure Calculation"
partial_pressure = strategy.partial_pressure(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L130-L155)

### particula.gas.vapor_pressure_strategies.AntoineVaporPressureStrategy.saturation_concentration

*method*

```python
def saturation_concentration(molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the saturation concentration of the gas at a given
temperature.

**Parameters**

- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation concentration of the gas in kg/m^3.

**Examples**

``` py title="Saturation Concentration Calculation"
saturation_concentration = strategy.saturation_concentration(
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L218-L244)

### particula.gas.vapor_pressure_strategies.AntoineVaporPressureStrategy.saturation_ratio

*method*

```python
def saturation_ratio(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the saturation ratio of the gas from its concentration and
molar mass at a given temperature.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation ratio of the gas.

**Examples**

``` py title="Saturation Ratio Calculation"
saturation_ratio = strategy.saturation_ratio(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L187-L216)

## particula.gas.vapor_pressure_strategies.ArblasterLiquidVaporPressureStrategy

*class*

```python
class ArblasterLiquidVaporPressureStrategy(VaporPressureStrategy)
```

Bases: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Vapor pressure strategy using a 5-term logarithmic polynomial.

This strategy applies the five-term form of Arblaster (2007) for
liquid metals. The relationship is expressed as:

- ln(P[bar]) = A + B ln(T) + C ∕ T + D T + E T²
    - P is the vapor pressure in bar,
    - T is the temperature in kelvin,
    - A, B, C, D and E are empirical coefficients.

Methods:
- pure_vapor_pressure: Compute the vapor pressure using the coefficients.

> **References**
>
> - J. W. Arblaster (2007), Eq. (i), p. 130, for the equation form.
>   https://doi.org/10.1595/147106707X213830

**Examples**

```py title="Instantiate the Arblaster strategy"
coeffs = (7.5, 1.0, -2000.0, 0.002, -1e-6)
strategy = ArblasterLiquidVaporPressureStrategy(coeffs)
vp = strategy.pure_vapor_pressure(3000.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L607-L666)

### particula.gas.vapor_pressure_strategies.ArblasterLiquidVaporPressureStrategy.coefficients

*attribute* · *instance attribute*

```python
coefficients = coefficients
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L639-L639)

### particula.gas.vapor_pressure_strategies.ArblasterLiquidVaporPressureStrategy.__init__

*method*

```python
def __init__(coefficients: tuple[float, float, float, float, float])
```

Initialize with the 5-term polynomial coefficients.

**Parameters**

- `coefficients` (`tuple[float, float, float, float, float]`) — Tuple ``(A, B, C, D, E)`` for the correlation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L633-L639)

### particula.gas.vapor_pressure_strategies.ArblasterLiquidVaporPressureStrategy.pure_vapor_pressure

*method*

```python
def pure_vapor_pressure(temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate vapor pressure from the 5-term polynomial.

**Parameters**

- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Vapor pressure in Pascals.

**Examples**

``` py title="Vapor pressure from polynomial"
vp = strategy.pure_vapor_pressure(3000.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L641-L666)

### particula.gas.vapor_pressure_strategies.ArblasterLiquidVaporPressureStrategy.concentration

*method*

```python
def concentration(partial_pressure: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the concentration of the gas at a given pressure and
temperature.

**Parameters**

- `partial_pressure` (`Union[float, NDArray[np.float64]]`) — Pressure in Pascals.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The concentration of the gas in kg/m^3.

**Examples**

``` py title="Concentration Calculation"
concentration = strategy.concentration(
    partial_pressure=101325,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L157-L185)

### particula.gas.vapor_pressure_strategies.ArblasterLiquidVaporPressureStrategy.partial_pressure

*method*

```python
def partial_pressure(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate partial pressure from concentration, molar mass, T.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Partial pressure of the gas in Pascals.

**Examples**

``` py title="Partial Pressure Calculation"
partial_pressure = strategy.partial_pressure(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L130-L155)

### particula.gas.vapor_pressure_strategies.ArblasterLiquidVaporPressureStrategy.saturation_concentration

*method*

```python
def saturation_concentration(molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the saturation concentration of the gas at a given
temperature.

**Parameters**

- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation concentration of the gas in kg/m^3.

**Examples**

``` py title="Saturation Concentration Calculation"
saturation_concentration = strategy.saturation_concentration(
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L218-L244)

### particula.gas.vapor_pressure_strategies.ArblasterLiquidVaporPressureStrategy.saturation_ratio

*method*

```python
def saturation_ratio(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the saturation ratio of the gas from its concentration and
molar mass at a given temperature.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation ratio of the gas.

**Examples**

``` py title="Saturation Ratio Calculation"
saturation_ratio = strategy.saturation_ratio(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L187-L216)

## particula.gas.vapor_pressure_strategies.ClausiusClapeyronStrategy

*class*

```python
class ClausiusClapeyronStrategy(VaporPressureStrategy)
```

Bases: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Vapor pressure strategy using the Clausius-Clapeyron equation.

This class calculates vapor pressure by applying the Clausius-Clapeyron
relation, which relates how the vapor pressure of a substance changes
with temperature, given latent heat data and a reference point.

**Attributes**

- `latent_heat` — Latent heat of vaporization (J/mol).
- `temperature_initial` — Reference temperature (K).
- `pressure_initial` — Reference pressure (Pa).

Methods:
- partial_pressure: Compute partial pressure from concentration.
- concentration: Compute concentration from partial pressure.
- saturation_ratio: Compute ratio of partial pressure to saturation
  pressure.
- saturation_concentration: Compute concentration at saturation pressure.
- pure_vapor_pressure: Computes vapor pressure via Clausius-Clapeyron
  relation.

**Examples**

```py title="Clausius-Clapeyron Example"
strategy = ClausiusClapeyronStrategy(
    latent_heat=4.07e4,
    temperature_initial=298.15,
    pressure_initial=3167.0
)
vp = strategy.pure_vapor_pressure(temperature=310)
```

> **References**
>
> - "Clausius–Clapeyron relation,"
>   [Wikipedia](https://en.wikipedia.org/wiki/Clausius%E2%80%93Clapeyron_relation).

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L406-L486)

### particula.gas.vapor_pressure_strategies.ClausiusClapeyronStrategy.latent_heat

*attribute* · *instance attribute*

```python
latent_heat = latent_heat
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L456-L456)

### particula.gas.vapor_pressure_strategies.ClausiusClapeyronStrategy.pressure_initial

*attribute* · *instance attribute*

```python
pressure_initial = pressure_initial
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L458-L458)

### particula.gas.vapor_pressure_strategies.ClausiusClapeyronStrategy.temperature_initial

*attribute* · *instance attribute*

```python
temperature_initial = temperature_initial
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L457-L457)

### particula.gas.vapor_pressure_strategies.ClausiusClapeyronStrategy.__init__

*method*

```python
def __init__(latent_heat: Union[float, NDArray[np.float64]], temperature_initial: Union[float, NDArray[np.float64]], pressure_initial: Union[float, NDArray[np.float64]])
```

Initializes the Clausius-Clapeyron strategy with the specific latent
heat of vaporization and the specific gas constant of the substance.

**Parameters**

- `latent_heat` (`Union[float, NDArray[np.float64]]`) — Latent heat of vaporization in J/mol.
- `temperature_initial` (`Union[float, NDArray[np.float64]]`) — Initial temperature in Kelvin.
- `pressure_initial` (`Union[float, NDArray[np.float64]]`) — Initial vapor pressure in Pascals.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L442-L458)

### particula.gas.vapor_pressure_strategies.ClausiusClapeyronStrategy.pure_vapor_pressure

*method*

```python
def pure_vapor_pressure(temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate vapor pressure using Clausius-Clapeyron equation.

**Parameters**

- `temperature` (`Union[float, NDArray[np.float64]]`) — Final temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Pure vapor pressure in Pascals.

**Examples**

``` py title="Clausius-Clapeyron Vapor Pressure Calculation"
vapor_pressure = strategy.pure_vapor_pressure(
    temperature=300
)
```

> **References**
>
> - https://en.wikipedia.org/wiki/Clausius%E2%80%93Clapeyron_relation

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L460-L486)

### particula.gas.vapor_pressure_strategies.ClausiusClapeyronStrategy.concentration

*method*

```python
def concentration(partial_pressure: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the concentration of the gas at a given pressure and
temperature.

**Parameters**

- `partial_pressure` (`Union[float, NDArray[np.float64]]`) — Pressure in Pascals.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The concentration of the gas in kg/m^3.

**Examples**

``` py title="Concentration Calculation"
concentration = strategy.concentration(
    partial_pressure=101325,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L157-L185)

### particula.gas.vapor_pressure_strategies.ClausiusClapeyronStrategy.partial_pressure

*method*

```python
def partial_pressure(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate partial pressure from concentration, molar mass, T.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Partial pressure of the gas in Pascals.

**Examples**

``` py title="Partial Pressure Calculation"
partial_pressure = strategy.partial_pressure(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L130-L155)

### particula.gas.vapor_pressure_strategies.ClausiusClapeyronStrategy.saturation_concentration

*method*

```python
def saturation_concentration(molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the saturation concentration of the gas at a given
temperature.

**Parameters**

- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation concentration of the gas in kg/m^3.

**Examples**

``` py title="Saturation Concentration Calculation"
saturation_concentration = strategy.saturation_concentration(
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L218-L244)

### particula.gas.vapor_pressure_strategies.ClausiusClapeyronStrategy.saturation_ratio

*method*

```python
def saturation_ratio(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the saturation ratio of the gas from its concentration and
molar mass at a given temperature.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation ratio of the gas.

**Examples**

``` py title="Saturation Ratio Calculation"
saturation_ratio = strategy.saturation_ratio(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L187-L216)

## particula.gas.vapor_pressure_strategies.ConstantVaporPressureStrategy

*class*

```python
class ConstantVaporPressureStrategy(VaporPressureStrategy)
```

Bases: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Vapor pressure strategy with a constant value.

This class returns a single, unchanging vapor pressure value regardless of
the temperature. It is useful for scenarios that require a simplified
model.

**Attributes**

- `vapor_pressure` — The constant vapor pressure in Pascals.

Methods:
- partial_pressure: Compute partial pressure from concentration.
- concentration: Compute concentration from partial pressure.
- saturation_ratio: Compute ratio of partial pressure to saturation
  pressure.
- saturation_concentration: Compute concentration at saturation pressure.
- pure_vapor_pressure: Returns the constant vapor pressure.

**Examples**

```py title="Constant Vapor Pressure Example"
import particula as par
strategy = par.gas.ConstantVaporPressureStrategy(101325.0)
vp = strategy.pure_vapor_pressure(temperature=300)
# vp is 101325.0
```

> **References**
>
> - None

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L258-L319)

### particula.gas.vapor_pressure_strategies.ConstantVaporPressureStrategy.vapor_pressure

*attribute* · *instance attribute*

```python
vapor_pressure = vapor_pressure
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L294-L294)

### particula.gas.vapor_pressure_strategies.ConstantVaporPressureStrategy.__init__

*method*

```python
def __init__(vapor_pressure: Union[float, NDArray[np.float64]])
```

Initialize the Constant Vapor Pressure strategy.

**Parameters**

- `vapor_pressure` (`Union[float, NDArray[np.float64]]`) — The constant vapor pressure value in Pascals.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L288-L294)

### particula.gas.vapor_pressure_strategies.ConstantVaporPressureStrategy.pure_vapor_pressure

*method*

```python
def pure_vapor_pressure(temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Return the constant vapor pressure value.

**Parameters**

- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin. Only its shape is used.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Vapor pressure in Pascals on the broadcast shape of the configured
- (`Union[float, NDArray[np.float64]]`) — pressure and input temperature.

**Examples**

``` py title="Constant Vapor Pressure Calculation"
vapor_pressure = strategy.pure_vapor_pressure(
    temperature=300
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L296-L319)

### particula.gas.vapor_pressure_strategies.ConstantVaporPressureStrategy.concentration

*method*

```python
def concentration(partial_pressure: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the concentration of the gas at a given pressure and
temperature.

**Parameters**

- `partial_pressure` (`Union[float, NDArray[np.float64]]`) — Pressure in Pascals.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The concentration of the gas in kg/m^3.

**Examples**

``` py title="Concentration Calculation"
concentration = strategy.concentration(
    partial_pressure=101325,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L157-L185)

### particula.gas.vapor_pressure_strategies.ConstantVaporPressureStrategy.partial_pressure

*method*

```python
def partial_pressure(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate partial pressure from concentration, molar mass, T.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Partial pressure of the gas in Pascals.

**Examples**

``` py title="Partial Pressure Calculation"
partial_pressure = strategy.partial_pressure(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L130-L155)

### particula.gas.vapor_pressure_strategies.ConstantVaporPressureStrategy.saturation_concentration

*method*

```python
def saturation_concentration(molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the saturation concentration of the gas at a given
temperature.

**Parameters**

- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation concentration of the gas in kg/m^3.

**Examples**

``` py title="Saturation Concentration Calculation"
saturation_concentration = strategy.saturation_concentration(
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L218-L244)

### particula.gas.vapor_pressure_strategies.ConstantVaporPressureStrategy.saturation_ratio

*method*

```python
def saturation_ratio(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the saturation ratio of the gas from its concentration and
molar mass at a given temperature.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation ratio of the gas.

**Examples**

``` py title="Saturation Ratio Calculation"
saturation_ratio = strategy.saturation_ratio(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L187-L216)

## particula.gas.vapor_pressure_strategies.LiquidClausiusHybridStrategy

*class*

```python
class LiquidClausiusHybridStrategy(VaporPressureStrategy)
```

Bases: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Hybrid strategy blending liquid and Clausius–Clapeyron methods.

This strategy uses the 5-term liquid polynomial at low temperature and
gradually transitions to the Clausius–Clapeyron relation above the
boiling point. A logistic weight provides a smooth changeover.

Methods:
- pure_vapor_pressure: Compute the blended vapor pressure.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L669-L744)

### particula.gas.vapor_pressure_strategies.LiquidClausiusHybridStrategy.boiling_point

*attribute* · *instance attribute*

```python
boiling_point = boiling_point
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L705-L705)

### particula.gas.vapor_pressure_strategies.LiquidClausiusHybridStrategy.clausius_strategy

*attribute* · *instance attribute*

```python
clausius_strategy = ClausiusClapeyronStrategy(latent_heat, temperature_initial, pressure_initial)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L702-L704)

### particula.gas.vapor_pressure_strategies.LiquidClausiusHybridStrategy.liquid_strategy

*attribute* · *instance attribute*

```python
liquid_strategy = ArblasterLiquidVaporPressureStrategy(coefficients)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L699-L701)

### particula.gas.vapor_pressure_strategies.LiquidClausiusHybridStrategy.transition_width

*attribute* · *instance attribute*

```python
transition_width = transition_width
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L706-L706)

### particula.gas.vapor_pressure_strategies.LiquidClausiusHybridStrategy.__init__

*method*

```python
def __init__(coefficients: tuple[float, float, float, float, float], latent_heat: float, temperature_initial: float, pressure_initial: float, boiling_point: float, transition_width: float = 10.0) -> None
```

Initialize the hybrid vapor pressure strategy.

**Parameters**

- `coefficients` (`tuple[float, float, float, float, float]`) — Polynomial coefficients ``(A, B, C, D, E)``.
- `latent_heat` (`float`) — Latent heat of vaporization in J/mol.
- `temperature_initial` (`float`) — Reference temperature in Kelvin.
- `pressure_initial` (`float`) — Reference pressure in Pascals.
- `boiling_point` (`float`) — Temperature where weighting is 0.5.
- `transition_width` (`float`) (default: `10.0`) — Width of the logistic transition in Kelvin.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L680-L706)

### particula.gas.vapor_pressure_strategies.LiquidClausiusHybridStrategy.pure_vapor_pressure

*method*

```python
def pure_vapor_pressure(temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Smoothly combine liquid and Clausius–Clapeyron approaches.

**Parameters**

- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Vapor pressure in Pascals.

**Examples**

``` py title="Hybrid vapor pressure"
vp = strategy.pure_vapor_pressure(boiling_point + 50.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L708-L744)

### particula.gas.vapor_pressure_strategies.LiquidClausiusHybridStrategy.concentration

*method*

```python
def concentration(partial_pressure: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the concentration of the gas at a given pressure and
temperature.

**Parameters**

- `partial_pressure` (`Union[float, NDArray[np.float64]]`) — Pressure in Pascals.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The concentration of the gas in kg/m^3.

**Examples**

``` py title="Concentration Calculation"
concentration = strategy.concentration(
    partial_pressure=101325,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L157-L185)

### particula.gas.vapor_pressure_strategies.LiquidClausiusHybridStrategy.partial_pressure

*method*

```python
def partial_pressure(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate partial pressure from concentration, molar mass, T.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Partial pressure of the gas in Pascals.

**Examples**

``` py title="Partial Pressure Calculation"
partial_pressure = strategy.partial_pressure(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L130-L155)

### particula.gas.vapor_pressure_strategies.LiquidClausiusHybridStrategy.saturation_concentration

*method*

```python
def saturation_concentration(molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the saturation concentration of the gas at a given
temperature.

**Parameters**

- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation concentration of the gas in kg/m^3.

**Examples**

``` py title="Saturation Concentration Calculation"
saturation_concentration = strategy.saturation_concentration(
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L218-L244)

### particula.gas.vapor_pressure_strategies.LiquidClausiusHybridStrategy.saturation_ratio

*method*

```python
def saturation_ratio(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the saturation ratio of the gas from its concentration and
molar mass at a given temperature.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation ratio of the gas.

**Examples**

``` py title="Saturation Ratio Calculation"
saturation_ratio = strategy.saturation_ratio(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L187-L216)

## particula.gas.vapor_pressure_strategies.TableVaporPressureStrategy

*class*

```python
class TableVaporPressureStrategy(VaporPressureStrategy)
```

Bases: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Vapor pressure strategy using interpolation of a lookup table.

This strategy accepts a set of temperatures and corresponding vapor
pressures and linearly interpolates between the points to determine
the vapor pressure at arbitrary temperatures.

**Attributes**

- `vapor_pressures` — NDArray[np.float64] Vapor pressure values in Pascals.
- `temperatures` — NDArray[np.float64] Temperatures in Kelvin corresponding to the vapor pressures.

Methods:
- partial_pressure: Compute partial pressure from concentration.
- concentration: Compute concentration from partial pressure.
- saturation_ratio: Compute ratio of partial pressure to saturation
  pressure.
- saturation_concentration: Compute concentration at saturation pressure.
- pure_vapor_pressure: Interpolate the vapor pressure for the
  given temperature.

**Examples**

```py title="Table Vapor Pressure Example"
import numpy as np
from particula.gas import TableVaporPressureStrategy

table_vp = [100.0, 200.0, 300.0, 400.0]  # Pa
table_t = [270.0, 280.0, 290.0, 300.0]   # K
strategy = TableVaporPressureStrategy(
    vapor_pressures=table_vp,
    temperatures=table_t
)
vp = strategy.pure_vapor_pressure(295.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L532-L604)

### particula.gas.vapor_pressure_strategies.TableVaporPressureStrategy.temperatures

*attribute* · *instance attribute*

```python
temperatures = table_temps[idx]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L591-L591)

### particula.gas.vapor_pressure_strategies.TableVaporPressureStrategy.vapor_pressures

*attribute* · *instance attribute*

```python
vapor_pressures = table_pressures[idx]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L590-L590)

### particula.gas.vapor_pressure_strategies.TableVaporPressureStrategy.__init__

*method*

```python
def __init__(vapor_pressures: NDArray[np.float64], temperatures: NDArray[np.float64]) -> None
```

Initialize the Table Vapor Pressure strategy.

**Parameters**

- `vapor_pressures` (`NDArray[np.float64]`) — Array of vapor pressure values in Pascals.
- `temperatures` (`NDArray[np.float64]`) — Array of corresponding temperatures in Kelvin.

**Raises**

- `ValueError` — If temperature and pressure tables differ in length.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L569-L591)

### particula.gas.vapor_pressure_strategies.TableVaporPressureStrategy.pure_vapor_pressure

*method*

```python
def pure_vapor_pressure(temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Interpolate the vapor pressure for the given temperature.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L593-L604)

### particula.gas.vapor_pressure_strategies.TableVaporPressureStrategy.concentration

*method*

```python
def concentration(partial_pressure: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the concentration of the gas at a given pressure and
temperature.

**Parameters**

- `partial_pressure` (`Union[float, NDArray[np.float64]]`) — Pressure in Pascals.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The concentration of the gas in kg/m^3.

**Examples**

``` py title="Concentration Calculation"
concentration = strategy.concentration(
    partial_pressure=101325,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L157-L185)

### particula.gas.vapor_pressure_strategies.TableVaporPressureStrategy.partial_pressure

*method*

```python
def partial_pressure(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate partial pressure from concentration, molar mass, T.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Partial pressure of the gas in Pascals.

**Examples**

``` py title="Partial Pressure Calculation"
partial_pressure = strategy.partial_pressure(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L130-L155)

### particula.gas.vapor_pressure_strategies.TableVaporPressureStrategy.saturation_concentration

*method*

```python
def saturation_concentration(molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the saturation concentration of the gas at a given
temperature.

**Parameters**

- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation concentration of the gas in kg/m^3.

**Examples**

``` py title="Saturation Concentration Calculation"
saturation_concentration = strategy.saturation_concentration(
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L218-L244)

### particula.gas.vapor_pressure_strategies.TableVaporPressureStrategy.saturation_ratio

*method*

```python
def saturation_ratio(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the saturation ratio of the gas from its concentration and
molar mass at a given temperature.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation ratio of the gas.

**Examples**

``` py title="Saturation Ratio Calculation"
saturation_ratio = strategy.saturation_ratio(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L187-L216)

## particula.gas.vapor_pressure_strategies.VaporPressureStrategy

*class*

```python
class VaporPressureStrategy(ABC)
```

Bases: `ABC`

Base class for vapor pressure calculations.

This abstract class defines standard methods for partial pressure,
concentration, saturation ratio, saturation concentration, and pure vapor
pressure. Subclasses must implement the pure_vapor_pressure method
with specific formulae or empirical correlations for vapor pressure.

Methods:
- partial_pressure: Compute partial pressure from concentration.
- concentration: Compute concentration from partial pressure.
- saturation_ratio: Compute ratio of partial pressure to saturation
  pressure.
- saturation_concentration: Compute concentration at saturation pressure.
- pure_vapor_pressure: Abstract method to compute pure (saturation) vapor
  pressure.

**Examples**

```py title="General Usage"
# Cannot instantiate directly:
#    strategy = VaporPressureStrategy()  # Error (abstract)
# Use a derived strategy class instead.
```

> **References**
>
> - "Vapor Pressure,"
> [Wikipedia](https://en.wikipedia.org/wiki/Vapor_pressure).

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L101-L255)

### particula.gas.vapor_pressure_strategies.VaporPressureStrategy.concentration

*method*

```python
def concentration(partial_pressure: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the concentration of the gas at a given pressure and
temperature.

**Parameters**

- `partial_pressure` (`Union[float, NDArray[np.float64]]`) — Pressure in Pascals.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The concentration of the gas in kg/m^3.

**Examples**

``` py title="Concentration Calculation"
concentration = strategy.concentration(
    partial_pressure=101325,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L157-L185)

### particula.gas.vapor_pressure_strategies.VaporPressureStrategy.partial_pressure

*method*

```python
def partial_pressure(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate partial pressure from concentration, molar mass, T.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Partial pressure of the gas in Pascals.

**Examples**

``` py title="Partial Pressure Calculation"
partial_pressure = strategy.partial_pressure(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L130-L155)

### particula.gas.vapor_pressure_strategies.VaporPressureStrategy.pure_vapor_pressure

*method* · *abstract*

```python
def pure_vapor_pressure(temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the pure (saturation) vapor pressure at a given
temperature. Units are in Pascals Pa=kg/(m·s²).

**Parameters**

- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L246-L255)

### particula.gas.vapor_pressure_strategies.VaporPressureStrategy.saturation_concentration

*method*

```python
def saturation_concentration(molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the saturation concentration of the gas at a given
temperature.

**Parameters**

- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation concentration of the gas in kg/m^3.

**Examples**

``` py title="Saturation Concentration Calculation"
saturation_concentration = strategy.saturation_concentration(
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L218-L244)

### particula.gas.vapor_pressure_strategies.VaporPressureStrategy.saturation_ratio

*method*

```python
def saturation_ratio(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the saturation ratio of the gas from its concentration and
molar mass at a given temperature.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation ratio of the gas.

**Examples**

``` py title="Saturation Ratio Calculation"
saturation_ratio = strategy.saturation_ratio(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L187-L216)

## particula.gas.vapor_pressure_strategies.WaterBuckStrategy

*class*

```python
class WaterBuckStrategy(VaporPressureStrategy)
```

Bases: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Use Buck saturation pressure over the chosen water surface.

**Parameters**

- `phase` (`str`) (default: `'auto'`) — "auto" uses ice below 273.15 K and liquid at and above it. "liquid" includes supercooled droplets. "ice" extrapolates the ice fit above 273.15 K. The choice does not model freezing.

**Examples**

```py
strategy = WaterBuckStrategy(phase="liquid")
pressure_pa = strategy.pure_vapor_pressure(258.15)  # 191.41 Pa
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L489-L529)

### particula.gas.vapor_pressure_strategies.WaterBuckStrategy.phase

*property* · *writable*

```python
phase: str
```

Return the configured Buck reference surface or "auto".

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L509-L511)

### particula.gas.vapor_pressure_strategies.WaterBuckStrategy.__init__

*method*

```python
def __init__(phase: str = 'auto') -> None
```

Select the saturation reference for all evaluations.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L504-L506)

### particula.gas.vapor_pressure_strategies.WaterBuckStrategy.pure_vapor_pressure

*method*

```python
def pure_vapor_pressure(temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Evaluate the configured Buck fit.

**Parameters**

- `temperature` (`Union[float, NDArray[np.float64]]`) — Positive scalar or array of temperatures in K.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Saturation vapor pressure in Pa with the temperature shape.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L518-L529)

### particula.gas.vapor_pressure_strategies.WaterBuckStrategy.concentration

*method*

```python
def concentration(partial_pressure: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the concentration of the gas at a given pressure and
temperature.

**Parameters**

- `partial_pressure` (`Union[float, NDArray[np.float64]]`) — Pressure in Pascals.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The concentration of the gas in kg/m^3.

**Examples**

``` py title="Concentration Calculation"
concentration = strategy.concentration(
    partial_pressure=101325,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L157-L185)

### particula.gas.vapor_pressure_strategies.WaterBuckStrategy.partial_pressure

*method*

```python
def partial_pressure(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate partial pressure from concentration, molar mass, T.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Partial pressure of the gas in Pascals.

**Examples**

``` py title="Partial Pressure Calculation"
partial_pressure = strategy.partial_pressure(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L130-L155)

### particula.gas.vapor_pressure_strategies.WaterBuckStrategy.saturation_concentration

*method*

```python
def saturation_concentration(molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the saturation concentration of the gas at a given
temperature.

**Parameters**

- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation concentration of the gas in kg/m^3.

**Examples**

``` py title="Saturation Concentration Calculation"
saturation_concentration = strategy.saturation_concentration(
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L218-L244)

### particula.gas.vapor_pressure_strategies.WaterBuckStrategy.saturation_ratio

*method*

```python
def saturation_ratio(concentration: Union[float, NDArray[np.float64]], molar_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.gas.vapor_pressure_strategies.VaporPressureStrategy`

Calculate the saturation ratio of the gas from its concentration and
molar mass at a given temperature.

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — Concentration of the gas in kg/m^3.
- `molar_mass` (`Union[float, NDArray[np.float64]]`) — Molar mass of the gas in kg/mol.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature in Kelvin.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The saturation ratio of the gas.

**Examples**

``` py title="Saturation Ratio Calculation"
saturation_ratio = strategy.saturation_ratio(
    concentration=5.0,
    molar_mass=18.01528,
    temperature=298.15
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L187-L216)

## particula.gas.vapor_pressure_strategies._native_hybrid

*function*

```python
def _native_hybrid(law)
```

Check both child implementations without invoking descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L49-L63)

## particula.gas.vapor_pressure_strategies._native_polynomial

*function*

```python
def _native_polynomial(law)
```

Only inspect a native coefficient tuple after the calculation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L40-L46)

## particula.gas.vapor_pressure_strategies._pressure_uses

*function*

```python
def _pressure_uses(supplied, result)
```

Identify direct strategies that do not delegate to a single helper.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/vapor_pressure_strategies.py#L66-L98)
