# particula.equilibria.equilibria_strategies

*module*

Equilibria strategy abstractions and liquid-vapor implementation.

Provides a Strategy-pattern entry point for equilibria solvers plus
structured dataclasses for results. The initial implementation wraps the
existing liquid-vapor partitioning helpers.

> **References**
>
> Gorkowski, K., Preston, T. C., & Zuend, A. (2019).
> Relative-humidity-dependent organic aerosol thermodynamics via an
> efficient reduced-complexity model. Atmospheric Chemistry and Physics,
> 19(19), 13383-13407. https://doi.org/10.5194/acp-19-13383-2019

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L1-L1)

## particula.equilibria.equilibria_strategies.partitioning

*attribute* · *module attribute*

```python
partitioning = partitioning_module
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L38-L38)

## particula.equilibria.equilibria_strategies.EquilibriaStrategy

*class*

```python
class EquilibriaStrategy(ABC)
```

Bases: `ABC`

Abstract base class for equilibria strategies.

Equilibria strategies compute thermodynamic equilibrium states given
system conditions. Concrete implementations may solve liquid-vapor,
solid-liquid, or other phase equilibria problems.

**Examples**

```pycon
>>> import numpy as np
>>> class CustomEquilibria(EquilibriaStrategy):
...     def solve(self, *args, **kwargs):
...         return kwargs["equilibrium_result"]
>>> strategy = CustomEquilibria()
>>> strategy.get_name()
'CustomEquilibria'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L96-L119)

### particula.equilibria.equilibria_strategies.EquilibriaStrategy.get_name

*method*

```python
def get_name() -> str
```

Return a stable strategy identifier.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L117-L119)

### particula.equilibria.equilibria_strategies.EquilibriaStrategy.solve

*method* · *abstract*

```python
def solve(*args, **kwargs) -> Any
```

Solve for equilibrium with the inputs of the configured model.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L113-L115)

## particula.equilibria.equilibria_strategies.EquilibriumResult

*class* · *dataclass*

```python
class EquilibriumResult
```

Result of an equilibria calculation.

**Attributes**

- `alpha_phase` (`PhaseConcentrations`) — Concentrations in the alpha (water-rich) phase.
- `beta_phase` (`Optional[PhaseConcentrations]`) — Concentrations in the beta (organic-rich) phase. ``None`` when no beta phase is present.
- `partition_coefficients` (`NDArray[np.float64]`) — Species partition coefficients [-].
- `water_content` (`tuple[float, float]`) — Water content for (alpha, beta) phases [µg/m³].
- `error` (`float`) — Squared residual of a partition coefficient update.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L57-L74)

### particula.equilibria.equilibria_strategies.EquilibriumResult.alpha_phase

*attribute* · *instance attribute*

```python
alpha_phase: PhaseConcentrations
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L70-L70)

### particula.equilibria.equilibria_strategies.EquilibriumResult.beta_phase

*attribute* · *instance attribute*

```python
beta_phase: Optional[PhaseConcentrations]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L71-L71)

### particula.equilibria.equilibria_strategies.EquilibriumResult.error

*attribute* · *instance attribute*

```python
error: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L74-L74)

### particula.equilibria.equilibria_strategies.EquilibriumResult.partition_coefficients

*attribute* · *instance attribute*

```python
partition_coefficients: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L72-L72)

### particula.equilibria.equilibria_strategies.EquilibriumResult.water_content

*attribute* · *instance attribute*

```python
water_content: tuple[float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L73-L73)

### particula.equilibria.equilibria_strategies.EquilibriumResult.__init__

*method*

```python
def __init__(alpha_phase: PhaseConcentrations, beta_phase: Optional[PhaseConcentrations], partition_coefficients: NDArray[np.float64], water_content: tuple[float, float], error: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L0-L0)

## particula.equilibria.equilibria_strategies.LiquidVaporPartitioningStrategy

*class*

```python
class LiquidVaporPartitioningStrategy(EquilibriaStrategy)
```

Bases: `particula.equilibria.equilibria_strategies.EquilibriaStrategy`

Liquid-vapor partitioning equilibrium strategy.

The built-in BAT model divides each condensed organic between alpha
and beta using its own binary mixture with water. Crossing a miscibility
limit can put a semivolatile and its seed in separate liquids even
when dry. The solver balances mass for that allocation without testing
whether a single liquid is more stable or averaging the two predictions.

**Parameters**

- `water_activity` (`float | None`) (default: `None`) — Target water activity in [0, 1]. BAT defaults to 0.5.
- `activity_model` (`object | None`) (default: `None`) — Mixture model with its own partitioning rules. Omit to use BAT.

**Examples**

Lower only the semivolatile's O:C across the limit. Each row gives
water activity, O:C and condensed organic mass excluding water
(µg/m³). The seed stays in alpha as the semivolatile moves to beta.

```pycon
>>> import numpy as np
>>> from particula.equilibria import LiquidVaporPartitioningStrategy
>>> inventory = np.array([2.0, 6.0])  # seed and semivolatile, µg/m³
>>> for aw in (0.0, 0.3):
...     for oc in (0.335294, 0.335292):
...         result = LiquidVaporPartitioningStrategy(aw).solve(
...             c_star_j_dry=np.array([0.0, 5.0]),  # µg/m³
...             concentration_organic_matter=inventory,
...             molar_mass=np.full(2, 200.0),  # g/mol
...             oxygen2carbon=np.array([0.8, oc]),
...             density=np.full(2, 1400.0),  # kg/m³
...         )
...         organic = inventory * result.partition_coefficients
...         print(aw, oc, f"{organic.sum():.4f}")
0.0 0.335294 5.0000
0.0 0.335292 3.0000
0.3 0.335294 5.8084
0.3 0.335292 4.1277
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L128-L460)

### particula.equilibria.equilibria_strategies.LiquidVaporPartitioningStrategy.activity_model

*attribute* · *instance attribute*

```python
activity_model = activity_model
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L184-L184)

### particula.equilibria.equilibria_strategies.LiquidVaporPartitioningStrategy.mixture_water_activity

*attribute* · *instance attribute*

```python
mixture_water_activity = water_activity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L172-L172)

### particula.equilibria.equilibria_strategies.LiquidVaporPartitioningStrategy.water_activity

*attribute* · *instance attribute*

```python
water_activity = float(water_activity)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L179-L179)

### particula.equilibria.equilibria_strategies.LiquidVaporPartitioningStrategy.__init__

*method*

```python
def __init__(water_activity: float | None = None, *, activity_model=None) -> None
```

Initialize the strategy with the requested water activity.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L167-L184)

### particula.equilibria.equilibria_strategies.LiquidVaporPartitioningStrategy._convert_to_result

*method*

```python
def _convert_to_result(alpha: PhaseOutput, beta: Optional[PhaseOutput], system: SystemOutput, error_value: float) -> EquilibriumResult
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L343-L384)

### particula.equilibria.equilibria_strategies.LiquidVaporPartitioningStrategy._extract_error

*method* · *staticmethod*

```python
def _extract_error(system: SystemOutput, fit_result: OptimizeResult) -> float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L451-L460)

### particula.equilibria.equilibria_strategies.LiquidVaporPartitioningStrategy._is_valid_phase_output

*method* · *staticmethod*

```python
def _is_valid_phase_output(phase: Sequence[object]) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L447-L449)

### particula.equilibria.equilibria_strategies.LiquidVaporPartitioningStrategy._mixture_result

*method*

```python
def _mixture_result(bulk, inventories) -> MixtureEquilibriumResult
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L402-L445)

### particula.equilibria.equilibria_strategies.LiquidVaporPartitioningStrategy._to_phase

*method*

```python
def _to_phase(phase: PhaseOutput) -> PhaseConcentrations
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L386-L400)

### particula.equilibria.equilibria_strategies.LiquidVaporPartitioningStrategy.solve

*method*

```python
def solve(c_star_j_dry: NDArray[np.float64] | None = None, concentration_organic_matter: NDArray[np.float64] | None = None, molar_mass: NDArray[np.float64] | None = None, oxygen2carbon: NDArray[np.float64] | None = None, density: NDArray[np.float64] | None = None, partition_coefficient_guess: Optional[NDArray[np.float64]] = None, **mixture_inputs) -> EquilibriumResult | SpeciesEquilibrium
```

Solve for liquid-vapor equilibrium.

For the built-in BAT model, supply nonempty arrays of shape (n,)
in the same order for all n organic species. Multiply each species'
total organic mass concentration by its returned partition coefficient
to obtain its particle-phase organic mass concentration.

With ``citations.collect()``, a successful built-in solve records
the mass balance for positive organic inventory. An absent volatile
species can still have a BAT-dependent partition coefficient. Its
BAT fits are excluded from balance citations because its mass is
zero. Collect a separate phase property query to credit every row.
Configured providers use their own equilibrium methods and are
outside this attribution.

**Parameters**

- `c_star_j_dry` (`NDArray[np.float64] | None`) (default: `None`) — Dry pure-liquid saturation concentrations [µg/m³]. BAT applies the activity coefficients and molar masses.
- `concentration_organic_matter` (`NDArray[np.float64] | None`) (default: `None`) — Total organic mass concentration of each species, gas plus particle [µg/m³], excluding water.
- `molar_mass` (`NDArray[np.float64] | None`) (default: `None`) — Organic molar masses [g/mol].
- `oxygen2carbon` (`NDArray[np.float64] | None`) (default: `None`) — Atomic oxygen-to-carbon ratios [-].
- `density` (`NDArray[np.float64] | None`) (default: `None`) — Organic material densities [kg/m³].
- `partition_coefficient_guess` (`Optional[NDArray[np.float64]]`) (default: `None`) — Optional partition coefficients [-] retained for compatibility. BAT checks the shape (n,) but brackets the liquid mole balances without using the values.
- `**mixture_inputs` (`Any`) (default: `{}`) — For a configured activity model only. Omit the BAT arrays and pass `temperature` [K] with either `species_inventory` or both `inventories` and `saturation_concentrations`. For `species_inventory`, leave `water_activity=None` when constructing the strategy so the water reservoir is closed.

**Raises**

- `TypeError` — If required BAT inputs are missing or the two input
interfaces are mixed.
- `ValueError` — If BAT arrays are empty or differ in length, the
guess has the wrong shape, species or phase properties fail
validation, or water activity is prescribed with
`species_inventory`.
- `RuntimeError` — If a BAT balance fails.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L216-L341)

### particula.equilibria.equilibria_strategies.LiquidVaporPartitioningStrategy.get_name

*method*

```python
def get_name() -> str
```

Inherited from: `particula.equilibria.equilibria_strategies.EquilibriaStrategy`

Return a stable strategy identifier.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L117-L119)

## particula.equilibria.equilibria_strategies.MixtureEquilibriumResult

*class* · *dataclass*

```python
class MixtureEquilibriumResult(EquilibriumResult)
```

Bases: `particula.equilibria.equilibria_strategies.EquilibriumResult`

Whole-mixture bulk equilibrium with material lanes in declaration order.

Concentrations and water exchange use µg/m³. Relative humidity is a ratio.
The liquids record holds the phase-resolved AIOMFAC chemistry, or None
when the condensed state is dry or the entire inventory is gaseous.
Inspect solid_liquid for crystal and residual ion masses.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L77-L93)

### particula.equilibria.equilibria_strategies.MixtureEquilibriumResult.gas_concentrations

*attribute* · *instance attribute*

```python
gas_concentrations: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L88-L88)

### particula.equilibria.equilibria_strategies.MixtureEquilibriumResult.liquids

*attribute* · *instance attribute*

```python
liquids: object | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L87-L87)

### particula.equilibria.equilibria_strategies.MixtureEquilibriumResult.phase_component_names

*attribute* · *instance attribute*

```python
phase_component_names: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L93-L93)

### particula.equilibria.equilibria_strategies.MixtureEquilibriumResult.relative_humidity

*attribute* · *instance attribute*

```python
relative_humidity: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L89-L89)

### particula.equilibria.equilibria_strategies.MixtureEquilibriumResult.solid_liquid

*attribute* · *instance attribute*

```python
solid_liquid: object | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L92-L92)

### particula.equilibria.equilibria_strategies.MixtureEquilibriumResult.vapor_residual

*attribute* · *instance attribute*

```python
vapor_residual: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L91-L91)

### particula.equilibria.equilibria_strategies.MixtureEquilibriumResult.water_exchanged

*attribute* · *instance attribute*

```python
water_exchanged: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L90-L90)

### particula.equilibria.equilibria_strategies.MixtureEquilibriumResult.alpha_phase

*attribute* · *instance attribute*

```python
alpha_phase: PhaseConcentrations
```

Inherited from: `particula.equilibria.equilibria_strategies.EquilibriumResult`

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L70-L70)

### particula.equilibria.equilibria_strategies.MixtureEquilibriumResult.beta_phase

*attribute* · *instance attribute*

```python
beta_phase: Optional[PhaseConcentrations]
```

Inherited from: `particula.equilibria.equilibria_strategies.EquilibriumResult`

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L71-L71)

### particula.equilibria.equilibria_strategies.MixtureEquilibriumResult.error

*attribute* · *instance attribute*

```python
error: float
```

Inherited from: `particula.equilibria.equilibria_strategies.EquilibriumResult`

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L74-L74)

### particula.equilibria.equilibria_strategies.MixtureEquilibriumResult.partition_coefficients

*attribute* · *instance attribute*

```python
partition_coefficients: NDArray[np.float64]
```

Inherited from: `particula.equilibria.equilibria_strategies.EquilibriumResult`

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L72-L72)

### particula.equilibria.equilibria_strategies.MixtureEquilibriumResult.water_content

*attribute* · *instance attribute*

```python
water_content: tuple[float, float]
```

Inherited from: `particula.equilibria.equilibria_strategies.EquilibriumResult`

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L73-L73)

### particula.equilibria.equilibria_strategies.MixtureEquilibriumResult.__init__

*method*

```python
def __init__(alpha_phase: PhaseConcentrations, beta_phase: Optional[PhaseConcentrations], partition_coefficients: NDArray[np.float64], water_content: tuple[float, float], error: float, liquids: object | None, gas_concentrations: NDArray[np.float64], relative_humidity: float, water_exchanged: float, vapor_residual: float, solid_liquid: object | None, phase_component_names: tuple[str, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L0-L0)

## particula.equilibria.equilibria_strategies.PhaseConcentrations

*class* · *dataclass*

```python
class PhaseConcentrations
```

Concentrations in a single phase.

**Attributes**

- `species_concentrations` (`NDArray[np.float64]`) — Species concentrations (organic + aqueous) in the phase [µg/m³].
- `water_concentration` (`float`) — Total aqueous concentration in the phase [µg/m³].
- `total_concentration` (`float`) — Total concentration (organic + water) [µg/m³].

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L41-L54)

### particula.equilibria.equilibria_strategies.PhaseConcentrations.species_concentrations

*attribute* · *instance attribute*

```python
species_concentrations: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L52-L52)

### particula.equilibria.equilibria_strategies.PhaseConcentrations.total_concentration

*attribute* · *instance attribute*

```python
total_concentration: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L54-L54)

### particula.equilibria.equilibria_strategies.PhaseConcentrations.water_concentration

*attribute* · *instance attribute*

```python
water_concentration: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L53-L53)

### particula.equilibria.equilibria_strategies.PhaseConcentrations.__init__

*method*

```python
def __init__(species_concentrations: NDArray[np.float64], water_concentration: float, total_concentration: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L0-L0)

## particula.equilibria.equilibria_strategies._validate_closed_species_reservoir

*function*

```python
def _validate_closed_species_reservoir(strategy: EquilibriaStrategy) -> None
```

Physical species inventories close the gas and condensed water budget.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L122-L125)
