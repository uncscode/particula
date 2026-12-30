# particula.equilibria.partitioning

*module*

Equilibrium calculations for the particula thermodynamic model.

This module provides utilities to solve liquid-vapor partitioning using
activity coefficients and water activity. The implementation follows
Google-style documentation, explicit type hints, and small helpers to
improve readability and testability.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L1-L1)

## particula.equilibria.partitioning.PhaseOutput

*attribute* · *module attribute*

```python
PhaseOutput = tuple[NDArray[np.float64], NDArray[np.float64], float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L26-L26)

## particula.equilibria.partitioning.SystemOutput

*attribute* · *module attribute*

```python
SystemOutput = tuple[float, float, NDArray[np.float64], float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L27-L27)

## particula.equilibria.partitioning._balance_errors

*function*

```python
def _balance_errors() -> Iterator[None]
```

Report overflow consistently at both public entry points.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L30-L37)

## particula.equilibria.partitioning._calculate_alpha_phase

*function*

```python
def _calculate_alpha_phase(c_j_liquid: NDArray[np.float64], q_ab: NDArray[np.float64], mass_fraction_water_ab: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float, NDArray[np.float64]]
```

Wrapper to compute alpha-phase concentrations.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L88-L102)

## particula.equilibria.partitioning._calculate_beta_phase

*function*

```python
def _calculate_beta_phase(c_j_liquid: NDArray[np.float64], q_ab: NDArray[np.float64], mass_fraction_water_ab: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float, NDArray[np.float64]]
```

Wrapper to compute beta-phase concentrations.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L105-L119)

## particula.equilibria.partitioning._calculate_phase

*function*

```python
def _calculate_phase(c_j_liquid: NDArray[np.float64], q_phase: NDArray[np.float64], mass_fraction_water_phase: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float, NDArray[np.float64]]
```

Compute phase concentrations, aqueous content, and totals.

**Parameters**

- `c_j_liquid` (`NDArray[np.float64]`) — Liquid phase concentrations per species [µg/m³].
- `q_phase` (`NDArray[np.float64]`) — Phase fraction for the target phase (q_α or q_β) [-].
- `mass_fraction_water_phase` (`NDArray[np.float64]`) — Mass fraction of water per species in the target phase [-].

**Returns**

- (`NDArray[np.float64]`) — Tuple containing:
- `c_j_phase` (`NDArray[np.float64]`) — Organic concentrations per species in the phase [µg/m³].
- `c_j_aq_phase` (`float`) — Aqueous concentrations per species in the phase [µg/m³].
- `c_phase_total` (`float`) — Total concentration (organic + water) in the phase [µg/m³].
- `c_aq_total` (`NDArray[np.float64]`) — Total aqueous concentration in the phase [µg/m³].
- `denominator` (`tuple[NDArray[np.float64], NDArray[np.float64], float, float, NDArray[np.float64]]`) — Denominator ``(1 - mass_fraction_water)`` inverse with zero-fill when the mass fraction is one.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L40-L85)

## particula.equilibria.partitioning._coupled_phase_moles

*function*

```python
def _coupled_phase_moles(available: NDArray[np.float64], volatility: NDArray[np.float64]) -> NDArray[np.float64]
```

Bracket the beta-to-alpha ratio inside the alpha balance.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L485-L532)

## particula.equilibria.partitioning._molar_saturation

*function*

```python
def _molar_saturation(dry: NDArray[np.float64], gamma: NDArray[np.float64], molar_mass: NDArray[np.float64], allocation: NDArray[np.float64] | None = None) -> NDArray[np.float64]
```

Convert activity-weighted saturation to µmol/m³ with optional split.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L122-L141)

## particula.equilibria.partitioning._partition_fractions

*function*

```python
def _partition_fractions(volatility: NDArray[np.float64], moles: NDArray[np.float64]) -> NDArray[np.float64]
```

Evaluate the allocation-weighted vapor/liquid ratio in each phase.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L161-L179)

## particula.equilibria.partitioning._phase_properties

*function*

```python
def _phase_properties(water_activity_desired: NDArray[np.float64] | float, molar_mass: NDArray[np.float64], oxygen2carbon: NDArray[np.float64], density: NDArray[np.float64], *, inventory: NDArray[np.float64] | None = None) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
```

Evaluate every binary, crediting only species in the mass balance.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L761-L852)

## particula.equilibria.partitioning._positive_root

*function*

```python
def _positive_root(balance: Callable[[float], float], upper: float) -> float
```

Solve a decreasing, divided mole balance, including extinction.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L339-L358)

## particula.equilibria.partitioning._single_phase_moles

*function*

```python
def _single_phase_moles(available: NDArray[np.float64], volatility: NDArray[np.float64]) -> float
```

Solve sum(available / (moles + volatility)) = 1 for one liquid.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L361-L388)

## particula.equilibria.partitioning._single_vapor_moles

*function*

```python
def _single_vapor_moles(seed: NDArray[np.float64], available: NDArray[np.float64], vapor_limit: NDArray[np.float64], inventory: float) -> NDArray[np.float64]
```

Solve for one volatile fraction with any number of seed species.

Each phase's vapor contribution [µg/m³] is its seed-free limit
times the fraction of moles supplied by the volatile and its water.
Subtract the limits first to preserve trace
seed at exact saturation, where the two large terms cancel.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L391-L419)

## particula.equilibria.partitioning._solve_phase_moles

*function*

```python
def _solve_phase_moles(available: NDArray[np.float64], volatility: NDArray[np.float64], inventory: NDArray[np.float64], dry: NDArray[np.float64], molar_mass: NDArray[np.float64], gamma: NDArray[np.float64], allocation: NDArray[np.float64], hydration: NDArray[np.float64]) -> NDArray[np.float64]
```

Find the largest fixed point in liquid µmol/m³, including water.

With a, b the fully condensed contributions and u, v the volatility
terms, each fraction is 1 / (1 + u/A + v/B) for phase totals A, B.
Divide each balance by its own total to remove the trivial zero root.
For fixed A, solve sum(b / (v + (u + A) * B/A)) = 1. As A grows,
B/A can only decrease, so sum(a / (A + u + v / (B/A))) decreases.
The right limits at zero distinguish extinction from a positive root.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L422-L482)

## particula.equilibria.partitioning._volatility_terms

*function*

```python
def _volatility_terms(c_star_j_dry: NDArray[np.float64], molar_mass: NDArray[np.float64], gamma_organic_ab: NDArray[np.float64], q_ab: NDArray[np.float64]) -> NDArray[np.float64]
```

Return phase contributions to the vapor/liquid ratio [µmol/m³].

One allocation factor sets the solute mole fraction, the other
weights the phase-specific vapor concentrations. The common total
liquid mass cancels before division by each phase's molar amount.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L144-L158)

## particula.equilibria.partitioning.get_properties_for_liquid_vapor_partitioning

*function*

```python
def get_properties_for_liquid_vapor_partitioning(water_activity_desired: NDArray[np.float64] | float, molar_mass: NDArray[np.float64], oxygen2carbon: NDArray[np.float64], density: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
```

Get activity and phase properties for liquid-vapor partitioning.

**Parameters**

- `water_activity_desired` (`NDArray[np.float64] | float`) — Target water activity in [0, 1], scalar or array of length n for species broadcast.
- `molar_mass` (`NDArray[np.float64]`) — Species molar masses [g/mol], shape (n,).
- `oxygen2carbon` (`NDArray[np.float64]`) — Oxygen-to-carbon ratios [-], shape (n,).
- `density` (`NDArray[np.float64]`) — Species densities [kg/m³], shape (n,).

**Returns**

- (`NDArray[np.float64]`) — Tuple ``(gamma_organic_ab, mass_fraction_water_ab, q_ab)`` each shaped
- (`NDArray[np.float64]`) — (n, 2). ``gamma_organic_ab[:, 1]`` and ``mass_fraction_water_ab[:, 1]``
- (`NDArray[np.float64]`) — are zero-filled when the beta phase is absent. For a split curve,
- (`tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]`) — a branch outside its sampled range has zero allocation and its
- (`tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]`) — endpoint properties do not contribute to the liquid inventory.

**Raises**

- `ValueError` — If input lengths are inconsistent, water activity cannot
be broadcast to the species dimension, or a target is outside
[0, 1] or cannot be resolved between BAT interpolation ranges.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L729-L758)

## particula.equilibria.partitioning.liquid_vapor_obj_function

*function*

```python
def liquid_vapor_obj_function(e_j_partition_guess: NDArray[np.float64], c_star_j_dry: NDArray[np.float64], concentration_organic_matter: NDArray[np.float64], gamma_organic_ab: NDArray[np.float64], mass_fraction_water_ab: NDArray[np.float64], q_ab: NDArray[np.float64], molar_mass: NDArray[np.float64], *, error_only: bool = True) -> float | tuple[PhaseOutput, PhaseOutput, SystemOutput]
```

Objective function for liquid-vapor partitioning.

**Parameters**

- `e_j_partition_guess` (`NDArray[np.float64]`) — Partition coefficient guess per species [-].
- `c_star_j_dry` (`NDArray[np.float64]`) — Pure-liquid saturation concentrations [µg/m³]. The function applies activity coefficients and molar masses.
- `concentration_organic_matter` (`NDArray[np.float64]`) — Total organic mass concentration per species, gas plus condensed [µg/m³].
- `gamma_organic_ab` (`NDArray[np.float64]`) — Activity coefficients (shape: (n, 2)) [-].
- `mass_fraction_water_ab` (`NDArray[np.float64]`) — Water mass fractions (shape: (n, 2)) [-].
- `q_ab` (`NDArray[np.float64]`) — Phase fractions for alpha/beta (shape: (n, 2)) [-].
- `molar_mass` (`NDArray[np.float64]`) — Species molar masses [g/mol].
- `error_only` (`bool`) (default: `True`) — Whether to return only the scalar error (True) or detailed phase/system outputs (False).

**Returns**

- (`float | tuple[PhaseOutput, PhaseOutput, SystemOutput]`) — If ``error_only`` is True, a scalar error. Otherwise, a tuple:
- (`float | tuple[PhaseOutput, PhaseOutput, SystemOutput]`) — ``(alpha_phase_output, beta_phase_output, system_output)`` where each
- (`float | tuple[PhaseOutput, PhaseOutput, SystemOutput]`) — phase output is ``(c_j_liquid, c_j_aq, c_liquid_total, c_aq_total)`` and
- (`float | tuple[PhaseOutput, PhaseOutput, SystemOutput]`) — ``system_output`` is ``(c_liquid_total, c_liquid_total_water,
- (`float | tuple[PhaseOutput, PhaseOutput, SystemOutput]`) — e_j_partition_new, error_out)``. The phase ``c_liquid_total`` includes
- (`float | tuple[PhaseOutput, PhaseOutput, SystemOutput]`) — water. The system ``c_liquid_total`` is condensed organic mass only.

**Raises**

- `ValueError` — If input shapes are incompatible.
- `RuntimeError` — If a balance term or the residual overflows.

**Examples**

```pycon
>>> import numpy as np
>>> from particula.equilibria import partitioning
>>> guess = np.full(3, 0.5)
>>> c_star = np.array([1e-3, 1e-2, 1e-1])
>>> c_om = np.array([1.0, 2.0, 3.0])
>>> gamma = np.ones((3, 2))
>>> mf_water = np.zeros((3, 2))
>>> q = np.full((3, 2), 0.5)
>>> molar_mass = np.full(3, 200.0)
>>> partitioning.liquid_vapor_obj_function(
...     guess, c_star, c_om, gamma, mf_water, q, molar_mass
... ) > 0
True
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L210-L336)

## particula.equilibria.partitioning.liquid_vapor_partitioning

*function*

```python
def liquid_vapor_partitioning(c_star_j_dry: NDArray[np.float64], concentration_organic_matter: NDArray[np.float64], molar_mass: NDArray[np.float64], gamma_organic_ab: NDArray[np.float64], mass_fraction_water_ab: NDArray[np.float64], q_ab: NDArray[np.float64], partition_coefficient_guess: NDArray[np.float64] | None = None) -> tuple[PhaseOutput, PhaseOutput, SystemOutput, OptimizeResult]
```

Thermodynamic equilibrium between liquid and vapor phases.

Under explicit citation collection this solve records the organic
balance and any Brent root searches. Supplying phase properties does
not identify the model that produced them. Collect the property query
separately or use the built-in BAT strategy to include that calculation.

**Parameters**

- `c_star_j_dry` (`NDArray[np.float64]`) — Pure-liquid saturation concentrations [µg/m³], shape (n,). The solver applies activity coefficients and molar masses.
- `concentration_organic_matter` (`NDArray[np.float64]`) — Total organic mass concentration per species, gas plus condensed [µg/m³], shape (n,).
- `molar_mass` (`NDArray[np.float64]`) — Species molar masses [g/mol], shape (n,).
- `gamma_organic_ab` (`NDArray[np.float64]`) — Activity coefficients, shape (n, 2) [-].
- `mass_fraction_water_ab` (`NDArray[np.float64]`) — Water mass fractions, shape (n, 2) [-].
- `q_ab` (`NDArray[np.float64]`) — Phase fractions for alpha/beta, shape (n, 2) [-].
- `partition_coefficient_guess` (`NDArray[np.float64] | None`) (default: `None`) — Optional length-n array retained for compatibility. The bracketed solve needs no initial guess.

**Returns**

- (`PhaseOutput`) — Tuple ``(alpha, beta, system, fit_result)`` where ``alpha`` and ``beta``
- (`PhaseOutput`) — are phase outputs from :func:`liquid_vapor_obj_function`, ``system``
- (`SystemOutput`) — contains aggregate system values, and ``fit_result`` is the SciPy
- (`OptimizeResult`) — OptimizeResult with the balanced coefficients and squared residual.

**Raises**

- `ValueError` — If array lengths are inconsistent or guess length mismatches
the number of species, or phase properties are invalid.
- `RuntimeError` — If the liquid mole or organic mass balances fail.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/partitioning.py#L535-L726)
