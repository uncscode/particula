# particula.dynamics.coagulation.statistical_kernel

*module*

Evaluate native material encounter laws on wet statistical member states.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_kernel.py#L1-L1)

## particula.dynamics.coagulation.statistical_kernel._eligible_kernel

*function*

```python
def _eligible_kernel(strategy, members, temperature, pressure, excluded_groups, *, algorithm_mode='optimized')
```

Evaluate dispersion only for physically possible weighted encounters.

Other material laws retain the complete parcel for density-dependent terms.
A combined kernel can contain a nested dispersion strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_kernel.py#L36-L91)

## particula.dynamics.coagulation.statistical_kernel._get_weighted_rates

*function*

```python
def _get_weighted_rates(kernel, first_weight, second_weight)
```

Multiply encounter rates by two nonnegative weights without squaring.

**Parameters**

- `kernel` — Pair encounter rates (m³/s), optionally finite-count corrected.
- `first_weight` — Scaled weights of the first cohorts or bins.
- `second_weight` — Scaled weights of the second cohorts or bins.

**Returns**

- Weighted pair rates. Multiplication starts with the factor that offsets
- the kernel's scale when weights differ greatly in magnitude.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_kernel.py#L158-L177)

## particula.dynamics.coagulation.statistical_kernel.get_statistical_kernel

*function*

```python
def get_statistical_kernel(strategy, member_mass, density, charge, temperature, pressure, *, excluded_groups=None, algorithm_mode='optimized')
```

Return the square encounter matrix for a parcel's wet member states.

**Parameters**

- `strategy` — Native particle-resolved coagulation kernel or combination.
- `member_mass` — Nonnegative wet component masses (kg/member), with shape (members, materials). Every supplied member must be occupied.
- `density` — Positive material densities (kg/m³) in component order.
- `charge` — Signed elementary charge per member in the same order as rows.
- `temperature` — Parcel temperature (K).
- `pressure` — Parcel pressure (Pa).
- `excluded_groups` (default: `None`) — Optional subgroup index per cohort, with -1 for unrestricted cohorts. A nonnegative index identifies subgroups with at most one physical member. Dispersion skips the undefined self encounters within such subgroups.
- `algorithm_mode` (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default) or ``"reference"``.

**Returns**

- Pair encounter rates (m³/s), including equal-state encounters.
- Counts and volume are applied separately by the event sampler.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_kernel.py#L94-L155)

## particula.dynamics.coagulation.statistical_kernel.validate_statistical_kernel_strategy

*function*

```python
def validate_statistical_kernel_strategy(strategy: coagulation_strategy_abc.CoagulationStrategyABC) -> None
```

Check the encounter law and its controls even in an empty parcel.

**Parameters**

- `strategy` (`coagulation_strategy_abc.CoagulationStrategyABC`) — Native coagulation strategy used only for its material law.

**Raises**

- `TypeError` — If the supplied object is not a coagulation strategy.
- `ValueError` — If its distribution mode, child laws or controls disagree.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/statistical_kernel.py#L15-L33)
