# Code Concepts

## Why read this?

Suppose a simulation predicts more collisions after you add turbulent
shear. To check the change, trace one pair of particle sizes from the
formula to the population update. Start in `particula/dynamics/coagulation/`
in a [development checkout](../setup.md).

1. In `turbulent_shear_kernel.py`, check the units at the function boundary.
   The function takes radii and uses diameters in the formula. Passing
   diameters as radii multiplies the shear kernel by eight. Try the
   [two-radius calculation](design-patterns.md) before changing a strategy.
2. In `coagulation_strategy/turbulent_shear_coagulation_strategy.py`, follow
   `kernel` to see which quantities come from the population and which
   come from the strategy. Compare the same radii at the same temperature,
   dissipation and fluid density.
3. If the pair values agree, check how the
   [population is represented](../../guide/processes/coagulation.md#native-kernel-and-rate-contract).
   A bin count and a density per metre of radius need different operations
   to recover total number. Compare that total before and after a step.

## Quick tour

| Topic | Start here | One–line takeaway |
|-------|------------|-------------------|
| Reviewing a change | [WARMED principle](warmed-principle.md) | Decide which physical and numerical checks a patch needs. |
| Choosing an interface | [Design patterns](design-patterns.md) | Evaluate one formula or combine multiple collision mechanisms. |
| Configuring a process | [Object-oriented patterns](object-oriented-patterns.md) | Separate construction checks from checks on the active population. |

## Naming rules (TL;DR)

- Functions that _return a value_ → `get_<quantity>()`  
- Classes that _encapsulate a pattern_ → `<Descriptor><PatternName>`  

Check the package's `__init__.py` before copying an import. For example,
`par.dynamics` exposes the shear helper that takes system state. The
version that takes kinematic viscosity directly lives in
`particula.dynamics.coagulation.turbulent_shear_kernel`.
