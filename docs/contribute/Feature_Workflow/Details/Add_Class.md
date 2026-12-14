# Add Class

A function can compute a chamber coefficient once. A simulation needs to
reuse it across many time steps. Put the reusable configuration and the
operations that depend on it together. Check for an existing strategy
that already owns those operations before introducing a class.

## Choose a base

| Need | Starting point |
| --- | --- |
| A value calculated entirely from arguments | Keep a [function](Add_Function.md). |
| A group of related fields | A dataclass generates an initializer. Use `frozen=True` to prevent normal field reassignment. Mutable objects stored in those fields can still change. |
| A choice among interchangeable models | Follow the existing [strategy interface](../../architecture/object-oriented-patterns.md) for that process. |
| A separate sequence of parameter setters and validation before construction | Follow an existing builder in the module and its `BuilderABC` contract. |

## Required Sections

Describe construction, public attributes and the effects of each method
in the [class and method docstrings](../../Code_Specifications/Details/Class_docstring_format.md).
Type the public interface. Keep the calculation in a testable function
when it can also be used on its own.

## Steps

Trace the existing dilution implementation in `particula/dynamics/dilution.py`.
The strategy stores a finite, nonnegative coefficient in s⁻¹. Construct
it once for a 600 s residence time.

```python
from particula.dynamics import DilutionStrategy

strategy = DilutionStrategy(coefficient=1 / 600)
```

The caller supplies the aerosol when invoking a method. This separation
suggests three [tests](Add_Unit_Test.md) for a new strategy.

1. Check construction with a valid value and a rejected value. For
   dilution, zero is valid and a negative coefficient raises `ValueError`.
2. Check an inspection method against a copy of the initial state.
   `strategy.rate(aerosol)` reads particle concentrations without
   advancing the aerosol.
3. Check the update and its return value separately. After a 600 s
   `step` in the [well-mixed chamber](../../../guide/processes/dilution.md#convert-a-chamber-flow-reading-to-a-dilution-coefficient),
   the same aerosol object holds about 36.8% of the original particle
   counts and gas concentrations.

Review the [package import path](Add_to_init.md) separately. A class
used only by the implementation can stay in its defining module.
