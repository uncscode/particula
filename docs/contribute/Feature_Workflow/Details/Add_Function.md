# Add Functions

Put a calculation in a function when callers can provide the inputs and
use the result without creating a simulation. Keep file access, logging
configuration and changes to simulation state outside the calculation.

## Where

Look for the process that owns the equation. For example, the chamber
coefficient and concentration rate live together in
`particula/dynamics/dilution.py`. Their numerical tests live in
`particula/dynamics/tests/dilution_test.py`. Check the existing functions
before adding another way to calculate the same quantity.

## Checklist

Write down a case you can check by hand. A 30 L chamber exchanging
3 L/min takes 10 minutes to pass one chamber volume. Its dilution
coefficient should therefore be 1/600 s⁻¹. Convert the measurements
to SI units before calling the existing function.

```python
from math import isclose

from particula.dynamics import get_volume_dilution_coefficient

coefficient = get_volume_dilution_coefficient(
    volume=30e-3, input_flow_rate=3e-3 / 60
)
assert isclose(coefficient, 1 / 600, rel_tol=1e-12)
```

Using litres per minute directly with litres would give a coefficient
per minute. Reading that value as s⁻¹ would make the decay 60 times
too fast. Use the physical chamber volume even when the
[particle sample](../../../guide/processes/dilution.md#convert-a-chamber-flow-reading-to-a-dilution-coefficient)
represents less air.

## Steps

1. Type the inputs and return value. In the [docstring](../../Code_Specifications/Details/Function_docstring_format.md),
   specify units, supported shapes and whether inputs can broadcast.
2. Define the valid domain. Use `particula.util.validate_inputs` where
   its rules fit. Here the volume must be positive, the flow can be zero
   and both must be finite.
3. [Test](Add_Unit_Test.md) a known result, a boundary value and a
   rejected input. For arrays, verify the output shape and values.
4. Prefix a private helper with `_`. Decide separately whether an
   approved [package export](Add_to_init.md) is needed. If a simulation
   needs to retain configuration, see [Add Class](Add_Class.md).
