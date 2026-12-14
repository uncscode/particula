# Docstring Specification: Python Functions

Write for someone deciding whether a function accepts their data and
what they can do with the result. Start with the signature and read the
validation and return paths. A type annotation alone cannot tell a reader
whether a zero is meaningful or which units to pass.

## Describe the inputs and result

For `particula.dynamics.get_volume_dilution_coefficient`, zero inlet flow
stops dilution. Zero chamber volume makes the ratio undefined. This
example shows how to document that distinction inside the function.

```text
"""Calculate the chamber dilution coefficient from inlet flow and volume.

Divide the inlet flow by the well-mixed chamber volume. Inputs are
broadcast together and remain unchanged.

Args:
    volume: Finite chamber volume in m³, strictly positive.
    input_flow_rate: Finite inlet flow in m³/s, zero or greater.

Returns:
    Coefficient in s⁻¹. Scalar inputs give a scalar. With an array
    input, the result has the broadcast shape.

Raises:
    TypeError: An input is missing (None) or nonnumeric.
    ValueError: A value is outside its domain, the shapes cannot
        broadcast or the result is nonfinite.
"""
```

Keep the exact keyword names and order in `Args:`. For multidimensional
data, give the meaning of each axis. If a function writes into an input
array, name that array and describe what changes.

## Check a numerical example

A flow of 3 L/min replaces one 30 L chamber volume in 600 s. With the
same flow, doubling the volume doubles the residence time. Check both
cases in one call using the [development environment](../../setup.md).

```python
import numpy as np
from particula.dynamics import get_volume_dilution_coefficient

coefficients = get_volume_dilution_coefficient(
    volume=np.array([0.030, 0.060]), input_flow_rate=5e-5
)
assert coefficients.shape == (2,)
np.testing.assert_allclose(coefficients, [1 / 600, 1 / 1200], atol=0, rtol=1e-12)
```

The scalar flow applies to both chambers. The two expected coefficients
are reciprocals of the residence times, in s⁻¹. A scalar result would
lose that distinction. Keep a short verified call in `Examples:` when it
helps explain usage. Put longer calculations and the assumptions behind
them in the [process guide](../../../guide/processes/dilution.md).

## Final Checklist

Read the docstring beside the [tests](../../Feature_Workflow/Details/Add_Unit_Test.md).
Can a caller choose valid inputs, predict the output shape and units, and
recognize the documented failures? Cite a primary source when explaining
a published model. Omit sections that add no information.
