# Docstring Specification: Python Classes, Attributes, and Methods

Explain what the object remembers between calls and what belongs to the
caller. For example, a dilution strategy stores a coefficient. The caller
supplies the aerosol to inspect or advance.

## Describe construction and stored values

Use `Args:` for constructor inputs and `Attributes:` for public state a
caller can inspect later. A constructor may validate or transform a value
before storing it. For `particula.dynamics.DilutionStrategy`, the class
docstring could read as follows.

```text
"""Apply one chamber dilution coefficient to a supplied aerosol.

Args:
    coefficient: Finite, nonnegative scalar dilution coefficient in s⁻¹.

Attributes:
    coefficient: Validated coefficient used for rate and step calculations.
"""
```

Check that the attribute name and units match the object. In a
[development environment](../../setup.md), construct a strategy for a
600 s residence time and inspect it before supplying any aerosol.

```python
from particula.dynamics import DilutionStrategy

strategy = DilutionStrategy(coefficient=1 / 600)
assert strategy.coefficient == 1 / 600
```

## Explain what a method changes

A reader can call `rate(aerosol)` to inspect particle-number rates
without advancing time. Calling `step` changes the supplied aerosol.
Put that distinction on the method where the reader makes the choice.
For example, the following text describes `DilutionStrategy.step`.

```text
"""Dilute particles and gas in place for one time interval.

Args:
    aerosol: Aerosol whose particle population and gas concentrations change.
    time_step: Finite, nonnegative elapsed time in seconds.

Returns:
    The same aerosol instance with the updated state.

Raises:
    TypeError: The time step is nonnumeric.
    ValueError: The time step is negative, nonfinite or nonscalar,
        or the aerosol state cannot be safely updated.
"""
```

## Final Checklist

Use the [chamber setup](../../../guide/processes/dilution.md#convert-a-chamber-flow-reading-to-a-dilution-coefficient)
through the line that constructs `strategy`. Pause before creating the
runnable. Check the strategy directly on that fresh state.

```python
before = aerosol.particles.population.copy()
strategy.rate(aerosol)
np.testing.assert_array_equal(aerosol.particles.population, before)
result = strategy.step(aerosol, time_step=600.0)
assert result is aerosol
np.testing.assert_allclose(result.particles.population, before * np.exp(-1))
```

The copy preserves the original counts. Keeping a second reference to
`aerosol` would expose the updated values through both names. Check that
your [class tests](../../Feature_Workflow/Details/Add_Unit_Test.md) cover
both object identity and the expected change in values.
