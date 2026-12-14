# Add Unit Tests

For each public function or class, check a known result and an edge
case or failure. For a bug fix, run the regression test before editing
the implementation so you can see it fail for the expected reason.

## Location

Place tests in the `tests/` folder beside the implementation. For
`particula/dynamics/dilution.py`, extend
`particula/dynamics/tests/dilution_test.py`. To try the following examples
without editing existing tests, save both blocks in a new
`chamber_test.py` at the checkout root. Use the active
[development environment](../../setup.md).

## Template for Functions

A chamber exchanges one volume in ten minutes. That gives an independent
expected coefficient in s⁻¹. The second test distinguishes zero flow
from a chamber with no volume.

```python
"""Check chamber dilution against known physical limits."""

import math

import pytest

from particula.dynamics import DilutionStrategy, get_volume_dilution_coefficient


def test_exchange_time():
    """A 30 L chamber at 3 L/min has a residence time of 600 s."""
    value = get_volume_dilution_coefficient(0.030, 5e-5)
    assert math.isclose(value, 1 / 600, rel_tol=1e-12)


def test_zero_limits():
    """Zero flow is valid, but volume must be positive."""
    assert get_volume_dilution_coefficient(0.030, 0.0) == 0.0
    with pytest.raises(ValueError, match="volume"):
        get_volume_dilution_coefficient(0.0, 5e-5)
```

## Template for Classes

Append these tests to the same file. Check the configuration a valid
instance stores and isolate the invalid call inside `pytest.raises`.

```python
def test_stored_coefficient():
    """The strategy retains the supplied coefficient in inverse seconds."""
    strategy = DilutionStrategy(coefficient=0.25)
    assert strategy.coefficient == 0.25


def test_negative_coefficient():
    """A negative loss coefficient is invalid."""
    with pytest.raises(ValueError, match="coefficient"):
        DilutionStrategy(coefficient=-0.25)
```

For methods that mutate state, also [check the values before and after a step](../../Code_Specifications/Details/Class_docstring_format.md#final-checklist).
Copy arrays before the call so the expected values cannot change with
the implementation.

## Run locally

From the repository root, run the practice file explicitly.

```bash
python -m pytest chamber_test.py -q -Werror --no-cov
```

Expect four passes. Keep permanent tests alongside their implementation.
A bare `pytest` starts in `particula/` and skips the wall-loss test
directory during recursive collection. Choose explicit paths for other
suites.

| Change | Command |
| --- | --- |
| Dilution calculation | `python -m pytest particula/dynamics/tests/dilution_test.py -q -Werror --no-cov` |
| Wall loss | `python -m pytest particula/dynamics/tests/wall_loss_strategies_test.py particula/dynamics/wall_loss/tests -Werror` |
| Examples or public snippets | `python -m pytest examples_tests -q -Werror` |
| Repository tooling | `python -m pytest scripts/tests -q -Werror` |

Use [full-package coverage](../../CONTRIBUTING.md#5-common-commands)
for a repository-wide percentage. A focused run answers only the
question covered by the selected tests.
