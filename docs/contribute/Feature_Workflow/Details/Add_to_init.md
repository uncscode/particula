# Adding to `__init__.py`

A package export gives users a stable, shorter import. Decide which
namespace should support that name before editing an initializer.
A documented helper can remain available only from its defining module.

## Rules

For dilution, callers can import `DilutionStrategy` from
`particula.dynamics`. The lower-level `get_dilution_step` helper stays in
`particula.dynamics.dilution`. Both have names without a leading underscore.
Check the [supported interface](../../../guide/processes/dilution.md) and
nearby export tests before widening a package's public API.

## Steps

1. Locate the definition and the package that will expose it.
2. Import from the defining module inside the package initializer.
   For example, the existing group in `particula/dynamics/__init__.py`
   includes this import.

   ```python
   from particula.dynamics.dilution import DilutionStrategy
   ```

   Importing from `particula.dynamics` here would ask the package for a
   name while Python is still initializing it. Keep the import with its
   existing group. Check how that package builds `__all__`. In
   `particula.dynamics`, it collects names without a leading underscore.
3. In a fresh Python process, compare the public and defining imports
   and check that the lower-level helper stays out of the package.

   ```python
   import particula.dynamics as dynamics
   from particula.dynamics.dilution import DilutionStrategy

   assert dynamics.DilutionStrategy is DilutionStrategy
   assert "DilutionStrategy" in dynamics.__all__
   assert "get_dilution_step" not in dynamics.__all__
   assert not hasattr(dynamics, "get_dilution_step")
   ```

The identity check catches a name bound to the wrong implementation.
The last two assertions catch accidental exposure through the export
list or a package attribute. Add corresponding [tests](Add_Unit_Test.md)
for your change and run the owning suite. For dilution, run this from
the checkout root.

```bash
python -m pytest particula/dynamics/tests/dilution_exports_test.py -q -Werror
```
