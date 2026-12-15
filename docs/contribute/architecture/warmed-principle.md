# WARMED Code

Use WARMED to review a scientific change. For example, if you speed up
the [shear kernel](design-patterns.md), a reviewer needs to check both the
formula and the behavior of the code that calls it.

| Letter | Focus | One–line guideline |
|--------|-------|--------------------|
| **W** | **Writing** | Write code that is direct, minimal, and fits the problem. |
| **A** | **Agreeing** | Discuss and settle on _how_ a feature is implemented **before** merging. |
| **R** | **Reading** | Code and variable names must explain themselves; comments fill the gaps, not the voids. |
| **M** | **Modifying** | Keep a change to the collision formula separate from how a population advances. |
| **E** | **Executing** | Vectorize independent pair calculations. Preserve the order of updates that depend on one another. |
| **D** | **Debugging** | Reproduce the smallest failure and test the expected value or exception. |

See Casey Muratori’s [Where Does Bad Code Come From?](https://youtu.be/7YpFGkG-u1w?si=ihTtVUKebJ1zJ2yy) talk for a deep dive into the WARMED principles.

## Why WARMED instead of CLEAN?

A shorter function can still hide a unit error. In the shear kernel, name
the input `particle_radius` and keep the conversion to diameter visible
beside the formula. A reviewer can then check the factor of two without
following the whole simulation. Keep the original expression available
when adding an [optimized algorithm](design-patterns.md#algorithm-modes-algorithm_mode).

See Casey Muratori’s ["Clean" Code, Horrible Performance](https://youtu.be/tD5NrevFtbU?si=ZJBEnhqVGYqAerXM) talk for a deep dive into why CLEAN runs into problems.

## Practical safeguards already in place

The shear builder checks the supplied inputs in stages. For example,
`set_turbulent_dissipation` rejects a negative value. Omitting fluid density
instead leaves the builder incomplete until `build()` checks for missing
parameters. A successful build still leaves the strategy to check that the
population matches its distribution type.

## Where WARMED shows up in the repo

From the [checkout root](../setup.md), run the tests for each stage
separately if you need to isolate a failure. The first file exercises the
calculation, the second checks configuration and the third exercises the
strategy.

```bash
python -m pytest -q -Werror --no-cov \
  particula/dynamics/coagulation/tests/turbulent_shear_kernel_test.py \
  particula/dynamics/coagulation/coagulation_builder/tests/turbulent_shear_coagulation_builder_test.py \
  particula/dynamics/coagulation/coagulation_strategy/tests/turbulent_shear_coagulation_strategy_test.py
```

For a formula change, check an absolute value as well as symmetry and
scaling. Doubling every input radius by mistake still gives a symmetric
matrix with the correct ratios. The 100 nm pair in the
[worked calculation](design-patterns.md) would then give about
2.14 × 10⁻¹⁸ m³/s instead of 2.67 × 10⁻¹⁹ m³/s.
