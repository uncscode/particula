# Feature Workflow

Start with the behavior a user should be able to verify. For a bug fix,
write down the smallest input that reproduces the problem. For a new
model, identify the physical prediction and a reference value before
choosing an interface.

| Change | Where to start | What a reviewer can check |
| --- | --- | --- |
| Incorrect result in an existing calculation | [Add a regression test](Details/Add_Unit_Test.md), then fix the owning function | The same input fails before the fix and passes afterward. |
| New physical relation | [Describe the theory](Details/Add_Theory.md) and [implement the calculation](Details/Add_Function.md) | Units, assumptions and a limiting case agree with the reference. |
| New behavior in a simulation | [Choose a class or extend an existing one](Details/Add_Class.md) | A step updates the intended state and preserves unrelated values. |
| New public import | [Check the package exports](Details/Add_to_init.md) | The documented import resolves to the tested implementation. |
| Usage example for existing behavior | [Add an example](Details/Add_Example.md) | Readers can reproduce and interpret the saved result. |

## Full Workflow

For a substantial feature, open a [GitHub Discussion](https://github.com/uncscode/particula/discussions)
with the use case, references, proposed interface and a way to check the
result. Agree on the scope with maintainers. Follow
[Contributor Setup](../setup.md) and [create a branch](../CONTRIBUTING.md#3-github-flow).

Consider a clean-air flush of a well-mixed chamber. The calculation
and the simulation answer different questions.

1. How fast does the chamber exchange air? A function returns the inlet
   flow divided by chamber volume. Test its units and the zero-flow limit.
2. How much aerosol remains? A strategy uses that coefficient to advance
   the state. Check the remaining fraction after one residence time.
3. How will users call it? Check the approved import path and show the
   [calculation and update together](../../guide/processes/dilution.md#convert-a-chamber-flow-reading-to-a-dilution-coefficient).

A correction to the flow conversion can stop at the existing function
and its tests if the interface and usage stay the same. In the pull
request, identify the case you checked, the expected result and which
tests you ran. Include updated guidance or saved results when the change
affects what readers see.
