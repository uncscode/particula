# Coagulation

A collision merges two particles into one. In a closed box that lowers
the number concentration while preserving the material. Choose a check
based on which part of the calculation you want to isolate.

- To test how a size distribution evolves, start with the
  [constant-kernel reference](../../../validation/material-properties/process-references.md#constant-kernel-coagulation).
  Giving every pair the same rate lets you check both the total number
  and the shape of the distribution against an exact solution.
- To see how bin totals and radius densities change under Brownian
  coagulation, compare the [matched populations](kernel-functions/coagulation_basic_3_compared.py).
  For a prescribed size–charge relation, use the
  [charged pair maps](charged-particles/index.md).
- To check a single merger, follow the
  [two-particle replay](../../../validation/coagulation/brownian-kernel/index.md#same-bin-sampling-and-mass-loss).
  Count distinct partners and weight each surviving mass by the number
  of particles it represents.

The [population tutorials](../../../tutorials/coagulation-populations/index.md)
show how to recover number concentration from each representation.

<!-- STUDY_LIST_START -->
- [Charged particles](charged-particles/index.md)
- [How did a particle reach 5 nm?](diameter_crossings.py)
- [Kernel functions](kernel-functions/index.md)
<!-- STUDY_LIST_END -->
