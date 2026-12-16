# Native coagulation sampling

Two particles can collide only if the sampler makes them available to
each other. Choose the comparison that matches what a record represents.

For **one particle per record**, the [work budget study](scalable_coagulation.py)
reports scheduled trials, attempted trials and accepted collisions on Warp CPU.
The [Gillespie comparison](convergence.md) tests CUDA trajectories against
a continuous-time CPU reference.

For **many identical particles per record**, the
[CPU timestep study](super-droplet.md) separates the effect of missing
partners within a record from the effect of stepping too far. Its
[archived protocol](super-droplet-protocol.md) records the original design.
The [fixed-step comparison](super-droplet-refinement.md) tests shorter
steps at a common admission guard with a fresh ensemble.
Read the [Brownian correction](super-droplet.md#brownian-correction) before
using any part of the proposed follow-up.

## Studies

<!-- STUDY_LIST_START -->
- [Fixed steps for super-droplet coagulation](super-droplet-refinement.md)
- [Native coagulation work budgets](scalable_coagulation.py)
- [Super-droplet timestep refinement](super-droplet.md)
<!-- STUDY_LIST_END -->
