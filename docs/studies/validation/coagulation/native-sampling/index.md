# Native coagulation sampling

Two particles can collide only if the sampler makes them available to
each other. Choose the comparison that matches what a record represents.

Use the [kernel matrix](kernel-matrix.md) to check whether your sampler
can evaluate the requested encounter law as particle properties change.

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

For high rates, compare [multiple collection and grouped collisions](collection.md)
against individual drops before choosing a step or batch cap.

## GPU benchmark for super-droplet scoring

The packed CUDA scorer processed **35,840,001 bootstrap draws in
2 h 31 min 35 s** on one NVIDIA GeForce RTX 5060, averaging **3,940 draws/s**.
Use this rate to budget the scoring step for similarly sized dense inputs.
The run used synthetic data and excluded trajectory generation, so it
cannot establish physical accuracy or the runtime of a full simulation.

The [packed scorer](https://github.com/uncscode/particula/blob/c3f147c02b738dbca3823bf7458c0cd4bc4e4976/studies/sd-g5/scoring_modes.md)
evaluated 896 contrasts using 220,575 reference rows and six groups of
128 rows each. After the first ten batches, the median time per full
128-draw batch was 32.38 ms and the 99th percentile was 32.71 ms.
The median fell by 0.11% from the first tenth of those batches to the last.

This single run on 23 December 2026 passed all 280,004 scoring checks.
The GPU monitor found no other CUDA process in 1,803 samples. Brief
overlap between samples remains possible. The scoring time excludes
the idle checks, warmup and final audit.

## Studies

<!-- STUDY_LIST_START -->
- [Coagulation kernel support and first-jump validation](kernel-matrix.md)
- [Fixed steps for super-droplet coagulation](super-droplet-refinement.md)
- [Multiple collection and the large-drop tail](resident_super_droplets.py)
- [Native coagulation work budgets](scalable_coagulation.py)
- [Super-droplet timestep refinement](super-droplet.md)
- [When grouping collisions changes the large-drop tail](collection.md)
<!-- STUDY_LIST_END -->
