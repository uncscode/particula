# Coagulation

Which part of the collision calculation are you checking? Start with the
first quantity that disagrees with your expectation. Each comparison below
holds a different part of the calculation fixed.

| What you observe | Where to look | What to compare |
| --- | --- | --- |
| A Brownian kernel differs by a factor of two | [Fuchs table reconstruction](brownian-kernel/index.md#reconstruct-fuchss-table) | For equal particles, the book reports the coefficient of number loss. Double it to compare with the pair kernel. |
| The event total looks right but mass disappears | [Two-particle replay](brownian-kernel/index.md#same-bin-sampling-and-mass-loss) | Hold the kernel constant and count distinct partners. Check the mass in each slot weighted by its represented count. |
| A CUDA interval takes several passes | [Adaptive trajectories](adaptive/trajectories.md) | Count accepted mergers separately from passes, then compare with the decrease in active particles for unit weights. |
| An admitted step gives a different answer from a finer step | [Gillespie reference](native-sampling/convergence.md) | Compare ensemble means and their combined sampling errors for the same initial population. |
| Splitting weighted records changes the answer | [Super-droplet timestep refinement](native-sampling/super-droplet.md) | Separate omitted encounters from step length and sampling uncertainty. |

For the [fixed-step follow-up](native-sampling/super-droplet-refinement.md),
compare the probability bound with the simultaneous error intervals.
The last comparison tests sampling and timestepping for a specified
collision law. To judge the physical model against measurements, use a
study of the relevant material and charge, such as the
[dispersion and dielectric capture comparisons](dispersion/index.md).

## Validation studies

<!-- STUDY_LIST_START -->
- [Adaptive cloud coagulation on CUDA](adaptive/adaptive_coagulation.py)
- [Brownian kernel and same-bin sampling validation](brownian-kernel/index.md)
- [Charged coagulation and atmospheric ion validation](charged-aerosols/index.md)
- [Direct Brownian coagulation on CUDA](direct-coagulation/gpu_coagulation_direct.py)
- [Dispersion and dielectric capture validation](dispersion/index.md)
- [Native coagulation sampling](native-sampling/index.md)
<!-- STUDY_LIST_END -->
