# Material properties and reference checks

Use the studies below to compare activities, particle properties and process
rates with published calculations or independent equations.

## Which process changed the population?

A drop in number can accompany either collisions or removal. Check what
happens to the material in the same air volume before choosing a reference.

| Observation | Independent check |
| --- | --- |
| Fewer particles with nearly unchanged particle mass concentration | In the [constant-kernel calculation](process-references.md#constant-kernel-coagulation), compare the final number with the analytic solution, then check for errors that cancel across sizes. |
| Particles and their material leave the box together | In the [removal experiment](process-references.md#removal-and-pair-sampling), compare the mean surviving fraction with the survival probability and add the removed mass back to the retained mass. |
| The vapor budget closes but the final radius changes with step size | In the [growth comparison](process-references.md#compare-dilution-before-and-after-growth), halve the timestep at fixed duration and compare both update orders with the target radius. |

## Trace a discrepancy in an optical calculation

Start with one particle and keep the wavelength fixed. The first
quantity that disagrees tells you which inputs to inspect.

| What differs? | Where to check |
| --- | --- |
| Radius inferred from a mixture | [Reconstruct the sphere volume](mass-precision.md#construction-rule) from the mass and density of each material. Check whether the supplied fractions describe mass or volume. |
| Scattering at the same radius and index | Compare [single-sphere results](sphere-optics/index.md#interpretation) before summing a population. For large spheres, check the documented reference discrepancies. |
| CPU and CUDA coefficients for the same distribution | Check the [CUDA comparison](cuda-optics/index.md#numerical-qualification) for the tested sizes, quantities and tolerances. |
| Composition inferred from matching spectra | Inspect the [mixing-state profiles](optical-integration.md#which-mixing-fractions-can-the-measurements-resolve) to see how many compositions fit within the assumed measurement errors. |

## All material and process checks

<!-- STUDY_LIST_START -->
- [Binary BAT reference checks](binary-bat.md)
- [CUDA optics qualification](cuda-optics/index.md)
- [Independent process reference equations](process-references.md)
- [Particle mass precision across four size scales](mass-precision.md)
- [PyMieScatt reference corpus](sphere-optics/index.md)
- [Record and infer aerosol properties from optics](optical-integration.md)
<!-- STUDY_LIST_END -->
