# Material properties and reference checks

Use the studies below to compare activities, particle properties and process
rates with published calculations or independent equations.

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
