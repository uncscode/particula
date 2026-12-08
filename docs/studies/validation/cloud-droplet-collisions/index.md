# Cloud-droplet collisions in turbulence

For collisions with a droplet of fixed radius 30 µm, the [Figure 18(a) kernel comparison](dns-kernel-comparison.py) offers two checks. Compare Particula with the published model curve to assess the implementation. Then compare that curve with the direct numerical simulation (DNS) points to see where the geometric model captures the simulated collision rate. Near equal droplet sizes, both model curves fall below the DNS point at 32.5 µm.

## Trace a difference through the calculation

1. Check the inputs in [Tables 2 and 3](dns-fluid-and-particle-properties-comparison.py). Droplet response times, settling speeds and turbulence scales determine which particle and flow regimes the comparison samples.
2. For a velocity discrepancy, choose the observable measured in the paper. [Figure 12](dns-horizontal-velocity-comparison.py) compares the mean-square horizontal velocity of individual droplets. [Figure 13](dns-radial-relative-velocity-comparison.py) examines the relative speed of a pair along its line of centres. The latter enters the collision kernel.
3. If the pair speed agrees, check [Figure 16](dns-radial-distribution-comparison.py) for the concentration of pairs at contact. At fixed contact separation and relative speed, a larger radial distribution function increases the encounter rate.

The [geometric collision theory](../../../theory/dynamics/cloud-droplet-coagulation/index.md) explains how contact separation, pair speed and clustering combine. The comparisons below test different parts of that calculation under their respective published conditions.

<!-- STUDY_LIST_START -->
- [Cloud-droplet collision kernel against DNS](dns-kernel-comparison.py)
- [Fluid and particle properties in the DNS comparison](dns-fluid-and-particle-properties-comparison.py)
- [Horizontal droplet velocities in turbulence](dns-horizontal-velocity-comparison.py)
- [Radial distribution of droplet pairs](dns-radial-distribution-comparison.py)
- [Radial relative velocity of droplet pairs](dns-radial-relative-velocity-comparison.py)
<!-- STUDY_LIST_END -->
