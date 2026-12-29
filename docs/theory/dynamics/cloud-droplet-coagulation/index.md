# Cloud Droplet Coagulation

How often do two sizes of settling cloud droplets meet in turbulent air? Their
geometric collision kernel combines how fast droplets move toward one another
with how often turbulence brings a pair to contact separation. This predicts
geometric encounters. Predicting how many encounters produce a larger droplet
also requires the physics of collision efficiency and coalescence.

[Compare geometric encounters with collection in §II.1.2](../../clouds/droplet-spectra-warm-rain.md#theory-6.2.3-p1).

## Geometric Collision Kernel Γ₁₂

Choose the quantity you want to explain. Each comparison below isolates a
different part of the calculation.

| Question | Where to start | What to compare |
| --- | --- | --- |
| Do the droplets respond to the same eddies? | [Fluid and droplet timescales](droplet-coagulation-kernel-ayala2008.md#fluid-and-particle-timescales) | [Response time, settling speed and Stokes number](../../../studies/validation/cloud-droplet-collisions/dns-fluid-and-particle-properties-comparison.py) |
| How much turbulent motion do the two droplets share? | [Velocity variance and covariance](droplet-coagulation-kernel-ayala2008.md#horizontal-velocity-correlation) | [Horizontal droplet velocity fluctuations](../../../studies/validation/cloud-droplet-collisions/dns-horizontal-velocity-comparison.py) |
| How quickly does the separation change at contact? | [Radial relative velocity](droplet-coagulation-kernel-ayala2008.md#radial-relative-velocity) | [Mean absolute radial speed](../../../studies/validation/cloud-droplet-collisions/dns-radial-relative-velocity-comparison.py) |
| Does turbulence concentrate pairs at contact? | [Radial distribution function](droplet-coagulation-kernel-ayala2008.md#radial-distribution-function) | [Pair abundance relative to a uniform population](../../../studies/validation/cloud-droplet-collisions/dns-radial-distribution-comparison.py) |
| How often will a given pair of sizes meet? | [Geometric collision kernel](droplet-coagulation-kernel-ayala2008.md#geometric-collision-kernel) | [Kernel for collisions with a 30 µm droplet](../../../studies/validation/cloud-droplet-collisions/dns-kernel-comparison.py) |

For the pair counting that turns a kernel into a loss rate, and for the size at which turbulence overtakes Brownian motion, see [Section 5.2](../coagulation-statistics.md#theory-5.2.5).

## Validations

Ayala and colleagues used direct numerical simulation (DNS) to count
collisions, then developed a parameterization from droplet motion and
clustering. The kernel comparison includes both the published model curve and
the DNS values. First compare Particula with the model curve to check the
calculation. Then compare the model with DNS to see how closely its assumptions
describe that flow. Agreement on the kernel alone leaves open whether errors
in speed and clustering offset each other.
[Ayala et al., Part I (DNS)](https://doi.org/10.1088/1367-2630/10/7/075015) ·
[Ayala et al., Part II (parameterization)](https://doi.org/10.1088/1367-2630/10/7/075016)
