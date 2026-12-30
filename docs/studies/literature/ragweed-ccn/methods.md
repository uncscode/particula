# From chamber counts to two fragment populations

How can populations with identical dry sizes give different [droplet counts](index.md)? We used the chamber study to set a hypothetical number of fragments per grain. Microscopy constrained how much dry material those fragments could contain. Neither experiment tells us which sizes carry the material that takes up water.

## Recover the published estimates

[Stone et al. (2021), supplementary file 2](https://doi.org/10.1007/s10453-021-09702-x) provide projected areas for 147 giant ragweed fragments. We used the diameter of a circle with each area and treated that diameter as a sphere diameter. Dividing the volume of a 17.7 µm grain by the mean fragment volume gives 1,384 fragments. Of the 147 measured diameters, 40 exceed 600 nm. Applying that share gives 377 fragments above 600 nm.

[Matthews et al. (2023), Table S5](https://ndownloader.figshare.com/files/40340702) give two estimates per sample because the pollen supply is uncertain. The 14 printed endpoints from the seven high-humidity samples average 174,071 per grain. Their sample standard deviation of 130,178 describes the spread across dependent estimates. For the parcel we used the reported rounded mean of 170,000. We also tested the smallest and largest [printed endpoints](ascent.md).

## Check the outlet inventory

We sampled the green trace in [Matthews Fig. 3a](https://pmc.ncbi.nlm.nih.gov/articles/PMC10863449/) at the resolution of the archived figure. Its 1,338 columns span 18 h. We multiplied each concentration by the volume of air passing in that interval. At 56.7 cm³/s, the flow from the earlier [live oak experiment](https://oaktrust.library.tamu.edu/server/api/core/bitstreams/a9b6e1b8-45c0-439b-8312-d132e8cbeb01/content#page=34), the total air volume was 3.674 m³.

**The gap with the sample totals persists across the trace readings.**

| Treatment of the counter trace | Mean particles/cm³ | Particles leaving in 18 h |
|---|---:|---:|
| Visible line, zero elsewhere | 10.51 | 38.63 million |
| Interpolate hidden sections | 11.39 | 41.85 million |
| Shift the line by up to three pixels and fill gaps with 0–35/cm³ | 5.31–25.19 | 19.49–92.55 million |

The authors show minute averages. Image columns describe the resolution of our reading. Multiplying every concentration by the full run volume would make the total depend on the recording cadence. At a hypothetical one-second cadence that operation gives 2.50 trillion particles for the zero-filled trace. The figure cannot establish the calculation used for individual samples.

For each endpoint we divided the sample total by its stated yield. The smallest implied denominator comes from the second high-humidity sample, 1.6 trillion divided by 270,000, or 5.93 million ruptured grains. Pairing that with the largest trace integral gives 15.6 exported particles per grain. At 100 grains/m³ that is at most 0.0016 particles/cm³ from this channel under the assumed flow. Particles lost before the outlet and those outside the counter range are absent from this estimate.

The optical and counter panels overlap in time. We compared means over the central 2.76 h of each three-hour fan period. Optical diameter, the counter acceptance range and projected diameter from microscopy describe different measurements. The [optical ratios](index.md#how-many-particles-left-the-chamber) check how the outlet changed without imposing a precise size fraction on the parcel.

## Conserve volume while varying water uptake

We kept all 147 microscopy sizes with one common weight per particle. Of these, 120 fall inside the assumed 10–1,000 nm counter range. The extra fine population has a mean cubed diameter of 100³ nm³. For a chosen count per grain, we solved two equations for the common weight and the extra number.

- The channel count equals 120 times the common weight plus the extra number.
- The weighted sum of all microscopy diameters cubed plus the extra number times 100³ equals 17,700³ in nm³.

You can solve the two constraints directly from `microscopy.csv` in the [source tables](data.md). Cube each diameter in micrometres and sum all 147 cubes to get about 589.055 µm³. For the volume calculation, start with 170,000 particles of diameter 100 nm. This gives the same mean cubed diameter as the fine distribution. Each copy of the microscopy sample replaces 120 of those particles in the counter range but adds the volume of all 147. The common factor π/6 cancels from the spherical volumes, giving a weight of

$$
w = \frac{17.7^3 - 170{,}000(0.1)^3}{589.055 - 120(0.1)^3} \approx 9.127.
$$

That leaves about 170,000 − 120 × 9.127 = **168,905 fine particles per grain**. Their share of the dry volume is 168,905 × 0.1³ / 17.7³.

At the central yield the extra particles fill 3.05% of the grain. The microscopy sizes, including particles above the counter range, retain κ = 0.16. We use the [model value based on birch measurements](https://acp.copernicus.org/articles/25/183/2025/) as a proxy. The two fine values of κ are deliberate variations around it.

We represented fine diameters by 81 lognormal modes with centres spaced uniformly in log diameter from 14 to 198 nm. Each mode has geometric standard deviation 1.15 and is truncated to 10–200 nm. A Gaussian weighting in log centre diameter with geometric spread 1.4 sets the common mixture. We shifted its centre to match the cubic moment.

For each mode a linear program assigned a fraction to κ = 0.24 and the remainder to κ = 0.08. The higher value had to account for half the fine number and half the fine volume. Both solutions matched the 0.20% and 0.50% CCN counts obtained by splitting every mode equally. We minimized the 0.33% response for A and maximized it for B. These extremes apply to this chosen family. Other materials and size mixtures could give different responses.

**An ideal counter separates A and B at the middle setting.**

| Supersaturation | A, CCN per grain | B, CCN per grain |
|---|---:|---:|
| 0.20% | 20,859 | 20,859 |
| 0.33% | 40,169 | 85,137 |
| 0.50% | 107,751 | 107,751 |

We used [Particula’s equilibrium cutoff](../../../guide/processes/ccn-retrieval.md) with a 2.1 nm Kelvin diameter and integrated the continuous modes above the critical diameter within the counter range. A real instrument also has a finite growth time and a size-dependent response. The [source archive](data.md) gives the two optimized assignments so the check requires no refitting.

## Follow the same particles through the ascent

The [parcel calculation](../../../guide/processes/parcels.md) starts at 288.15 K, 100 kPa and 99% relative humidity. The clean background has 200 particles/cm³ in a lognormal distribution with median dry diameter 80 nm, geometric standard deviation 1.6 and κ = 0.30, truncated to 20–600 nm. We equilibrated each particle with water before ascent. The paired parcels start at the same relative humidity, so the supplied particles carry some additional liquid water.

We projected each fine mode onto adjacent diameter bins by splitting its number to conserve volume. Particula tracks water, active dry material and inert dry material in each class. The two dry components have equal densities of 1,500 kg/m³ and κ values of one and zero. Their proportions give the specified κ. Only water exchanges with the vapor. The parcel cools as it rises and warms as water condenses. It exchanges no air with its surroundings. We omit collisions and fallout over the 100 m ascent.

We held particle number per kilogram of dry air fixed and converted to final air volume before counting droplets. The native calculation uses Particula’s parcel tendencies with a sparse Radau integrator. Refining the size grid changed the net gains by less than 0.04 droplets/cm³.

| Fine intervals per material | Control (cm⁻³) | A gain (cm⁻³) | B gain (cm⁻³) |
|---|---:|---:|---:|
| 768 | 112.846 | 3.243 | 6.998 |
| 1,152 | 112.845 | 3.280 | 6.980 |

*The steady parcel rose at 0.4 m/s. The number of background bins also increased, from 1,793 to 2,689. The [ascent tests](ascent.md) compare this calculation with the CUDA solver and vary the motion.*
