# Which cores enter a survey of soot positions?

A core near the projected edge can have less organic material in front of it and behind it. That makes the core easier to mark. Even if core centers have no preferred location in the available volume, the visible subset can look displaced. We tested this selection effect, then moved material in the direction a single projection cannot resolve.

## Projection can favor cores near the rim

[Sharpe et al., Figure 6 of the stratospheric particle study](https://doi.org/10.1039/D5EA00127G) report a mean offset of 0.40 ± 0.02 across EC-containing particles. They use an optical-density-weighted component center and divide its distance from the particle center by the maximum particle radius. That study used a conventional EC classification. It provides no Soot Index measurements for the calculation below. We cannot convert the reported mean into a soot position or an absorption enhancement.

Consider instead a synthetic 320 nm sphere with a 169 nm core. The core center is uniform within a ball of radius $(320-169)/2$ nm. In units of outer radius, the largest possible center offset is $b=1-169/320$. Integrating over depth gives density $3r\sqrt{b^2-r^2}/b^3$ for the projected offset $r$ and mean $3\pi b/16=0.278$.

We projected the [S9 and S31 spectra](core.md) with a 35 nm beam and pitch. For each projected offset we sampled 1,024 combinations of grid phase and azimuth from a scrambled Sobol sequence. We compared the true offset, the true offset among detections and the apparent centroid of the positive sites. The denominator here is the known sphere radius.

![For a twofold carbon jump contrast, centering the core hides it. Its detection probability rises steeply near 0.35 radii. For a contrast of 2.5 nearly all cores are detected. Measured centroid offsets exceed the actual offsets.](../../../images/sharpe-soot/offset.webp)

*The jump ratio per volume is $q$. Panel B omits undetected particles. The positive sites can occupy only the outer part of the projected core, shifting the apparent centroid outward.*

| Full-peak normalization | At least one site | Three connected sites | True mean if detected | Apparent mean | Weighted apparent mean |
|---|---:|---:|---:|---:|---:|
| $q=2$ | 31.6% | 7.3% | 0.398 | 0.543 | 0.539 |
| $q=2.5$ | 99.2% | 53.2% | 0.280 | 0.353 | 0.348 |

We used the 285.4 eV optical depth for weighting. With $q=2$, selecting detections raises the true mean by 0.120. Locating the core from the weighted sites adds another 0.141. Halving the transmission grid from 1.75 to 0.875 nm and increasing the number of offset bins from 32 to 48 changed the detection probability by under 0.001. Changing the material contrast had a much larger effect. At $q=2$ the aromatic gate alone has a different footprint again.

The selected true mean of 0.398 happens to be near the flight mean. The weighted image estimate in that simulation was 0.539. Keeping the cutoff at 0.1 and using either the four-band maximum or the jump instead gave 100% detection at $q=2$. The selected true mean returned to 0.278. Test this mechanism in the laboratory with known displacements. The actual flight particles differ in size, shape, inorganic content and history. The [companion study of stratospheric smoke](../sharpe-stratosphere/index.md) tests how much a projected position constrains absorption when the soot assignments are held fixed.

## Identical projected columns can hide different depths

Moving a spherical inclusion parallel to the X-ray beam leaves each component's path length unchanged. In the straight-ray approximation the entire transmission spectrum stays fixed, even after blurring. The electromagnetic field seen by the core can still change.

For the [200 nm control](core.md), we moved the 92.83 nm core by 0.4 outer radii along the beam. In a discrete dipole calculation with 60 cells across the diameter, the 450 nm absorption cross section was 0.0213 µm² from one side and 0.0161 µm² from the other. Averaging 14 weighted directions gave 0.0179 µm², only 2.3% below the centered result. At 870 nm the change was −2.7%. A difference in illumination direction therefore need not produce a comparable effect for freely rotating particles.

We also used the footprint of [the flaming particle](maps.md) to test a more irregular shape. We prescribed square sites 35 nm across, 105 nm deep on the 1,517 EC sites and 35 nm deep elsewhere. On each of the 917 soot sites we placed 70 nm of soot either in the middle or in two 35 nm surface layers. The remaining depth was organic. We checked column volumes site by site and kept the same optical indices in both structures.

| Wavelength | Middle, µm² | Two faces, µm² | Mean change | Change at normal incidence |
|---|---:|---:|---:|---:|
| 450 nm | 0.9919 | 1.0545 | +6.3% | +17.0% |
| 870 nm | 0.7527 | 0.7536 | +0.1% | +3.6% |

These are absorption cross sections from [ADDA](https://github.com/adda-team/adda/releases/tag/v1.4.0) on an 8.75 nm grid, with 26 weighted directions for the mean. At 450 nm a 17.5 nm grid with the same 26 directions gave +6.6% and 14 directions on the fine grid gave +6.5%. The red difference is small enough to treat as unresolved. Neither averaged contrast reached our 10% criterion. The wavelength dependence, expressed as the two-band absorption Ångström exponent, changed by about 0.09, below our target of 0.2.

The assigned soot thickness also mattered. At 450 nm on the 17.5 nm grid with 14 directions, moving soot from the middle to the two faces raised absorption by 6.7%. [Halving the soot thickness](../../../../studies/sharpe-soot/relief_check.py) from 70 to 35 nm reduced the soot volume fraction from 34.4% to 17.2% and raised the contrast to 9.4%. Each comparison conserved its own soot volume. We did not refine the lower-loading case, so we cannot tell whether its contrast would stay below 10% on a finer grid.

The image alone cannot establish either loading. For example, forcing the original columns to reproduce the Figure 1B mean optical depths with S25 host, S28 rim and $q=2$ requires a residual soot spectrum with peak-normalized SI 0.569, above every point in Figure 3. Closing a column budget this way gives no independent evidence for that composition.

## Does a branching core change the answer?

We replaced the single 92.83 nm core by 25 equal touching spheres about 31.75 nm across. Both arrangements have a central sphere and six arms. Twelve further spheres sit either between adjacent arms or near their tips. The aggregate volume is unchanged. These two regular structures test branching. We did not infer a fractal dimension for the illustrated particle.

Across three views of each arrangement, with transmission sampled at 0.25 nm before blurring, the highest full-maximum index was 0.0652. No site passed. We then calculated absorption separately for the [two materials that match the coated spectra most closely](closure.md).

| Soot share of absorbed power | 450 nm | 532 nm | 870 nm |
|---|---:|---:|---:|
| Reference, compact branches | 58.3% | 60.2% | 63.9% |
| Reference, open branches | 56.7% | 58.4% | 63.0% |
| Lower index, compact branches | 47.5% | 45.5% | 43.0% |
| Lower index, open branches | 47.6% | 44.9% | 42.6% |

We used the symmetry of each aggregate to evaluate the 26-direction rule and averaged power before taking ratios. With 12 cells across each primary, the realized fraction was 0.10003. Changing from eight to twelve cells moved these shares by less than 0.003. The open reference absorbed 6.8% less than its spherical counterpart at 532 nm, exceeding our 5% shape tolerance. The closest spectral agreement for spheres therefore need not transfer intact to a cluster. The opposite majority decisions did survive.

The projected thickness of each component, the three-dimensional arrangement and the optical constants are distinct unknowns. A second viewing angle can constrain the first two. The [bare and coated optical measurements](closure.md) address the third.
