# Can X-ray images resolve where soot sits?

A single-particle position test would need unusually precise images. In a 400 nm host containing a 200 nm core, an error bound of 2.5 nm suffices for the test below. Doubling that allowance cuts worst-case detection probability from 90% to 30%. We use 135 independent particles to match the number of [EC carriers](observations.md) as a scale. A laboratory can prepare more standards.

For an absorption study we would give priority to soot mass and coincident absorption. Fixing either placement rule in the [compact model](optics.md#which-assumptions-can-reverse-the-inference) leaves about 0.8 m²/g EC of disagreement after matching core diameter, down from 1.57. Changing the refractive index between populations leaves 5.38. The position test addresses the narrower question of how collection and imaging affect the inferred geometry.

## Normalize by the distance the core can travel

Let $b$ be the projected distance between centers, $R$ the spherical host radius and $r$ the spherical core radius. Define the free radius as $R-r$ and measure

$$
Z=\frac{b}{R-r}.
$$

The size ratio cancels from the ideal distribution. For independent isotropic views, the cumulative fraction up to $z$ in $[0,1]$ is $F_V(z)=1-(1-z^2)^{3/2}$ for centers uniform in accessible volume. If centers lie on the outermost allowed sphere, the fraction is $F_R(z)=1-\sqrt{1-z^2}$. Call this second placement the rim. A half-rim mixture assigns each carrier independently to one of the two rules with equal probability. It has cumulative distribution $F_A=(F_V+F_R)/2$.

This test concerns the outer boundary of a spherical host. Testing the [paper’s specific proposal](https://doi.org/10.1039/D5EA00127G) about the surface of an inorganic inclusion would also require a registered inorganic mask or a three-dimensional reconstruction of that inclusion.

![The half-rim mixture has a longer tail of normalized displacements than volume placement. At 135 independent particles, worst-case power drops from 90% at error 0.025 to 30% at 0.05. At error 0.066 the two measured distributions can coincide.](../../../images/sharpe-stratosphere/experiment.webp)

*Figure 5. A shows the fraction above each threshold. The dotted line is the threshold selected for error 0.025. B shows the detection probability for each error allowance, with a dashed 90% target. Vertical dotted lines mark the errors beyond which the distributions can coincide. Lines between points guide the eye.*

## What precision would change the decision?

Suppose every measured $Z$ differs from its true value by at most $\eta$. Errors may depend on the true value and on the placement rule. For a threshold $t$ the highest possible volume tail probability is $p_0=1-F_V(t-\eta)$, and the lowest possible alternative rate is $p_1=1-F_A(t+\eta)$. We chose $t$ to maximize $p_1-p_0$. At each sample size we then chose the smallest count $k$ whose upper binomial tail under $p_0$ is at most 5%. We reject uniform volume placement when at least $k$ measured offsets reach the threshold.

| Error bound | Threshold | Count in 135 | Maximum false positive rate | Minimum power | First sample size reaching 90% |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.8165 | 35 | 3.49% | 99.92% | 46 |
| 0.025 | 0.8135 | 41 | 3.47% | 90.36% | 123 |
| 0.050 | 0.8035 | 48 | 4.27% | 30.30% | 827 |

*Half-rim alternative with independent particles. The last column searches integers from 1 through 5,000 for this threshold rule. Power need not rise at every integer because the critical count changes.*

At $\eta=0.025$ the exact rates are $p_0=0.23260$ and $p_1=0.35330$. Independent simulations of 20,000 samples per hypothesis gave 686 false positives and 18,024 detections. The 95% Wilson interval for simulated power was 89.70–90.53%. Particula’s `calibrate_test`, using a separate simulated calibration set, selected the same count. These simulations check the calculation under its assumed placement laws.

For a 400 nm host and 200 nm core, the free radius is 100 nm. With exact radii the 0.025 error allowance permits 2.5 nm of displacement error. The threshold in the second row is a different distance. A measured separation of 82 nm gives $Z=0.82$ and counts toward the required 41. A separation of 81 nm falls short. If particle sizes vary, divide each separation by its own free radius before counting. Uncertain radii consume some of the error allowance.

Independence matters as much as the number of images. If only 27 independent placements are repeated five times each, applying the same count of 41 raises the false positive rate to 15.6% and lowers power to 65.6%. Allowing 5% independent arbitrary replacements under either model and recalibrating the count lowers guaranteed power to 48.2%.

### When would more images stop helping?

Write $Q_V$ and $Q_A$ for the two quantile functions. If the two errors may differ, the measured distributions can be identical once

$$
\eta\ \ge\ \tfrac12\max_{0\le p\le1}|Q_V(p)-Q_A(p)|.
$$

Moving both quantiles to their midpoint constructs that common distribution. Conversely a change bounded by $\eta$ moves each quantile at most $\eta$, which proves necessity. This limit is **0.0658** for the half-rim mixture and 0.1314 for all cores at the rim. No number of images guarantees discrimination through this one channel at or above the corresponding bound. A calibrated common response would impose a stronger restriction on the errors.

## Can a 35 nm image meet the target?

[Supplementary Notes 3 and 4](https://www.rsc.org/suppdata/d5/ea/d5ea00127g/d5ea00127g1.pdf) describe impacted particles as domes of height $h=100$ nm. For footprint diameter $A$ and spherical-equivalent diameter $D$, the prescribed relation is $D^3=h(3A^2/4+h^2)$. It implies $D\ge h$, leaving the shaded sub-100 nm bars unexplained by this formula alone. A rigid 200 nm core cannot fit intact inside a 100 nm high dome.

We therefore tested one explicit deformation. We preserved the material inside each concentric cylinder as a sphere flattened into a cap, compressing matrix and core together along each column. We sampled the thickness fields on a 35 nm grid with three subpixels per axis, a Gaussian full width at half maximum of one pixel and random viewing directions and pixel phases from a scrambled Sobol sequence. We used 5% of peak thickness to define the host. We assigned the EC column seven times the resonance response of the matrix, applied a 0.35 fraction threshold and computed the EC signal centroid divided by the largest host radius. These contrast and blur choices are illustrative. We lack a measured point-spread function, registration errors, the raw maps and an impaction law.

With centered cores at a radius ratio of 0.30 this model gives a mean apparent offset of 0.010 across the modeled size mix. A one-pixel displacement gives 0.113 with 16 draws per size and 0.112 with 64 draws and four subpixels per axis. Neither approaches the observed 0.403. Coherent physical motion during collection could be much larger. Centroids of separate domains can also move as the detection threshold changes.

For the 400 nm host and 200 nm core, only 8.1% of 1,024 views per placement rule pooled together met the 0.025 bound, even with known core size. Mapping the centroid back through the cap geometry increased this to 39.1%. The original 41-count rule had 33% power on the direct readout. On the transformed readout the false positive rate rose to 7.1%.

## Calibrate the count on physical standards

Under the assumed deformation law, a calibrated count can recover discrimination even when individual positions are inaccurate. We took the highest simulated volume exceedance rate across five pilot size combinations, added 0.01 to that rate and kept the transformed threshold at 0.8135. This moved the critical count to 46. We then tested new 300 and 500 nm hosts with radius ratios of 0.4 and 0.6. The nominal simulation gave 97.9–99.4% power with false positive rates below 2%. Doubling the blur and increasing contrast to 12 lowered power to 83.9% and 88.9% for the two smaller hosts. The four tests share a synthetic deformation law.

For a physical check, start with size-selected standards and [electron tomography](https://doi.org/10.1029/2009JD012868) on the same deposited particles. Register the EC and inorganic domains against that reconstruction. This can test projected versus deposited geometry. Recovering airborne positions would still require independent evidence of what changed on impact.

Randomize deposition across substrates. Calibrate the event rate on one set of standards, lock the threshold and test new substrates, impact speeds and matrix viscosities. Count missed particles. Defer a placement claim if independent standards miss either the 5% false positive limit or 90% detection target. Even success would leave optical validation to a separate measurement.

[Return to the study](index.md) · [Reproduce the test](data.md)
