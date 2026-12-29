---
theorySection: true
theorySymbols:
  D: diameter@theory-10.9.1-p1
  E: local-retention-given-arrival@theory-10.9.1-p3
  Φ: local-standard-normal-cumulative@theory-10.9.1-p3
  G: local-geometric-standard-deviation@theory-10.9.1-p3
  P: local-separator-penetration@theory-10.9.1-p5
  M: local-collected-mass@theory-10.9.1-p10
  π: local-circle-constant@theory-10.9.1-p10
  x: local-scaled-log-diameter@theory-10.9.1-p12
  y: local-scaled-random-threshold@theory-10.9.1-p12
  θ: local-wedge-angle@theory-10.9.1-p13
  R: local-share-of-inlet@theory-10.9.2-p2
  F: local-filter-subscript@theory-10.9.2-p2
  k: local-collector-index@theory-10.9.2-p5
  u: natural-log-size@theory-10.9.2-p5
  f: local-mass-fraction-per-log-diameter@theory-10.9.2-p5
  s: local-curve-steepness@theory-10.9.2-p13
  h: local-housing-fraction@theory-10.9.3-p2
  b: local-rebound-fraction@theory-10.9.3-p2
  e: local-elementary-charge@theory-10.9.3-p17
  I: local-electric-current@theory-10.9.3-p17
  Q: local-volumetric-flow@theory-10.9.3-p17
  n: number-spectrum@theory-10.9.3-p17
  z: local-signed-charge-number@theory-10.9.3-p17
  t: local-time@theory-10.9.3-p17
  m: local-particle-mass@theory-10.9.3-p17
description: Send a broad mass mode through two collection stages and a filter, find out how much lands outside its nominal size range, and choose measurements that can expose a bounce.
---

# 10.9 Impactors, cyclones and electrical collection stages

<a id="theory-10.9"></a>
<a id="theory-10.9-fig1"></a>
![In an idealized calculation, a sampler recovers all 100 µg on stage 1 (above 4 µm), stage 2 (1–4 µm) and a final filter (below 1 µm). Each mark represents about 1 µg. Open diamonds on all three collectors show the 22.26 µg that landed outside its nominal size range.](../../images/collection-stages/toc.svg)

<a id="theory-10.9-p1"></a>
Can a sampler recover all 100 µg and still put 22.26 µg in the wrong size fractions? Yes. In our model, air passes two collecting plates and then a filter. Each plate and its jet form a stage. The first stage targets particles above 4 µm and the second those from 1 to 4 µm. No particle is lost, and none bounces. Mass still lands outside the nominal intervals because each cut is gradual. At its cut diameter a stage keeps half of the particles that arrive. It keeps some smaller particles and misses some larger ones. A complete balance shows that the mass was found. It does not show that each particle landed where its size says it should.

## Knowledge graph

<a id="theory-10.9-fig2"></a>
<img src="../../images/collection-stages/graph.svg" width="460" alt="Knowledge graph of a synthetic 100 µg inlet, median 2 µm and geometric standard deviation 2, sampled with cuts at 4 then 1 µm. The central idea is that mass on a stage must arrive and then stay. Stage 2 keeps 3.82 µg from each outer size group for opposite reasons. Over 4 µm, only 3.82 µg arrives and nearly all stays. Under 1 µm, 15.86 µg arrives but most moves on to the filter. Between 1 and 4 µm, 60.92 µg arrives and 53.64 µg stays. Adding every size gives 19.40 µg on stage 1, 61.27 on stage 2 and 19.32 on the filter. These totals hide 22.26 µg outside its nominal size interval. Charge weights the same particles differently. At equal density, one 2 µm sphere and eight 1 µm spheres have equal mass, but relative charges of 2 and 8 if charge grows as diameter. Positive and negative charge can cancel. A closed balance can hide rebound. The 2 µm inlet with 20% rebound of would-be stage 1 deposits and a rebound-free inlet with median 1.8908 µm and geometric standard deviation 1.8543 both give, to 0.01 µg, 15.52, 65.14 and 19.34 µg, or 100 µg returned. A bounce can also shift current between stages. Housing loss instead returns 96.12 µg, leaving 3.88 µg for the housing wash. To test rebound, measure the inlet sizes separately and coat the plate." />

<a id="theory-10.9-p2"></a>
Read the top panel by rows. Stage 2 holds 3.82 µg from each outer size group for opposite reasons. Little of the coarse mass reaches it. Nearly all the fine mass arrives, but most passes through. Equal masses here represent very different numbers of particles. The bars on the left add every size on each collector. Their colors keep the origin of the mass, but a weighed total does not. On the right the same particles are weighted by charge, so equal masses need not give equal signals. The upward arrow shows how rebound can shift current to a later stage.

<a id="theory-10.9-p3"></a>
The bottom panel compares two inlets. The mass median divides each inlet’s mass in half. The geometric standard deviation (GSD) gives the factor spanning one standard deviation on the log scale. On the left, 3.88 µg bounces onward, or 20% of the mass that would stay on stage 1. A finer inlet with no bounce gives the same three totals to 0.01 µg. The drawing rounds the finer inlet’s parameters. The calculation below uses their full values. Which measurement could distinguish those two inlets? In a third case the housing traps the same 3.88 µg. Compare the collectors with the independent inlet total to see the gap.

<a id="theory-10.9.1"></a>
## 10.9.1 Aerodynamic cuts and stage overlap

<a id="theory-10.9.1-p1"></a>
In [Section 10.8](aerodynamic-time-of-flight.md#theory-10.8.2-p30) heavy particle A lagged behind accelerating air. Now turn the air instead. An *impactor* aims a jet at a plate. The air bends aside, and particles that respond too slowly cross the bend and strike. In the dry model, $D$ is the [aerodynamic diameter](../properties/equivalent-diameters.md#theory-3.4.2-p1), the size of a sphere of density 1000 kg m⁻³ that settles equally fast in the same gas at the same pressure and temperature. Use the diameter convention of each calibration when changing pressure.

<a id="theory-10.9.1-p2"></a>
Compare how far a particle coasts with the width of the jet. The coasting distance is the [response time](aerodynamic-time-of-flight.md#theory-10.8.1-p3) multiplied by the jet speed. Faster jets, narrower nozzles and longer response times all favor a strike. The [Stokes number](inlet-sampling.md#theory-10.1.1-p8) expresses this ratio, but papers differ by a factor of two in its definition, so check the definition before borrowing a value.

<a id="theory-10.9.1-p3"></a>
Particles of one size do not all start at the same place in the jet, so some strike and others miss. The **collection efficiency** $E(D)$ is the fraction retained among particles of diameter $D$ that *arrive* at the stage. The **cut diameter** $D_{50}$ is the size at which $E=0.5$. For our invented stages we choose a smooth curve in the logarithm of size. $\Phi$ is the fraction of a standard normal distribution that lies below its argument, and $G_{\text{cut}}=1.5$ is the geometric standard deviation of the cut. We reserve unsubscripted $G$ for the geometric standard deviation of the inlet.

<a id="theory-10.9.1-eq1"></a>
[Equation 10.9.1.1](#theory-10.9.1-eq1) · Retention given arrival, for an invented stage

$$
E(D)=\Phi\!\left[\frac{\ln(D/D_{50})}{\ln G_{\text{cut}}}\right].
$$

<a id="theory-10.9.1-p4"></a>
A stage with a 4 µm cut retains 24% of 3 µm particles, 50% at 4 µm and 84% at 6 µm. A perfectly sharp stage would retain 0% of the first and 100% of the last.

### What does a real cyclone pass?

<a id="theory-10.9.1-p5"></a>
A *cyclone* spins the air and throws particles toward its wall. The [paired cyclone measurements](../properties/equivalent-diameters.md#theory-3.4.3-p2) give us a curve to test against a sharp cut. Lee and coauthors measured a commercial aluminum cyclone, SKC model 225-01-02, at 2.2 L min⁻¹. They compared the particles on the filter behind it with those on a parallel reference filter [[1]](#lee "Lee et al. (2011) · pp. 531–532 · Fluorescent test particles, reference filter and definition of sampling efficiency."). The first amount divided by the second is the measured *penetration* $P$. It falls as particle size increases. Their fit, with $D$ in µm, is based on five mean diameters from 2.12 to 5.89 µm [[1]](#lee "Lee et al. (2011) · p. 533, Eq. 2 and Fig. 7A · Fit for the commercial cyclone. Parentheses around the difference follow the plotted curve.").

<a id="theory-10.9.1-eq2"></a>
[Equation 10.9.1.2](#theory-10.9.1-eq2) · Fitted penetration of one cyclone at one flow

$$
P(D)=\frac{0.952}{1+\exp[(D-4.18)/0.49]}.
$$

<a id="theory-10.9.1-p6"></a>
We calculate 87.6% at 2.98 µm and 16.1% at 4.96 µm. For particle A at 4.08 µm the fit gives 52%. The individual measurements near 4 µm scatter widely around the curve. The curve reaches 50% at 4.13 µm, slightly below its fitted center of 4.18 µm. At the center $P$ is half of 0.952, not half of 1.

<a id="theory-10.9.1-p7"></a>
Can we call the rest “collected by the cyclone”? Not from these data. A shortfall behind the cyclone may sit on its wall or in its grit pot, or it may reflect a difference between the two inlets. Those deposits were not reported. For this reason we do not write $E=1-P$ here.

<a id="theory-10.9.1-p8"></a>
Now send a broad population through it. Let the inlet carry 100 µg, lognormal by mass, with a median of 2 µm and a [geometric standard deviation](../properties/modes-moments.md#theory-3.2.2-p4) of 2. Half the mass lies below 2 µm. One standard deviation on the log scale means dividing or multiplying that diameter by 2, so about 68% of the mass lies between 1 and 4 µm. The tested window from 2.12 to 5.89 µm contains 40.69 µg. The fit passes 28.97 µg of that part, or 71.2%. A sharp cut at 4.13 µm would pass 31.88 µg, or 78.3%. We leave the other 59.31 µg unassigned because it lies outside the calibration.

<details>
<summary>Calculate the transmission within the tested window</summary>

Use diameters in µm. The mass fraction below diameter $D$ is $\Phi[\ln(D/2)/\ln 2]$. Subtract its values at neighboring bin edges and multiply by 100 µg to find the mass in each bin. Multiply each bin mass by the fitted penetration at the geometric midpoint and sum. We used 1000 logarithmically spaced bins on each side of the cut. For the sharp cut, split the grid at $4.18+0.49\ln(0.904)$ and count only the mass below that point.

| Mass reaching the filter | Sharp cut | Fitted curve |
| --- | ---: | ---: |
| From below the cut | 31.88 µg | 26.94 µg |
| From above the cut | 0 µg | 2.03 µg |
| Share of the tested 40.69 µg | 78.3% | 71.2% |

Below the cut the fitted curve passes 4.94 µg less. Its ceiling of 0.952 alone accounts for 1.53 µg of the difference. The estimates omit uncertainty in the fit.

</details>

<a id="theory-10.9.1-p9"></a>
Keep the device and flow with the curve. Lee and coauthors needed 2.2 L min⁻¹ for a cut near 4 µm. For the same model and cut, the manufacturer and another group give 2.5 L min⁻¹ [[1]](#lee "Lee et al. (2011) · p. 528 and Fig. 1B · Published disagreement over the flow for this cyclone model.").

### Can a correct total hide the overlap?

<a id="theory-10.9.1-p10"></a>
Return to the invented curve and use a single stage with its cut at 2 µm, the median of our mode. A sharp cut retains 50 µg. Predict what the smooth curve retains. It also retains exactly 50 µg, because equal masses cross the line in opposite directions. Let $M_0$ be the inlet mass and $G=2$ the geometric standard deviation of the mode. The fraction crossing each way depends only on the ratio of the two logarithmic widths. The derivation below turns that ratio into an angle and divides by a full turn of $2\pi$ radians.

<a id="theory-10.9.1-eq3"></a>
[Equation 10.9.1.3](#theory-10.9.1-eq3) · Mass exchanged when the cut sits at the mass median

$$
M_{\text{fine, kept}}=M_{\text{coarse, passed}}
=\frac{M_0}{2\pi}\arctan\!\left(\frac{\ln G_{\text{cut}}}{\ln G}\right).
$$

<a id="theory-10.9.1-p11"></a>
Each way, 8.42 µg crosses the cut. Adding before rounding gives 16.85 µg outside its nominal interval, even though the two totals agree.

<details class="theory-proof">
<summary>Show full derivation · Why the two exchanges are equal</summary>

<a id="theory-10.9.1-p12"></a>
Give every particle a random threshold and retain it when its size exceeds that threshold. If the natural logarithm of the threshold in micrometers is normal, centered on $\ln[D_{50}/(1\,\mu\mathrm{m})]$ with standard deviation $\ln G_{\text{cut}}$, the retained fraction at each size is [Equation 10.9.1.1](#theory-10.9.1-eq1). Sample by mass and draw the threshold independently. Here $x$ measures standard deviations from the cut instead of decades. Take $x=\ln(D/D_{50})/\ln G$. For $y$, use the threshold in place of $D$ and $G_{\text{cut}}$ in place of $G$. With the median at the cut, $x$ and $y$ are independent standard normal variables.

<a id="theory-10.9.1-eq4" tabindex="-1"></a>
[Equation 10.9.1.4](#theory-10.9.1-eq4) · Small but retained

$$
x<0\quad\text{and}\quad y<x\,\frac{\ln G}{\ln G_{\text{cut}}}.
$$

<a id="theory-10.9.1-p13"></a>
In the plane of $x$ and $y$ this region is a wedge with its tip at the origin. It lies between the negative $y$ axis and the line $y=x\ln G/\ln G_{\text{cut}}$. Two independent standard normal variables have no preferred direction, so the probability of a wedge is its angle $\theta$ divided by a full turn.

<a id="theory-10.9.1-eq5" tabindex="-1"></a>
[Equation 10.9.1.5](#theory-10.9.1-eq5) · Angle and probability

$$
\begin{aligned}
\tan\theta&=\frac{\ln G_{\text{cut}}}{\ln G}=\frac{0.4055}{0.6931},\\
\frac{\theta}{2\pi}&=\frac{0.5293}{6.2832}=0.0842.
\end{aligned}
$$

<a id="theory-10.9.1-p14"></a>
Reversing the signs of $x$ and $y$ turns this wedge into the one for large particles that pass. The two masses are therefore equal. As $G_{\text{cut}}$ approaches 1 the wedge closes and the exchange vanishes, as it should for a sharp cut.

</details>

<a id="theory-10.9.1-p15"></a>
Keep the same inlet and raise the cut to 4 µm. The two amounts crossing the cut now differ. The smooth stage now retains 19.40 µg where a sharp one retains 15.87. To check the smooth result, take the [lognormal penetration](filter-gravimetry.md#theory-10.12.1-eq2) and subtract it from 1. The retained fraction is $\Phi[-\ln 2/\sqrt{(\ln 2)^2+(\ln 1.5)^2}]$. What if the particles that pass meet a second, finer stage?

<a id="theory-10.9.2"></a>
## 10.9.2 Cascade and low-pressure impactors

<a id="theory-10.9.2-p1"></a>
A **cascade impactor** puts stages in series, with the largest cut first. Keep the 100 µg inlet with mass median 2 µm and geometric standard deviation 2. Our cascade retains particles near and above 4 µm on stage 1 and near and above 1 µm on stage 2. The final filter takes everything left. The nominal intervals are above 4 µm, 1–4 µm and below 1 µm. Both curves have $G_{\text{cut}}=1.5$. For a filter that lets some particles through, see [how penetration depends on the filter material](../clouds/particle-capture-filtration.md#theory-6.7.2-p2).

<a id="theory-10.9.2-p2"></a>
Stage 2 sees only arrivals. For each size, multiply its efficiency $E_2$ by the fraction that got past stage 1. The result $R$ is a *share of the inlet*, a different quantity from an efficiency. The subscript $F$ marks the filter.

<a id="theory-10.9.2-eq1"></a>
[Equation 10.9.2.1](#theory-10.9.2-eq1) · Shares of the inlet at one size

$$
\begin{aligned}
R_1&=E_1,\\
R_2&=(1-E_1)\,E_2,\\
R_F&=(1-E_1)(1-E_2),\\
R_1+R_2+R_F&=1.
\end{aligned}
$$

<a id="theory-10.9.2-p3"></a>
The shares add to 1 at every size. Efficiencies do not, because each has its own denominator. The product follows from conditioning on arrival. Using a curve measured on stage 2 alone requires more. Suppose sticky and dry particles have the same diameter, and stage 1 preferentially removes the sticky ones. The survivors can stick less often on stage 2 than a fresh sample of the same size. Use the response for the particles that actually arrive.

<a id="theory-10.9.2-fig1"></a>
<img src="../../images/collection-stages/response.svg" width="460" alt="Percent retained on stage 2 against aerodynamic diameter. Two curves rise together through 50% at 1 µm. Per particle arriving, retention climbs to 100% and stays there. Per particle entering the sampler, it peaks near 91% at 2 µm, then falls to 50% at 4 µm and 4% at 8 µm because stage 1 has already caught the larger particles." />

**Figure 10.9.2.1.** Stage 2 retains essentially every 8 µm particle that reaches it, yet only 4 of every 100 that enter the sampler end up there. Stage 1 caught the other 96. The dashed curve is $E_2$, retention given arrival. Multiplying it by the fraction that passes stage 1 gives the solid curve $R_2$. The hatched gap is a share at each size, not a mass. These are invented curves without rebound or loss.

<a id="theory-10.9.2-p4"></a>
Compare the curves at 4 µm. Stage 2 would retain almost every such particle, but only half arrive. Its efficiency is 99.97% and its share of the inlet is 49.98%.

### Where did each microgram come from?

<a id="theory-10.9.2-p5"></a>
Use the dimensionless coordinate $u=\ln[D/(1\,\mu\mathrm{m})]$. Let $f(D)$ be the fraction of inlet mass per unit of $u$, so integrating it over all $u$ gives 1. For collector $k$, which stands for stage 1, stage 2 or the filter, add the contributions of all sizes.

<a id="theory-10.9.2-eq2"></a>
[Equation 10.9.2.2](#theory-10.9.2-eq2) · Mass on one collector

$$
M_k=M_0\int f(D)\,R_k(D)\,du.
$$

<a id="theory-10.9.2-p6"></a>
Integrate over one true size interval at a time to keep the origin visible. Particula has no impactor model, so we write this one directly. The grid has edges at 1 and 4 µm. Leave both optional contact fractions, `rebound` and `housing`, at zero for now. They apply only to stage 1.

<details>
<summary>Run the calculation and compare the output</summary>

```python
import numpy as np
from scipy.special import ndtr  # standard normal cumulative distribution

INLET_MASS = 100.0  # µg, known independently of the sampler
CUTS = (4.0, 1.0)  # µm, stage 1 then stage 2
CUT_WIDTH = 1.5  # invented, the same for both stages

# 128 bins per doubling of diameter, in µm.
edges = 2.0 ** np.linspace(-9, 11, 2561)
diameter = np.sqrt(edges[:-1] * edges[1:])
size_class = np.digitize(diameter, [1, 4])  # 0 below 1, 1 from 1 to 4, 2 above


def efficiency(cut):
    """Return the fraction retained among particles that arrive."""
    return ndtr(np.log(diameter / cut) / np.log(CUT_WIDTH))


def collect(
    median_diameter=2.0, geometric_standard_deviation=2.0, rebound=0.0, housing=0.0
):
    """Return mass in µg by collector (rows) and true size class (columns)."""
    scaled_edges = np.log(edges / median_diameter) / np.log(geometric_standard_deviation)
    if not (rebound >= 0 and housing >= 0 and rebound + housing <= 1):
        raise ValueError("Contact fractions must be nonnegative and sum to at most 1")
    inlet = INLET_MASS * np.diff(ndtr(scaled_edges))
    contacts = inlet * efficiency(CUTS[0])
    stage_1 = contacts * (1 - (rebound + housing))
    arriving = inlet - contacts + rebound * contacts
    stage_2 = arriving * efficiency(CUTS[1])
    final_filter = arriving - stage_2
    return np.array(
        [
            np.bincount(size_class, weights=mass, minlength=3)
            for mass in (stage_1, stage_2, final_filter)
        ]
    )


intact = collect()
for name, row in zip(("stage 1", "stage 2", "filter"), intact):
    print(f"{name}: {row.round(2)} total {row.sum():.2f}")
in_range = intact[0, 2] + intact[1, 1] + intact[2, 0]
print(f"recovered {intact.sum():.2f}, outside {intact.sum() - in_range:.2f}")
```

```text
stage 1: [ 0.    7.35 12.05] total 19.40
stage 2: [ 3.82 53.64  3.82] total 61.27
filter: [12.05  7.28  0.  ] total 19.32
recovered 100.00, outside 22.26
```

</details>

<a id="theory-10.9.2-p7"></a>
Read across a row to see what one collector holds. Bold entries lie in the nominal interval.

| Collector | Below 1 µm | 1–4 µm | Above 4 µm | Total (µg) | Sharp cuts (µg) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stage 1 | 0.00 | 7.35 | **12.05** | 19.40 | 15.87 |
| Stage 2 | 3.82 | **53.64** | 3.82 | 61.27 | 68.27 |
| Filter | **12.05** | 7.28 | 0.00 | 19.32 | 15.87 |
| Inlet | 15.87 | 68.27 | 15.87 | 100.00 | 100.00 |

<a id="theory-10.9.2-p8"></a>
Of the 61.27 µg on stage 2, 53.64 µg really came from 1–4 µm. That is 88%. The other 7.63 µg is split between smaller and larger particles. Now read down the middle column. Only 53.64 of the 68.27 µg that entered between 1 and 4 µm stayed on stage 2. The rounded entries can miss a total by 0.01 µg.

### Can we multiply averages instead?

<a id="theory-10.9.2-p9"></a>
It is tempting to average each efficiency over the inlet and multiply. For stage 2 this gives 64.96 µg, too high by 3.69 µg. The filter comes out 3.69 µg too low, so the wrong answer still adds to 100 µg. Stage 1 has removed the largest particles, and those are the ones stage 2 would have retained best. Weighted by inlet mass, the mean of $E_2$ is 0.806. Weighted by arriving mass, it is $61.27/(100-19.40)=0.760$ to three decimals.

<details class="theory-proof">
<summary>Show full derivation · Closure and the error of averages</summary>

<a id="theory-10.9.2-p10"></a>
At one size, whatever stage 1 misses goes either to stage 2 or to the filter.

<a id="theory-10.9.2-eq3" tabindex="-1"></a>
[Equation 10.9.2.3](#theory-10.9.2-eq3) · Every size is accounted for

$$
\begin{aligned}
R_2+R_F&=(1-E_1)\left[E_2+(1-E_2)\right]=1-E_1,\\
R_1+R_2+R_F&=E_1+1-E_1=1.
\end{aligned}
$$

<a id="theory-10.9.2-p11"></a>
Write an overbar for the average over the inlet mass. The average of a product differs from the product of averages by their covariance.

<a id="theory-10.9.2-eq4" tabindex="-1"></a>
[Equation 10.9.2.4](#theory-10.9.2-eq4) · The missing term

$$
\begin{aligned}
\frac{M_2}{M_0}&=\overline{(1-E_1)E_2}\\
&=(1-\overline{E_1})\,\overline{E_2}
-\operatorname{Cov}(E_1,E_2).
\end{aligned}
$$

<a id="theory-10.9.2-p12"></a>
Both efficiencies rise with diameter, so the covariance is positive for any inlet with a spread of sizes across the curves. Here it is 0.0369, or 3.69 µg. For an inlet of a single size it is zero, and the averages may be multiplied.

</details>

### What does a calibrated stage add?

<a id="theory-10.9.2-p13"></a>
Our curves are invented. Järvinen and coauthors calibrated an ELPI+, an *electrical low-pressure impactor*, at 10.1 L min⁻¹ and 40 mbar downstream of the last stage. Their test particles were droplets of a liquid, dioctyl sebacate [[2]](#jarvinen "Järvinen et al. (2014) · pp. 151–153 · Test aerosol, sample flow and downstream pressure."). They divided the current on a stage by the current on that stage and everything after it. This measures the fraction of arriving charge collected there. For a single size and a unipolar charge, it also estimates the fraction of particles if deposited and passing particles carry the same nonzero mean charge, transfer it where they land and none escapes measurement [[2]](#jarvinen "Järvinen et al. (2014) · p. 152, Eqs. 1 and 3 · Collection efficiency from currents, and the fitted curve."). In their fit below, increasing $s$ sharpens the transition around the cut.

<a id="theory-10.9.2-eq5"></a>
[Equation 10.9.2.5](#theory-10.9.2-eq5) · Fitted efficiency of a calibrated stage

$$
E(D)=\left[1+\left(\frac{D_{50}}{D}\right)^{2s}\right]^{-1}.
$$

<a id="theory-10.9.2-p14"></a>
Stages in this instrument are numbered upward from the filter, so air meets stage 13 before stage 12. Their cuts are 3.64 and 2.46 µm, with $s$ of 4.14 and 5.33 [[2]](#jarvinen "Järvinen et al. (2014) · p. 156, Table 1 · Cut diameters and steepness of stages 12 and 13."). Follow 100 droplets of 3 µm that reach stage 13. We calculate that it retains 17. Stage 12 has an efficiency of 89%, but it retains 74 of the original 100 because only 83 arrive. The last 9 continue.

<a id="theory-10.9.2-p15"></a>
The authors report that efficiency on stages 12–14 approaches unity more slowly than expected. The 89% is a fitted value. They give 2% uncertainty for cuts above 1 µm, at 95% confidence [[2]](#jarvinen "Järvinen et al. (2014) · p. 155 · Upper shoulder of the measured curves and cut uncertainty of 5% from 0.01 to 1 µm and 2% above."). Moving only the stage 13 cut by that much changes its share from 17 to between 15 and 19, and stage 12's from 74 to between 72 and 76. Moving only the stage 12 cut by 2% in either direction also gives 72 to 76 on that stage. Neither range includes uncertainty in curve shape. These numbers belong to liquid droplets, which tend to stay where they land. They do not tell us what dry, solid particles do.

### Why lower the pressure?

<a id="theory-10.9.2-p16"></a>
The smaller the particle, the more closely it follows the air and the harder it is to make it strike a plate. Lower pressure lengthens the distance between gas collisions, so drag weakens and the [slip correction](../properties/drag-inertia-settling.md#theory-3.3.1-p7) grows. Start with a mean free path of 66 nm. At one tenth of the starting pressure and unchanged temperature, the correction for a 50 nm sphere rises from 5.0 to 44. Its response time becomes nine times longer. For a 2 µm sphere the factor is only 1.7. Together with fast jets, this lets the last ELPI+ stage reach a cut of 15.7 nm [[2]](#jarvinen "Järvinen et al. (2014) · p. 156, Table 1 · Cut diameter of stage 2, the last impactor stage before the filter.").

<a id="theory-10.9.2-p17"></a>
Lower pressure also changes the air around the particle. At constant temperature and water vapor mole fraction, relative humidity falls in proportion to pressure. A particle may dry on its way down the cascade. So far every contact has ended in capture. What happens if a dry particle bounces?

<a id="theory-10.9.3"></a>
## 10.9.3 Bounce, charge and downstream recovery

<a id="theory-10.9.3-p1"></a>
Return to our model with cuts at 4 and 1 µm. Two particles can sit on the filter for different reasons. A small one may have missed every plate, which is *true penetration*. A large one may have struck a plate and left it, which is *rebound*. The balance counts both.

<a id="theory-10.9.3-p2"></a>
Only stage 1 can lose or release particles in this example. The filter catches every survivor. Keep $E_1$ as the chance of contact from the fully sticking calibration. Actual retention is now $R_1$. Of those contacts, a fraction $b$ rebounds unchanged into the air and a separate fraction $h$ lodges on the housing. Here $b$ denotes a bounce fraction instead of an upper size limit. The rest stay on stage 1. Stage 2 still retains every particle that strikes it. Never apply this correction to a curve that already includes rebound.

<a id="theory-10.9.3-eq1"></a>
[Equation 10.9.3.1](#theory-10.9.3-eq1) · Where each inlet size goes

$$
\begin{aligned}
R_1&=(1-b-h)E_1,\\
R_2&=(1-E_1+bE_1)E_2,\\
R_F&=(1-E_1+bE_1)(1-E_2),\\
R_1+R_2+R_F&=1-hE_1.
\end{aligned}
$$

<a id="theory-10.9.3-p3"></a>
Compare $b=0.2$ with $h=0.2$, setting the other fraction to zero each time. Both remove 20% of the 19.40 µg that contacts stage 1, or 3.88 µg. Which collectors gain that mass? Run this after the first block. The fourth case has no bounce at all, only a slightly finer and narrower inlet.

<details>
<summary>Run the calculation and compare the output</summary>

```python
cases = {
    "intact": {},
    "20% rebound": {"rebound": 0.2},
    "20% to housing": {"housing": 0.2},
    "intact, finer inlet": {
        "median_diameter": 1.8908,
        "geometric_standard_deviation": 1.8543,
    },
}
for name, settings in cases.items():
    table = collect(**settings)
    print(
        f"{name}: {table.sum(axis=1).round(2)} recovered {table.sum():.2f}, "
        f"above 4 µm on stage 2 {table[1, 2]:.2f}"
    )
```

```text
intact: [19.4  61.27 19.32] recovered 100.00, above 4 µm on stage 2 3.82
20% rebound: [15.52 65.14 19.34] recovered 100.00, above 4 µm on stage 2 6.23
20% to housing: [15.52 61.27 19.32] recovered 96.12, above 4 µm on stage 2 3.82
intact, finer inlet: [15.52 65.14 19.34] recovered 100.00, above 4 µm on stage 2 3.04
```

</details>

| Case | Stage 1 (µg) | Stage 2 (µg) | Filter (µg) | Recovered (µg) | Above 4 µm on stage 2 (µg) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intact | 19.40 | 61.27 | 19.32 | 100.00 | 3.82 |
| 20% rebound | 15.52 | 65.14 | 19.34 | 100.00 | 6.23 |
| 20% to housing | 15.52 | 61.27 | 19.32 | 96.12 | 3.82 |
| Intact, finer inlet | 15.52 | 65.14 | 19.34 | 100.00 | 3.04 |

### Which measurement tells them apart?

<a id="theory-10.9.3-p4"></a>
**An independent inlet total exposes the loss.** A parallel filter behind the same inlet reads 100 µg, and the stages and final filter return 96.12. For the 3.88 µg gap to exceed twice its standard uncertainty, that uncertainty must stay below 1.94 µg. If the housing holds the missing mass, washing it should recover that mass. Do not divide the stage masses by the recovered total. Those shares always add to 100%, which hides the gap.

<a id="theory-10.9.3-p5"></a>
**A total cannot expose the rebound.** All 100 µg returns. Here only stage 1 rebounds, so the final filter gains just 0.02 µg. Almost all of the rebounding mass stops on stage 2.

<a id="theory-10.9.3-p6"></a>
**The three masses do not prove a rebound.** The last row matches them to 0.01 µg without one. We chose its median of 1.8908 µm and geometric standard deviation of 1.8543 to do so. This is the [nonuniqueness of Section 9.7](../climate/inverse-problems.md#theory-9.7.1-p1) in a sampler. Several inlets and stage behaviors can share one set of readings.

<a id="theory-10.9.3-p7"></a>
**An inlet size measurement tests the finer inlet.** Our inlet holds 15.87 µg above 4 µm, the rival's only 11.25. Sizing the deposit helps too. Stage 2 holds 6.23 µg above 4 µm after the rebound, about twice the 3.04 µg of the rival.

<a id="theory-10.9.3-p8"></a>
**A sized deposit tests a shift in the cuts.** With the original inlet and no rebound, cuts of 4.516 and 0.9994 µm give the same three totals to 0.01 µg. We found these cuts by matching the first two stage masses. The filter follows by subtraction. Now stage 2 holds 5.18 µg above 4 µm.

<a id="theory-10.9.3-p9"></a>
**Even sizing every deposit leaves one ambiguity.** A constant 20% rebound gives the same deposits as a clean stage with retention $0.8E_1(D)$ at every size. For example, a bypass could divert one fifth of each size around stage 1 and rejoin the stream before stage 2. No measurement of the deposits can separate the two. Change the surface instead. Coat the plate, keep the aerosol, humidity and flow, and see whether the mass moves back to stage 1.

### What did paired samplers show?

<a id="theory-10.9.3-p10"></a>
Chen and coauthors did this with ambient particles in Taiwan. Two cascade impactors sampled together behind one humidity conditioner. One had greased foils, the other bare foils or bare Teflon filters [[3]](#chen "Chen et al. (2011) · pp. 597–599 · Paired samplers, substrates and humidity conditioner."). At 25% relative humidity the bare-foil sampler reported up to 180% more mass below 0.1 µm than the greased one, or 2.8 times as much. Its mass from 2.5 to 10 µm was 22.5% lower. Yet the calculated mass below 2.5 µm for bare foil stayed close to the greased value down to 10% humidity [[3]](#chen "Chen et al. (2011) · pp. 600–602, Figs. 5–7 · Mass ratios relative to the greased sampler.").

<a id="theory-10.9.3-p11"></a>
The authors attribute the fine excess to rebound onto lower collectors. Such a move stays *inside* the PM₂.₅ total, so the total can look right. The authors infer that the missing coarse particles went to the inner wall, because the lower stages did not gain them. They call this speculation and report no wall wash. The greased sampler is a reference, not an independent truth, and these percentages belong to that instrument and aerosol.

### How would we test our own sampler?

<a id="theory-10.9.3-p12"></a>
Measure recovery twice. The first result tells us what the collectors missed. The second tells us how much of the gap the housing can explain.

1. Calibrate the assembled cascade with liquid droplets at the operating flow and pressures. Repeat for bare and coated plates, since a coating can shift a cut.
2. Measure the inlet independently. Split one conditioned inlet between the cascade, a parallel total filter and an instrument that measures the mass distribution by aerodynamic diameter. Match size limits and correct for line losses. Compare masses for equal sampled air volumes.
3. Use [Equation 10.9.2.2](#theory-10.9.2-eq2) to predict the deposits for each calibration and measured inlet. Alternate bare and coated runs in random order at each humidity.
4. Subtract blanks. Compare the inlet minus collector mass with twice the combined standard uncertainty of that difference before interpreting the gap. Divide the sum of the stage and filter masses by the independent inlet mass. Then add the housing wash to the numerator and divide again. In the housing example the first result is 96.12% and the second reaches 100% if the wash recovers all 3.88 µg.
5. Size the downstream deposits. If coarse mass exceeds the prediction and coating removes that excess, rebound gains support. If the excess persists, check for bypass and changes in the stage curves.

<a id="theory-10.9.3-p13"></a>
Saukko and coauthors used a related control. They counted particles before and after a single stage and repeated the run with the plate removed. That run corrects for losses along the path [[4]](#saukko "Saukko et al. (2012) · pp. 260–261, Eq. 1 · Inlet and outlet counts, plate-out baseline and calibrated collection curve."). It would miss any loss that the plate itself causes by redirecting the flow [[4]](#saukko "Saukko et al. (2012) · p. 263 · Possible extra wall losses when the plate is in place.").

<a id="theory-10.9.3-p14"></a>
Evaporation can also leave a deficit. Test with a nonvolatile aerosol before blaming the walls. Repeat the coated calibration after loading to test whether the deposit changed retention.

### What if the stage reads a current?

<a id="theory-10.9.3-p15"></a>
To follow a change in humidity during a run, we need a signal we can read while the particles arrive. An electrical impactor charges the particles first and then measures the charge that lands on each stage per second. The reading arrives at once, without weighing. It is not a mass, however. Even without a bounce, two diameters are involved. Charging follows the [mobility diameter](aerodynamic-time-of-flight.md#theory-10.8.1-p2), while the stages sort by aerodynamic diameter. They agree for our spheres of 1000 kg m⁻³. For other particles, [effective density](aerodynamic-time-of-flight.md#theory-10.8.2-eq1) connects them.

<a id="theory-10.9.3-p16"></a>
Even counting instead of weighing changes the apparent size distribution. The [median shifts](../properties/modes-moments.md#theory-3.2.2-p4) from 2 µm by mass to 0.47 µm by number for uniform spheres. The filter holds 19% of the mass and 82% of the particles.

<a id="theory-10.9.3-p17"></a>
To compare the signals, weight each arriving particle by its mass or its signed charge. Here $Q$ is the volume flow in m³ s⁻¹ and $t$ is time. Refer flow and concentration to the same temperature and pressure. The number concentration per unit of $u$ is $n_u$, in m⁻³. Express $M_k$ in kg here, with 1 µg equal to $10^{-9}$ kg. The mass of one particle is $m$, in kg, so the mass rate is in kg s⁻¹. Multiply by $10^9$ for µg s⁻¹. The current $I_k$ is in amperes, and $e=1.602\times10^{-19}$ C is the elementary charge. The mean number of charges $\bar z$ carries a *sign*. For each aerodynamic $D$, evaluate the charge at the corresponding mobility diameter. Only for our unit-density spheres do we use the same numerical diameter directly.

<a id="theory-10.9.3-eq2"></a>
[Equation 10.9.3.2](#theory-10.9.3-eq2) · One deposit, two rates

$$
\begin{aligned}
\frac{dM_k}{dt}&=Q\int n_u(D)\,m(D)\,R_k(D)\,du,\\
I_k&=e\,Q\int n_u(D)\,\bar z(D)\,R_k(D)\,du.
\end{aligned}
$$

<a id="theory-10.9.3-p18"></a>
In a mixture of positive and negative particles the current can be zero while mass accumulates. A charger that gives every particle the same sign avoids that cancellation. This weighting assumes that captured particles represent the arriving charge distribution at each size, that charge does not alter collection and that each particle leaves its charge where it stays.

<a id="theory-10.9.3-p19"></a>
For the ELPI+ current, take $n_u$ upstream of the charger. Replace $\bar z$ in the current equation by the fraction transmitted through the charger times the mean charge number of the survivors. Järvinen and coauthors fitted this product using mobility diameter in µm [[2]](#jarvinen "Järvinen et al. (2014) · p. 156, Eq. 7 · Charger penetration multiplied by mean charge, against mobility diameter in µm. We evaluated the fit."). At the two sizes used here, the authors estimate about 12% uncertainty [[2]](#jarvinen "Järvinen et al. (2014) · pp. 157–158 · Uncertainty of the charger fit at 95% confidence, evaluated up to 2 µm.").

| Mobility diameter (µm) | Test size (µm) | Effective charges per inlet particle |
| --- | ---: | ---: |
| 0.012 to below 1.035 | 0.5 | $68.531(0.5)^{1.225}\approx29.3$ |
| 1.035 through 4.282 | 2 | $67.833(2)^{1.515}\approx194$ |

<a id="theory-10.9.3-p20"></a>
At 10.1 L min⁻¹ and one particle of 2 µm per cm³ of air, the stages together would read 5.2 fA if they captured all the transmitted charge.

<a id="theory-10.9.3-p21"></a>
**A size mistake can raise the inferred count while lowering the inferred mass.** Suppose all the transmitted 2 µm particles bounce to a stage that we interpret as 0.5 µm. Let them keep all their charge until they land there. Dividing that current by the smaller size’s response gives $194/29.3=6.6$ times the true inlet number concentration. Each inferred sphere has only $1/64$ of the original mass. We would report about 10% of the true mass concentration. These approximate factors compare population averages. Both responses in the ratio carry calibration uncertainty.

<a id="theory-10.9.3-p22"></a>
If a particle leaves some charge behind when it rebounds, the two stages share the signal. Neither stage alone then tells us the number of particles that struck it.

### Did the particle dry inside the instrument?

<a id="theory-10.9.3-p23"></a>
A particle bouncing from one of the last stages has fewer chances to stick before the filter. Fischer and Petrucci used the filter's share of the total current as a relative sign of bounce. For saturated inlet air they calculated 38% relative humidity at the 94 nm stage. Scaling by the inlet humidity gives about 36% there for a 95% chamber at constant temperature [[5]](#fischer "Fischer & Petrucci (2021) · pp. 7567–7568, Eq. 1 and Table 2 · Filter share of the current and calculated stage humidity."). In their 95% humidity chamber, sucrose of 70 nm dry diameter put 45% of the current on the filter, and sucrose of 190 nm only 5%. For 70 nm ammonium sulfate the share stayed below 5% at high humidity [[5]](#fischer "Fischer & Petrucci (2021) · pp. 7569–7571, Figs. 2–6 · Observed filter shares and stage currents.").

<a id="theory-10.9.3-p24"></a>
Keep the two kinds of evidence apart. The current shares were observed. The stage humidity was calculated and not measured, and the calculation leaves out cooling in the jets. The authors suggest that small sucrose particles dried and bounced, while the sulfate had too little time to crystallize. That is an inference. The share is not a bounce probability either, because it also depends on the charge each particle carried and kept.

### Check your understanding

1. Move the mass median to 4 µm and keep both cuts. Stage 1 then retains exactly 50 µg, as a sharp cut would. Is its deposit all larger than 4 µm?
2. A cascade returns 96 ± 1 µg from an independent 100 ± 1 µg inlet, where the ranges are standard uncertainties. Is the deficit resolved, and does it show a wall loss?
3. Coating stage 1 moves mass from stage 2 back to stage 1. The recovered total stays the same. Which explanation gains support?

<details>
<summary>Show the answers</summary>

1. No. By [Equation 10.9.1.3](#theory-10.9.1-eq3), 8.42 µg of it is smaller than 4 µm, and an equal mass above 4 µm has passed.
2. The uncertainties combine to 1.4 µg if they are independent, so the 4 µg deficit is 2.8 times its uncertainty. It is probably real. Wall loss, evaporation and unequal inlets could each cause it.
3. Rebound. A finer inlet would not respond to the coating. Repeat the stage 1 calibration with the coating in place, since it might also shift the cut.

</details>

> Each stage retains a fraction of what reaches it. Multiply by the fraction that arrived, at each size, to refer its deposit to the inlet. A closed balance rules out a net deficit only within the measurement uncertainty. To find out whether the sizes are right, measure the inlet independently and test whether the particles stay where they land.

<a id="theory-10.9.3-p25"></a>
So 100 µg can come back with 22.26 µg outside the nominal intervals, even when every particle sticks. That amount belongs to our invented curves and inlet. A real sampler needs its own. We could also avoid the plate altogether and let each particle cross a beam of light, with nothing to bounce from. The next section asks [what size such an optical signal really gives](optical-counters-and-spectrometers.md#theory-10.10-p1).

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="lee"></a>
[1] Larry A. Lee et al. (2011). “Size-selective sampling of particulates using a physiologic sampling pump.” *Journal of Environmental Monitoring* 13, 527–535. [doi:10.1039/C0EM00445F](https://doi.org/10.1039/C0EM00445F). P. 528, pp. 531–532, and p. 533, Eq. 2 and Fig. 7A. The paper gives no uncertainty for the fitted coefficients. Return to [the measurement](#theory-10.9.1-p5) or [the disputed flow](#theory-10.9.1-p9).

<a id="jarvinen"></a>
[2] A. Järvinen, M. Aitomaa, A. Rostedt, J. Keskinen and J. Yli-Ojanperä (2014). “Calibration of the new electrical low pressure impactor (ELPI+).” *Journal of Aerosol Science* 69, 150–159. [doi:10.1016/j.jaerosci.2013.12.006](https://doi.org/10.1016/j.jaerosci.2013.12.006). Read as Paper I in [Järvinen's thesis](https://trepo.tuni.fi/bitstream/10024/114068/1/jarvinen_1572.pdf), PDF pp. 98–107. Pp. 151–153 and 155–158, Eqs. 1, 3 and 7, and Table 1. Return to [the calibration](#theory-10.9.2-p13), [the two stages](#theory-10.9.2-p14), [their uncertainty](#theory-10.9.2-p15), [the smallest cut](#theory-10.9.2-p16) or [the charger](#theory-10.9.3-p19).

<a id="chen"></a>
[3] Sheng-Chieh Chen, Chuen-Jinn Tsai, Hong-Dar Chen, Cheng-Yu Huang and Gwo-Dong Roam (2011). “The Influence of Relative Humidity on Nanoparticle Concentration and Particle Mass Distribution Measurements by the MOUDI.” *Aerosol Science and Technology* 45, 596–603. [doi:10.1080/02786826.2010.551557](https://doi.org/10.1080/02786826.2010.551557). Pp. 597–602, Figs. 5–7. Return to [the paired samplers](#theory-10.9.3-p10).

<a id="saukko"></a>
[4] E. Saukko, H. Kuuluvainen and A. Virtanen (2012). “A method to resolve the phase state of aerosol particles.” *Atmospheric Measurement Techniques* 5, 259–265. [doi:10.5194/amt-5-259-2012](https://doi.org/10.5194/amt-5-259-2012). Pp. 260–261, Eq. 1, and p. 263. Return to [the control without a plate](#theory-10.9.3-p13).

<a id="fischer"></a>
[5] Kevin B. Fischer and Giuseppe A. Petrucci (2021). “Utilizing an electrical low-pressure impactor to indirectly probe water uptake via particle bounce measurements.” *Atmospheric Measurement Techniques* 14, 7565–7577. [doi:10.5194/amt-14-7565-2021](https://doi.org/10.5194/amt-14-7565-2021). Pp. 7567–7571, Eq. 1, Table 2 and Figs. 2–6. For ammonium sulfate, Fig. 2 labels the comparison 95% and Fig. 3 labels the stage profile 92%. Return to [the humid particles](#theory-10.9.3-p23).
