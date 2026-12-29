---
theorySection: true
theorySymbols:
  f: local-frozen-fraction@theory-10.21.1-p1
  q: local-particle-freezing-probability@theory-10.21.1-p2
  m: local-particles-per-drop@theory-10.21.1-p2
  λ: local-active-units-per-well@theory-10.21.1-p4
  C: local-active-unit-concentration@theory-10.21.1-p7
  F: local-dilution-factor@theory-10.21.1-p7
  V: local-volume@theory-10.21.1-p7
  k: local-frozen-wells@theory-10.21.1-p16
  W: local-tested-wells@theory-10.21.1-p16
  j: local-count-index@theory-10.21.1-p16
  p: local-well-freezing-probability@theory-10.21.1-p2
  n: local-site-density@theory-10.21.2-p7
  A: local-particle-surface-area@theory-10.21.2-p7
  H: local-cumulative-hazard@theory-10.21.2-p23
  ω: local-freezing-rate@theory-10.21.2-p23
  c: local-cooling-rate@theory-10.21.2-p23
  T: local-temperature@theory-10.21.2-p23
description: Turn a count of frozen wells into a concentration in air, correct it with a blank, and decide which other ice measurements it can be compared with.
---

# 10.21 Ice-nucleating particle measurements

<a id="theory-10.21"></a>
<a id="theory-10.21-fig1"></a>
![Illustrative counts at −20 °C: 8 of 32 air-sample drops are frozen, against 1 of 32 in a matched blank. Below, two frozen drops hold one and four active units, yet each counts once.](../../images/ice-nucleating-particles/toc.svg)

<a id="theory-10.21-p1"></a>
Imagine a filter that sampled 27,000 *standard liters* of air, the volume it would fill at 0 °C and 101.32 kPa. In this synthetic example we wash the particles into 8 mL of water, mix, and put a 50 µL drop in each of 32 small cups, called *wells*. Each drop is 1/160 of the water, so it represents 1/160 of the air, about 169 standard liters. By −20 °C eight wells have frozen. We prepare a second set the same way from a filter that sampled no air. This is the *matched blank*, and one of its 32 wells freezes. Did a quarter of the particles start ice? No. A quarter of the *wells* froze. An *active unit* is whatever can freeze a well by the stated temperature, a whole particle or a piece of one that broke up in the water. After removing the blank, the counts give about 1.5 active units per 1000 standard liters. With so few wells, our cautious method allows 0 to 3.6 per 1000 standard liters.

<a id="theory-10.21-p2"></a>
[Section 10.20](ccn-counters.md#theory-10.20.2-p38) asked whether one dry diameter could separate particles that freeze from those that do not. It cannot. Particles of one size and material freeze over a range of temperatures, so we sort by temperature instead. This section first turns frozen wells into a concentration. It then asks when another instrument, or a cloud, should give the same number, using mineral dust measured in several ways.

## Knowledge graph

<a id="theory-10.21-fig2"></a>
<img src="../../images/ice-nucleating-particles/graph.svg" width="400" alt="Concept map with synthetic counts. The same result, 8 of 32 drops frozen at −20 °C, gives two different answers depending on what each drop held. In the left column each drop holds many particles, so a frozen drop hides whether one, two or three active units were inside. Minus the log of the unfrozen fraction, 24 of 32, gives the mean per drop. The blank, 1 of 32 frozen from a handled filter that sampled no air, is subtracted after the log. The volumes, 27,000 standard liters of air into 8 mL of water and 50 µL drops, set how much air each drop represents and convert the result to air. They do not say how many particles a drop holds. The answer is 1.52 active units per 1000 standard liters, with limits of 0 to 3.64 at ≥95% coverage for well counting alone. In the right column, a different test puts one particle in each drop. There 25% of the drops froze. This estimates the chance per particle only if blank freezing is negligible. Sample history, meaning how the air was collected and the temperature, time and freezing mode, limits where each answer applies. Neither answer counts ice in a cloud.">

<a id="theory-10.21-p3"></a>
Start with the 8 frozen drops and ask what was in each one. If each may hold many particles, as in our wells, follow the left column. A frozen drop had at least one active unit but could have had more, so a logarithm estimates the mean. The blank and the volumes turn it into active units per volume of air. The right column is a different, hypothetical test with one particle in each drop. If the background is negligible, the same 25% estimates the chance that one particle starts ice. Neither answer counts ice in a cloud. How does the left column work?

<a id="theory-10.21.1"></a>
## 10.21.1 Temperature spectra and blanks

### What does one frozen well tell us?

<a id="theory-10.21.1-p1"></a>
The *frozen fraction* $f$ is the number of frozen drops divided by the number tested. Here we follow *immersion freezing*, in which the particle is already inside liquid water when it starts the ice. A well freezes once, whether it held one active unit or ten, a hundred particles or a million.

<a id="theory-10.21.1-p2"></a>
The observed fraction $f$ estimates the probability $p$ that a drop freezes. Set the background aside and put $m$ particles in every drop and give each the same, independent chance $q$ of freezing it. The drop stays liquid only if all $m$ fail.

<a id="theory-10.21.1-eq1"></a>
[Equation 10.21.1.1](#theory-10.21.1-eq1)

$$
p=1-(1-q)^{m} .
$$

| Particles per drop | Estimated chance per particle for f = 0.25 |
| ---: | ---: |
| 1 | 0.25 |
| 10 | 0.028 |
| 1000 | 0.00029 |
| 100,000 | 0.0000029 |

<a id="theory-10.21.1-p3"></a>
Only the first row lets us read the frozen fraction as a property of single particles. Such experiments exist, and we return to them below. In our wells we do not know $m$, so we ask a question that does not need it. How many active units did the wells hold? The model changes with the question. Now we count only the units that will freeze a well by this temperature, and chance decides which well each one lands in.

### From wells to liters of air

<a id="theory-10.21.1-p4"></a>
Let $\lambda$ be the mean number of active units per well at a given temperature. If the units are spread at random and independently, a well receives none with probability $e^{-\lambda}$, the zero term of the Poisson distribution. Those wells stay liquid, so

<a id="theory-10.21.1-eq2"></a>
[Equation 10.21.1.2](#theory-10.21.1-eq2)

$$
1-p=e^{-\lambda},\qquad \widehat{\lambda}=-\ln(1-f) .
$$

<a id="theory-10.21.1-p5"></a>
The hat marks an estimate. Eight of 32 gives $\widehat{\lambda}=0.288$, a little more than 0.25 because a frozen well can hold several units. Vali derived this route from frozen drops to a cumulative concentration in water [[1]](#vali "Vali (2019) · p. 1221, Eqs. 3–4 · Cumulative concentration from the fraction of drops frozen, traced there to Vali (1971), Eq. 13."). *Cumulative* means that the value at −20 °C counts everything that became active on the way down to −20 °C, and not only what froze at that temperature.

<a id="theory-10.21.1-p6"></a>
Now the blank. Water, filter and handling can bring in active units of their own. In [Section 10.1](inlet-sampling.md#theory-10.1.4-p1) we subtracted blank counts from sample counts. That works for particles counted one by one. Frozen wells do not add up that way, because a well with one unit from the air and one from the water still freezes once. The *mean numbers per well* do add. So take the logarithm first, and subtract second.

<a id="theory-10.21.1-p7"></a>
Write $f_\text{s}$ for the sample and $f_\text{b}$ for a blank filter washed and diluted the same way, with the same well volume and cooling. Assume the same background acts independently in the sample wells, which these counts cannot check. Let $V_\text{susp}$ be the volume of water the particles were washed into, $V_\text{well}$ the volume in one well and $V_\text{air}$ the air sampled. If the suspension was diluted before filling the wells, multiply by the dilution factor $F$, the final volume divided by the original. If every particle is recovered and none breaks up, a unit in the water was a unit in the air, and its concentration $C$ is estimated by

<a id="theory-10.21.1-eq3"></a>
[Equation 10.21.1.3](#theory-10.21.1-eq3)

$$
\widehat C=\frac{F\,V_\text{susp}}{V_\text{well}V_\text{air}}
\,\ln\!\left(\frac{1-f_\text{b}}{1-f_\text{s}}\right) .
$$

<details class="theory-proof">
<summary>Show full derivation · Why the blank goes inside the logarithm</summary>

<a id="theory-10.21.1-p8"></a>
Let $\lambda_\text{air}$ and $\lambda_\text{b}$ be the mean numbers per well from the air sample and from the background. A sample well stays liquid only if it holds no unit from either. If the two are independent, multiply the probabilities. A blank well needs only the second factor.

<a id="theory-10.21.1-eq4" tabindex="-1"></a>
[Equation 10.21.1.4](#theory-10.21.1-eq4) · Two sources in one well

$$
\begin{aligned}
1-p_\text{s}&=e^{-\lambda_\text{air}}e^{-\lambda_\text{b}},\qquad 1-p_\text{b}=e^{-\lambda_\text{b}}, \\[4pt]
\lambda_\text{air}&=\ln\!\left(\frac{1-p_\text{b}}{1-p_\text{s}}\right) .
\end{aligned}
$$

<a id="theory-10.21.1-p9"></a>
One well holds a share $V_\text{well}/V_\text{susp}$ of the undiluted suspension, or $V_\text{well}/(F\,V_\text{susp})$ after dilution. It therefore represents a volume $V_\text{air}V_\text{well}/(F\,V_\text{susp})$ of air. Divide $\lambda_\text{air}$ by that volume and substitute observed fractions for the probabilities to get [Equation 10.21.1.3](#theory-10.21.1-eq3). With no blank freezing and $F=1$ it reduces to the form printed for one long-running record [[2]](#essd "Creamean et al. (2025) · p. 6948, Eq. 1 · Conversion from frozen fraction to concentration in air, with a leading minus sign."). The handbook for the same instrument prints that formula without the minus sign, which would make positive concentrations negative [[3]](#ins "Creamean et al. (2024) · §2.5, p. 4 · Printed equation without the minus sign or a dilution factor.").

<a id="theory-10.21.1-p10"></a>
Check two limits. Equal unsaturated sample and blank fractions give zero. When both fractions are small, the logarithm approaches $f_\text{s}-f_\text{b}$, and subtracting fractions would do.

<a id="theory-10.21.1-p11"></a>
Dilution weakens the background from the filter and its handling, but not the background in the diluting water. A blank filter carried through the same wash and dilution contains both in the right amounts. Subtract its mean per well, then multiply by $F$. A blank of the water alone leaves the filter background in the answer. Suppose the air added nothing and the filter added 0.1 units per undiluted well. After a tenfold dilution each well has 0.01 from the filter. A water blank misses it. With the volumes below we would report 0.59 per 1000 standard liters instead of zero.

</details>

<a id="theory-10.21.1-p12"></a>
Each of our wells holds 50 µL of an undiluted 8 mL suspension. It represents $27{,}000\times0.050/8=168.75$ standard liters. The logarithm is $\ln(31/24)=0.256$ units per well, so $\widehat C=1.52$ per 1000 standard liters. Without the blank it would be 1.70. Subtracting frozen wells, 7 of 32, would give 1.46. If your air volume was measured at other conditions, [convert it first](inlet-sampling.md#theory-10.1.3-p4).

<a id="theory-10.21.1-p13"></a>
Test your understanding. Fill the wells with 5 µL instead of 50 and ignore the blank. What fraction freezes? The uncorrected mean of 0.288 per well falls tenfold to 0.029, and so does the air each well represents. We predict $p=0.028$, about one well in 32, for the same concentration in air. The 0.25 belonged to the wells.

### How sure are we?

<a id="theory-10.21.1-p14"></a>
Another 32 wells filled from the same suspension could give another count. Give the sample and the blank each its own 97.5% interval, calculated from the binomial distribution with at most 1.25% in each tail. Each misses the true value at most 2.5% of the time, so both hold at least 95% of the time. For the lower limit on the difference, pair the lowest sample mean with the highest blank mean. For the upper limit, do the reverse. Predict what happens if no sample well freezes, or all of them do, before you read the output.

```python
import numpy as np
from scipy.stats import beta, fisher_exact

sample_frozen, sample_wells = 8, 32
blank_frozen, blank_wells = 1, 32
well_volume = 0.050  # mL
suspension_volume = 8.0  # mL
dilution_factor = 1.0
air_volume = 27_000.0  # standard L, 0 °C and 101.32 kPa

per_1000_liters = (
    1000 * dilution_factor * suspension_volume / (well_volume * air_volume)
)


def get_mean_per_well(frozen_fraction):
    with np.errstate(divide="ignore"):  # all frozen gives infinity
        return -np.log1p(-frozen_fraction)


def get_limits(frozen, wells, tail=0.0125):  # 1.25% in each tail
    low = beta.ppf(tail, frozen, wells - frozen + 1) if frozen > 0 else 0.0
    high = (
        beta.isf(tail, frozen + 1, wells - frozen) if frozen < wells else 1.0
    )
    return get_mean_per_well(low), get_mean_per_well(high)


if blank_frozen == blank_wells:
    raise ValueError("All blank wells froze. The background is unresolved.")

blank_mean = get_mean_per_well(blank_frozen / blank_wells)
blank_low, blank_high = get_limits(blank_frozen, blank_wells)
print("Active units per 1000 standard L")
for frozen in (0, sample_frozen, sample_wells):
    sample_mean = get_mean_per_well(frozen / sample_wells)
    sample_low, sample_high = get_limits(frozen, sample_wells)
    estimate = per_1000_liters * (sample_mean - blank_mean)
    low = per_1000_liters * (sample_low - blank_high)
    high = per_1000_liters * (sample_high - blank_low)
    if high < 0:
        decision = "conflict, check the blank and model"
    else:
        decision = f"report {max(low, 0):.2f} to {high:.2f}"
    print(
        f"{frozen:2d} frozen: {estimate:.2f}, "
        f"limits {low:.2f} to {high:.2f}, {decision}"
    )

counts = [
    [sample_frozen, sample_wells - sample_frozen],
    [blank_frozen, blank_wells - blank_frozen],
]
print(
    f"{sample_frozen}/{sample_wells} against {blank_frozen}/{blank_wells}, "
    f"two-sided p-value = {fisher_exact(counts).pvalue:.3g}"
)
```

```text
Active units per 1000 standard L
 0 frozen: -0.19, limits -1.20 to 0.81, report 0.00 to 0.81
 8 frozen: 1.52, limits -0.57 to 3.64, report 0.00 to 3.64
32 frozen: inf, limits 10.98 to inf, report 10.98 to inf
8/32 against 1/32, two-sided p-value = 0.0265
```

<a id="theory-10.21.1-p15"></a>
Check the upper limit first. If it is negative, no concentration fits, so question the blank or the model. Our eight frozen wells against 24 blank ones would give −12.94 to −0.97, a conflict and not a zero. Otherwise raise a negative lower limit to zero. Our counts leave 0 to 3.64 per 1000 standard liters. Does that make the sample no different from the blank? No. The last line gives Fisher’s exact test of equal freezing probabilities. If all 64 wells froze independently with the same probability, then given nine freezes their split would be this uneven, or more so, only 2.6% of the time. The test asks whether the two sets differ, at one temperature chosen in advance. The limits ask by how much, and pay for their guarantee by combining the worst of each interval. A less cautious method could exclude zero. We have evidence that these two sets of wells differ, and a poor measure of how much.

<details class="theory-proof">
<summary>Show full derivation · Exact limits for two sets of wells</summary>

<a id="theory-10.21.1-p16"></a>
Suppose each of $W$ independent wells freezes with probability $p$, and $k$ of them froze. Let $j$ run over possible counts. The lower limit $p_\text{low}$ is the probability at which seeing $k$ or more would happen just 1.25% of the time. The upper limit $p_\text{high}$ does the same for $k$ or fewer.

<a id="theory-10.21.1-eq5" tabindex="-1"></a>
[Equation 10.21.1.5](#theory-10.21.1-eq5) · Limits on one count

$$
\begin{aligned}
\sum_{j=k}^{W}\binom{W}{j}p_\text{low}^{\,j}(1-p_\text{low})^{W-j}&=0.0125, \\[4pt]
\sum_{j=0}^{k}\binom{W}{j}p_\text{high}^{\,j}(1-p_\text{high})^{W-j}&=0.0125 .
\end{aligned}
$$

<a id="theory-10.21.1-p17"></a>
If $k=0$ set $p_\text{low}=0$, and if $k=W$ set $p_\text{high}=1$. The code solves these sums with the beta distribution. For 8 of 32 the limits are 0.101 and 0.459, and for 1 of 32 they are 0.0004 and 0.183. Convert each with [Equation 10.21.1.2](#theory-10.21.1-eq2), which preserves order, so the coverage carries over.

<a id="theory-10.21.1-eq6" tabindex="-1"></a>
[Equation 10.21.1.6](#theory-10.21.1-eq6) · Limits on the difference

$$
\lambda_\text{s,low}-\lambda_\text{b,high}\;\le\;\lambda_\text{air}\;\le\;\lambda_\text{s,high}-\lambda_\text{b,low} .
$$

<a id="theory-10.21.1-p18"></a>
This holds whenever both intervals contain their true means. The chance that either fails is at most $0.025+0.025=0.05$, whatever the two errors have to do with each other. For our counts the limits are $0.10668-0.20265=-0.09597$ and $0.61473-0.00039=0.61434$ units per well. Multiply by 5.93 for units per 1000 standard liters.

</details>

<a id="theory-10.21.1-p19"></a>
Keep one blank well frozen and change the sample count. If no sample well freezes, the estimate is −0.19, because the blank froze more. Keep that value as a warning and report the upper limit, 0.81 per 1000 standard liters. If all freeze, the lower limit is 10.98 and no upper limit exists, because a hundred units per well would look the same. Such results are *censored*, known only from one side. To measure beyond the upper end, dilute the sample and its blank alike. A common rule of thumb puts about one ice-nucleating particle in each liter at −20 °C, with at least tenfold variation between places and times [[4]](#lohmann "Lohmann & Mahrt (2026) · §9.1.6, p. 297 · Fletcher's rule of thumb, attributed there to Fletcher (1962), and its spread."). At that value, undiluted wells like ours would hold over 100 units each and all freeze. To see below the lower end, first test the rest of the suspension, since 32 wells used only a fifth of it. If none is lost and all 160 wells stay liquid, the upper limit falls to 0.16 with the same blank count. Beyond that, sample more air.

<a id="theory-10.21.1-p20"></a>
The blank can also defeat the calculation. If all its wells freeze, we cannot separate the sources. More wells from one blank filter cannot show how much filters differ. Compare several independently handled blank filters. Until then, do not credit the whole excess to the air.

<a id="theory-10.21.1-p21"></a>
These limits cover the counting of wells and nothing else. Differences between filters and errors in air volume, temperature, collection and wash-off come on top. So does clumping, for which dilution gives a partial check. Random spreading predicts that a tenfold dilution lowers the blank-corrected mean per well tenfold. A clear departure means that something in the model fails. Agreement does not rule out clumps, because intact clumps spread at random thin out the same way. The check is also weak here. After tenfold dilution our air sample would freeze only 0.81 of 32 wells on average.

### Read the whole spectrum

<a id="theory-10.21.1-p22"></a>
Follow the same 32 wells from −16 to −24 °C. A frozen well stays frozen, so the count can only rise. Look for the two temperatures that give a bound without an estimate.

<a id="theory-10.21.1-fig1"></a>
![Two panels for synthetic well counts share a temperature axis that cools from −16 °C on the left to −24 °C on the right. The upper panel shows the same 32 sample wells, with 0, 3, 8, 18 and 32 frozen in total. Each bar separates wells frozen earlier from the 0, 3, 5, 10 and 14 newly frozen. Diamonds show 0, 0, 1, 3 and 6 of 32 matched blank wells frozen. The lower panel shows net cumulative active units per 1000 standard liters. At −16 °C there is only an upper limit of 0.81. Estimates are 0.58 at −18 °C, 1.52 at −20 °C and 4.32 at −22 °C, with wide limits that reach zero at −18 and −20 °C. At −24 °C all sample wells are frozen, so an open arrow rises from a lower limit of 9.26 with no estimate.](../../images/ice-nucleating-particles/spectrum.svg)

[**Figure 10.21.1.1.**](#theory-10.21.1-fig1) Synthetic counts from one set of 32 sample wells and a separate matched blank set. Top, the numbers above the bars are cumulative, and dark segments are wells that froze since the previous temperature. Bottom, active units per 1000 standard liters after the blank is removed. Bars show the counting limits calculated above, with negative lower limits raised to zero. Each has at least 95% coverage at its own temperature, not across the whole spectrum. The points are not joined, because nothing was counted between them.

<a id="theory-10.21.1-p23"></a>
Between −18 and −20 °C five more wells froze. Do not report five as the count at −20 °C, which is eight. The points also share wells, so a chance excess at −18 °C is carried to every colder point. Five bars are not five independent measurements. At −24 °C the spectrum has not levelled off. The wells have run out. Six blank wells have frozen here, compared with one in the code, so the lower limit falls from 10.98 to 9.26.

<a id="theory-10.21.1-p24"></a>
Check how a data set marks its ends before you average it. In one public record of filter samples, 0 of 32 and 32 of 32 are not reported, and values below detection appear as −9999. The same code marks temperatures where the blank forced too many corrections [[2]](#essd "Creamean et al. (2025) · p. 6948, and §3.3, p. 6950 · Endpoints not reported, and −9999 used both for values below detection and for bins with too many blank corrections."). So −9999 does not mean zero, nor by itself a low concentration. Gaps between readings matter too. In a [study of filters from Svalbard](../../studies/literature/svalbard-inp/index.md), two curves that passed through all seven reconstructed readings from one filter gave different amounts of simulated cloud ice. Comparing two records adds more problems.

<a id="theory-10.21.2"></a>
## 10.21.2 Sampling windows and freezing modes

### Which question did the other instrument ask?

<a id="theory-10.21.2-p1"></a>
Suppose a second instrument samples the same air and reports a different number. Could both have seen the same particles do the same thing?

<a id="theory-10.21.2-p2"></a>
Take the air first. Suppose our filter ran for a day. It holds only what reached it, so [losses at the inlet](inlet-sampling.md#theory-10.1.1) are missing from every well. A flow chamber instead draws air continuously and counts ice crystals within seconds. One such chamber sampled 1 L min⁻¹ [[5]](#fin "DeMott et al. (2018), Supplement · §S1.7, p. 10 · Sample flow of 1 L min⁻¹ and residence time of about 12 s in the CIC-PNNL chamber."). At our 1.52 per 1000 standard liters the mean wait for one active unit would be about 11 hours at steady concentration, if the flow is in standard liters and collection is perfect. The filter reaches rare units by giving up timing, and the chamber does the reverse.

<a id="theory-10.21.2-p3"></a>
Next, the water. Particles can start ice in several ways, called *freezing modes*. In immersion freezing the particle sits inside a drop before it cools. In *condensation freezing* water condenses on the particle and freezes in the same cold air. In *contact freezing* the particle strikes a supercooled drop. In *deposition nucleation* ice forms from vapor with no liquid seen, although some of it may be liquid freezing in pores [[4]](#lohmann "Lohmann & Mahrt (2026) · §§9.1.2–9.1.3, pp. 291–292 · Contact freezing, deposition nucleation, and pore condensation and freezing."). Our wells test immersion only.

<a id="theory-10.21.2-p4"></a>
What does a flow chamber test? Many, including the commercial SPIN chamber, take in dry particles and pass them between two ice-coated walls at different temperatures. Below water saturation such a chamber mainly tests deposition. Above it, particles can take up water and then freeze, and condensation cannot always be told from immersion. An intercomparison therefore treated chamber data well above water saturation as an *approximation* to immersion freezing [[5]](#fin "DeMott et al. (2018) · §2, p. 6234 · Modes tested on either side of water saturation and the meaning of proximal immersion freezing."). At some settings above saturation, liquid drops in SPIN survive to the detector and must be told apart from ice [[5]](#fin "DeMott et al. (2018), Supplement · §S1.8, pp. 10–11 · The commercially available SPIN chamber and droplets that reach its optical counter."). A matching temperature does not make a matching mode.

### One particle in each drop

<a id="theory-10.21.2-p5"></a>
Some flow instruments separate the growth of liquid drops from freezing. They grow a drop around each particle in warm, humid air and only then cool it. Now $m=1$ in [Equation 10.21.1.1](#theory-10.21.1-eq1). The frozen fraction is ice divided by ice plus liquid drops. If background freezing and classification errors are negligible, it estimates the probability that one particle starts ice. In one such experiment, half of the drops holding kaolinite, a clay mineral, froze at −36.4 °C for particles selected at 200 nm mobility diameter. At 800 nm, half froze at a warmer −34.0 °C [[6]](#kohn "Kohn et al. (2016) · p. 4717, Eq. 2, and §3.2, p. 4721, Fig. 5 · Frozen fraction of single-particle drops and temperatures at which half froze, 236.8 K and 239.2 K."). Size matters, but no sharp line divides one size from the next.

<a id="theory-10.21.2-p6"></a>
Compare that with a quarter of our wells frozen at −20 °C. Nothing conflicts. Each well searched 169 standard liters for a rare active unit, while each drop tested one ordinary particle. In salt tests, small fractions above about −37 °C were within the background of that detector [[6]](#kohn "Kohn et al. (2016) · §3.2, p. 4721 · In salt tests, small fractions above 236 K attributed to the detector background, about 0.1."). A floor at 0.1 of the particles and a floor near one unit per 1000 standard liters are different windows.

<a id="theory-10.21.2-p7"></a>
How much active surface would give that probability? Let $A$ be the surface area of one particle and $n_\text{s}$ the *site density*, the number of active sites per area at a given temperature. If sites are scattered at random over the surface,

<a id="theory-10.21.2-eq1"></a>
[Equation 10.21.2.1](#theory-10.21.2-eq1)

$$
q=1-e^{-n_\text{s}A} .
$$

<a id="theory-10.21.2-p8"></a>
Under this model $n_\text{s}=-\ln(1-q)/A$. Our wells cannot supply $n_\text{s}$, because nobody measured the dust surface in them. When a paper does supply it, ask how the area was found. For kaolinite of 400 and 800 nm, the area measured by gas adsorption was about 3 and 6 times that of a smooth sphere [[7]](#welti "Welti et al. (2012) · §6, p. 9903 · Citing Jiang et al. (2010) for gas-adsorption area relative to the geometric area for 400 and 800 nm kaolinite."). The site density falls by the same factor.

### Two views of the same dust

<a id="theory-10.21.2-p9"></a>
Can two instruments agree when the dust, temperature and mode match? In the FIN-02 workshop of March 2015, many instruments sampled the same dusts. For soil dust from Argentina we can match both temperature and mode. One instrument, PIMCA-PINC, took particles from the air, grew a drop on each and then cooled it. We call it the *flow* instrument. Three others, BINARY, WISDOM and VODCA, froze drops made from one shared liquid sample. That sample was collected over about two hours, before the flow instrument took its turn. BINARY's drops held 0.6 µL. The other two used drops of 4 to 36 pL, over ten thousand times smaller [[5]](#fin "DeMott et al. (2018) · p. 6240, and Supplement §§S1.6, S2.5, S2.8 and S2.9, pp. 9, 15, 17 and 18, with volumes from Table S2, pp. 33–36 · Sampling order, shared liquid sample and the four instruments.").

<a id="theory-10.21.2-p10"></a>
How can one table hold both kinds of result? With one particle per drop, multiply the frozen fraction by the number of particles in the air. With many, take the logarithm and convert the volumes, as we did. Both routes estimate active particles per volume of air if the population and exposure match, particles stay intact, recovery is complete and background is accounted for. The table gives them per cubic centimeter, out of about 3439 particles. The source states no standard temperature or pressure, so these are not our standard liters.

| Instrument | At −31.2 °C | At −32.2 °C | Flow result divided by this one |
| --- | ---: | ---: | ---: |
| PIMCA-PINC, flow | 1151 (+538, −306) | 1574 (+457, −305) | 1 |
| BINARY | 572 (+0, −137) | 641 (+69, −149) | 2.0 and 2.5 |
| WISDOM | 136 (+52, −45) | 179 (+62, −53) | 8.5 and 8.8 |
| VODCA | 89 (±8) | 129 (±9) | 12.9 and 12.2 |

<a id="theory-10.21.2-p11"></a>
At −31.2 °C and in the same mode, the flow result is about 13 times VODCA's [[5]](#fin "DeMott et al. (2018), Supplement · Table S1, p. 29, experiment APC-10, and Table S2, pp. 33 and 35–36, experiment APC-09 · Concentrations and deviations. The ratios are ours."). Choose BINARY as the partner and the factor drops to 2. So “flow against frozen drops” is not one comparison, and 13 is not a correction factor. We also chose the cold end, where discrepancies were largest. Over the full range the authors found some of the workshop’s best agreement for this dust [[5]](#fin "DeMott et al. (2018) · §3.1 and Fig. 4, p. 6243 · Overall agreement and cold end."). The second column is no independent repeat, because both temperatures belong to one spectrum.

<a id="theory-10.21.2-p12"></a>
Do not rank the instruments by the deviations in parentheses, which mean different things. For the flow instrument they describe ice mistaken for liquid and the reverse. For BINARY they are the 5th and 95th percentiles within a 1 °C bin, so “+0” does not mean certainty. For WISDOM and VODCA we use the figure caption’s default interpretation of the bars as 95% confidence intervals [[5]](#fin "DeMott et al. (2018) · Fig. 4, p. 6243, for the general rule, and Supplement §S1.6, p. 9, and §S2.5, p. 15 · Phase classification error for PIMCA-PINC and percentiles within temperature bins for BINARY."). We can now check temperature, air and blanks as explanations. None settles the gap.

<a id="theory-10.21.2-p13"></a>
Could a temperature error explain it? Suppose VODCA's scale were off by a whole degree, and compare its −32.2 °C value with the flow result at −31.2 °C. The ratio is still 8.9. The quoted uncertainties are smaller, 0.3 to 0.5 °C, and VODCA's is a standard deviation [[5]](#fin "DeMott et al. (2018), Supplement · §S1.5, p. 9, for the flow lamina, §S2.5, p. 15, §S2.8, p. 17, and §S2.9, p. 18 · Temperature uncertainties of 0.3 to 0.5 K."). This sensitivity check leaves most of the gap unexplained. It cannot rule out a larger bias.

<a id="theory-10.21.2-p14"></a>
Could the air have changed? The published values already refer to nearly the same particle count. Dividing the flow result, 1151, by 3439 recovers its frozen fraction of about 0.335 [[5]](#fin "DeMott et al. (2018), Supplement · §S1.6, p. 9 and Table S1, p. 29 · Conversion to concentration for APC-10, with a printed fraction of 3.35E-01."). So the gap is not an artifact of different counts. But a shared count cannot show that the mix of particles stayed the same between the two sampling periods. That stays open. So does what happened in the water, where the authors suggest that clumps breaking up, settling or changes to active sites may play a part [[5]](#fin "DeMott et al. (2018) · p. 6252 · Possible reasons why bulk immersion methods do not always agree with PIMCA-PINC.").

<a id="theory-10.21.2-p15"></a>
And the blanks? They were bottled and shipped like the samples, but the tables list no blank counts. For BINARY the authors give a lower working limit of about −28 °C, the 25th percentile freezing temperature of its “pure” water. Both of our temperatures are colder. The authors excluded experiments that overlapped this background too much, and points with too few active units per liter of suspension. These two points passed [[5]](#fin "DeMott et al. (2018) · p. 6240, and Supplement §S2.5, p. 15 · Handling of blanks, the approximate lower temperature limit of 245 K set by pure water, and the exclusion rules."). Passing does not make the background zero. Without blank counts, we cannot tell how much of BINARY's result it supplies.

<a id="theory-10.21.2-p16"></a>
The drop instruments also disagree among themselves. BINARY reports 6.4 times more than VODCA at −31.2 °C, although both froze drops of the same liquid. Loss in the shared sampler alone cannot explain that. Closeness to the flow result does not make BINARY the most reliable.

### When normalizing reverses the answer

<a id="theory-10.21.2-p17"></a>
A second dust shows why the amount of particles must match too. Illite NX is a clay-rich mineral powder. The flow instrument, PIMCA-PINC, and VODCA both have a point at −34.0 °C, but on different days, from air with very different loadings. Which one found the dust more active?

```python
flow = {"active": 83.83, "particles": 400.0, "surface": 134.0}
drops = {"active": 410.0, "particles": 18636.2, "surface": 5568.6}
# active units and particles in cm⁻³, surface in µm² cm⁻³

comparisons = {
    "per volume of air": lambda case: case["active"],
    "per particle": lambda case: case["active"] / case["particles"],
    "per surface area": lambda case: case["active"] / case["surface"],
}
for basis, get_activity in comparisons.items():
    ratio = get_activity(flow) / get_activity(drops)
    print(f"{basis}: flow / VODCA = {ratio:.2f}")
```

```text
per volume of air: flow / VODCA = 0.20
per particle: flow / VODCA = 9.53
per surface area: flow / VODCA = 8.50
```

<a id="theory-10.21.2-p18"></a>
Per volume of air, VODCA reports 4.9 times more. Per particle or per area, the flow instrument reports about 9 times more [[5]](#fin "DeMott et al. (2018), Supplement · Table S1, p. 26, experiment AIDA-10 on 19 March, and Table S2, pp. 31–32, experiment APC-07 on 16 March · Illite NX at −34.0 °C. The ratios are ours."). The ranking reverses because VODCA's air held 47 times more particles and 42 times more surface. A concentration in air mixes how active the dust is with how much of it there was. For the Argentinian dust, the same two instruments share a reference surface of 3038 µm² per cubic centimeter as well as a particle count, so all three ratios agree at 12.9 at −31.2 °C. These areas are for equivalent spheres, with an assumed uncertainty of 25% [[5]](#fin "DeMott et al. (2018) · p. 6242, Eq. 4 · Site density from geometric surface area, with 25% uncertainty assumed for the total area.").

<a id="theory-10.21.2-p19"></a>
Dividing active units by total area approximates a site density only when each particle's freezing probability is small, so that $-\ln(1-q)\approx q$. The flow instrument is outside that range, with frozen fractions of 0.210 for the illite and 0.335 and 0.458 for the Argentinian dust. If all particles had equal areas, [Equation 10.21.2.1](#theory-10.21.2-eq1) would give site densities 12%, 22% and 34% higher. The same limit applies to frozen drops if particles stay intact. BINARY's 0.17 and 0.19 active units per particle would call for about 10% more, VODCA's for less than 2%. Real dust has a range of sizes, so these are not corrections.

<a id="theory-10.21.2-p20"></a>
Normalizing makes the illite comparison fairer but not a matched pair. The date, size distribution and thermal history still differ. Nor do these values for concentrated dust, more than 10 °C colder, belong beside our synthetic result.

### Colder or longer?

<a id="theory-10.21.2-p21"></a>
Our spectrum has a temperature axis and no clock. If each active unit had one fixed freezing temperature, waiting would change nothing. If freezing were a matter of chance per second, more wells would freeze during a pause. Experiments show parts of both [[4]](#lohmann "Lohmann & Mahrt (2026) · §9.1.4, p. 292 · Deterministic and stochastic components of heterogeneous freezing.") [[7]](#welti "Welti et al. (2012) · §3.2, p. 9898 · Frozen fraction rises with residence time at fixed temperature.").

<a id="theory-10.21.2-p22"></a>
Experiments at Lund show it directly. Jakobsson and colleagues held drops of ambient aerosol extract at one temperature. Our [reanalysis of their records](../../studies/literature/lund-freezing/assay-and-pulse.md) weights 30 plates equally and starts with the drops still liquid when the hold began. Of every 100, an average of 12 froze between hours two and ten. A temperature reading alone would have missed them. Our other records differ in time too. The kaolinite drops had about 7 s to freeze [[6]](#kohn "Kohn et al. (2016) · §2.5, p. 4720 · Ice nucleation time of about 7 s."). A plate cooled at 0.33 °C min⁻¹ spends about 3 min on each degree [[3]](#ins "Creamean et al. (2024) · p. 3 · Cooling blocks run at 0.33 °C min⁻¹."). Among the workshop's drops, VODCA cooled at about 10 °C min⁻¹ and WISDOM at 1 °C min⁻¹ [[5]](#fin "DeMott et al. (2018), Supplement · §S2.8, p. 17, and §S2.9, p. 18 · Cooling rates."). Report the cooling rate or holding time beside the temperature.

<details class="theory-proof">
<summary>Show full derivation · How far could cooling rate shift a spectrum?</summary>

<a id="theory-10.21.2-p23"></a>
Take the extreme case in which freezing is pure chance. Every drop has the same freezing rate $\omega(T)$ per unit time at temperature $T$, and all are cooled at a steady rate $c$, a positive number of degrees per unit time. Freezing starts below $T_0$. The rate applies only while a drop is liquid. Its integral over time is the cumulative hazard $H$, so the chance of remaining liquid is $e^{-H}$. Compare [Equation 10.21.1.2](#theory-10.21.1-eq2). Here $-\ln(1-f)$ estimates $H$, which depends on time, and not a fixed number of active units. During cooling $dt=-dT/c$. Let the rate rise tenfold for each $T_{10}$ of cooling.

<a id="theory-10.21.2-eq2" tabindex="-1"></a>
[Equation 10.21.2.2](#theory-10.21.2-eq2) · Accumulated chance on cooling

$$
\begin{aligned}
H(T)&=\frac{1}{c}\int_{T}^{T_0}\omega(T')\,dT' \\[4pt]
&\approx\frac{T_{10}}{\ln 10}\,\frac{\omega(T)}{c} .
\end{aligned}
$$

<a id="theory-10.21.2-p24"></a>
The second line holds well below $T_0$. There the same $H$ needs the same $\omega/c$. Cooling ten times faster therefore shifts that part of the curve colder by $T_{10}$. At a fixed temperature it lowers $H$ tenfold. Applying the volume conversion without background would then give a tenfold lower apparent concentration. With fixed freezing temperatures instead, the curve does not move. Neither limiting model gives a general bound or a correction for VODCA or WISDOM.

</details>

### From active units to cloud ice

<a id="theory-10.21.2-p25"></a>
Would a cloud at −20 °C over our filter contain 1.5 crystals per 1000 standard liters? Not in general. The wells tell us what *could* start ice in water by that temperature. A cloud decides which particles enter drops, how cold they get and for how long. Crystals can fall in from above, stick together or disappear in dry air. Existing ice can also break or splinter into more, which is called [*secondary ice*](../clouds/mixed-phase-clouds.md#theory-6.3.4) [[4]](#lohmann "Lohmann & Mahrt (2026) · §9.4, p. 309 · Secondary ice production."). So a cloud can hold more or fewer crystals than active units with both measurements correct [[8]](#wieder "Wieder et al. (2022) · pp. 9768, 9781 and 9783 · Ice arriving from above, aggregation, sublimation and differences between crystal and active particle concentrations."). Counting crystals needs its own instrument.

### What must match before you compare?

<a id="theory-10.21.2-p26"></a>
You may describe the ratio of two published values, as we did with 13, if you state the conditions. Work down the table before naming a cause. If a row fails and cannot be repaired, keep the ratio but do not blame an instrument or the dust, or use it as a correction.

| Check | What goes wrong otherwise | Repair, if any |
| --- | --- | --- |
| Temperature | A steep spectrum turns an offset into a large factor | Estimate sensitivity from nearby points |
| Mode and humidity | Deposition is compared with immersion | None by calculation |
| Time or cooling rate | Longer exposure freezes more | State both. Repeat at another rate. |
| Particles per drop, for a concentration | A well fraction is multiplied by a particle count | One particle per drop and negligible background: multiply the frozen fraction by particles per volume of air. Many per drop: use [Equation 10.21.1.3](#theory-10.21.1-eq3). |
| Particles per drop, for a probability | A well fraction is read as one particle’s chance | Use [Equation 10.21.1.1](#theory-10.21.1-eq1) with a known number of identical, independent particles and negligible background. Otherwise leave it unknown. |
| Loading | More dust looks like more active dust | Divide by particle number or area |
| Air sampled | Different hours, inlets or standard volumes | Overlap the hours, convert the volumes and keep only sizes that both inlets pass. Without size data, inlet differences remain. |
| Blank and end points | Background or a full plate is read as signal | Report limits, not substitute values. If the upper limit is negative, report a conflict. |

<a id="theory-10.21.2-p27"></a>
What can a reported frozen fraction establish? By itself, what share of the tested drops froze by a stated temperature. A matched blank and the volumes turn it into active units per volume of air, with limits. If instead each drop held one particle and the background was negligible, it estimates a particle’s freezing probability. A random-site model and a measured area then give a site density. None of these is a count of ice in a cloud.

> A frozen fraction describes the drops that were tested. Before comparing it, report what each drop held, the blank, the temperature and time, the freezing mode and the air volume. Where no drops or all drops froze, report a limit, or a conflict if no concentration fits.

<a id="theory-10.21.2-p28"></a>
How many ice crystals are in the cloud? An aircraft probe can count them in flight, but only if we know how much air passed through its beam, which images are ice and which are water, and whether crystals shattered on the probe itself. The next section, on [airborne cloud probes](airborne-cloud-probes.md), takes up those questions.

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="vali"></a>
[1] G. Vali (2019). “Revisiting the differential freezing nucleus spectra derived from drop-freezing experiments: methods of calculation, applications, and confidence limits.” *Atmospheric Measurement Techniques* 12, 1219–1231. [doi:10.5194/amt-12-1219-2019](https://doi.org/10.5194/amt-12-1219-2019). P. 1221, Eqs. 3–4. [Return to the cumulative concentration](#theory-10.21.1-p5).

<a id="essd"></a>
[2] J. M. Creamean, C. C. Hume, M. Vazquez and A. Theisen (2025). “Long-term measurements of ice nucleating particles at Atmospheric Radiation Measurement (ARM) sites worldwide.” *Earth System Science Data* 17, 6943–6963. [doi:10.5194/essd-17-6943-2025](https://doi.org/10.5194/essd-17-6943-2025). P. 6948, Eq. 1 and reporting rules, and §3.3, p. 6950. Return to [the conversion, in the first derivation](#theory-10.21.1-p9) or [the end points](#theory-10.21.1-p24).

<a id="ins"></a>
[3] J. M. Creamean, T. C. J. Hill, C. C. Hume and T. Devadoss (2024). *Ice Nucleation Spectrometer (INS) Instrument Handbook*. DOE/SC-ARM-TR-278, U.S. Department of Energy, Atmospheric Radiation Measurement user facility. [Open the handbook](https://www.osti.gov/servlets/purl/1846263). P. 3 and §2.5, p. 4. Return to [the missing sign, in the first derivation](#theory-10.21.1-p9) or [the cooling rate](#theory-10.21.2-p22).

<a id="lohmann"></a>
[4] U. Lohmann and F. Mahrt (2026). *An Introduction to Clouds*, 2nd ed. Cambridge University Press. [doi:10.1017/9781009485654](https://doi.org/10.1017/9781009485654). §§9.1.2–9.1.4, pp. 291–292, §9.1.6, p. 297 and §9.4, p. 309. Return to [the rule of thumb](#theory-10.21.1-p19), [the freezing modes](#theory-10.21.2-p3), [time and temperature](#theory-10.21.2-p21) or [secondary ice](#theory-10.21.2-p25).

<a id="fin"></a>
[5] P. J. DeMott, O. Möhler, D. J. Cziczo and coauthors (2018). “The Fifth International Workshop on Ice Nucleation phase 2 (FIN-02): laboratory intercomparison of ice nucleation measurements.” *Atmospheric Measurement Techniques* 11, 6231–6257. [doi:10.5194/amt-11-6231-2018](https://doi.org/10.5194/amt-11-6231-2018), with its [Supplement](https://doi.org/10.5194/amt-11-6231-2018-supplement). Pp. 6234, 6240, 6242, 6243 and 6252. Supplement §§S1.5–S1.8, S2.5, S2.8 and S2.9, Table S1, pp. 26 and 29, and Table S2, pp. 31–36, by printed page. Return to [the sampled air](#theory-10.21.2-p2), [the chamber's modes](#theory-10.21.2-p4), [the instruments](#theory-10.21.2-p9), [the Argentinian dust](#theory-10.21.2-p11), [the deviations](#theory-10.21.2-p12), [temperature errors](#theory-10.21.2-p13), [possible causes](#theory-10.21.2-p14), [the blanks](#theory-10.21.2-p15), [the illite reversal](#theory-10.21.2-p18) or [the cooling rates](#theory-10.21.2-p22).

<a id="kohn"></a>
[6] M. Kohn, U. Lohmann, A. Welti and Z. A. Kanji (2016). “Immersion mode ice nucleation measurements with the new Portable Immersion Mode Cooling chAmber (PIMCA).” *Journal of Geophysical Research: Atmospheres* 121, 4713–4733. [doi:10.1002/2016JD024761](https://doi.org/10.1002/2016JD024761). P. 4717, Eq. 2, §2.5, p. 4720, and §3.2, p. 4721, Fig. 5. Return to [single particles](#theory-10.21.2-p5), [the detector background](#theory-10.21.2-p6) or [the exposure time](#theory-10.21.2-p22).

<a id="welti"></a>
[7] A. Welti, F. Lüönd, Z. A. Kanji, O. Stetzer and U. Lohmann (2012). “Time dependence of immersion freezing: an experimental study on size selected kaolinite particles.” *Atmospheric Chemistry and Physics* 12, 9893–9907. [doi:10.5194/acp-12-9893-2012](https://doi.org/10.5194/acp-12-9893-2012). §3.2, p. 9898, and §6, p. 9903. Return to [the surface area](#theory-10.21.2-p8) or [time and temperature](#theory-10.21.2-p21).

<a id="wieder"></a>
[8] J. Wieder, N. Ihn, C. Mignani and coauthors (2022). “Retrieving ice-nucleating particle concentration and ice multiplication factors using active remote sensing validated by in situ observations.” *Atmospheric Chemistry and Physics* 22, 9767–9797. [doi:10.5194/acp-22-9767-2022](https://doi.org/10.5194/acp-22-9767-2022). Pp. 9768, 9781 and 9783. [Return to cloud ice](#theory-10.21.2-p25).
