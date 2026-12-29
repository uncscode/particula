---
theorySection: true
theorySymbols:
  F: local-cumulative-share@theory-17.2.1-p2
  V: local-total-liquid-volume@theory-17.2.1-p2
  v: local-group-liquid-volume@theory-17.2.1-p2
  i: local-size-group@theory-17.2.1-p2
  D: diameter@theory-17.2.1-p2
  p: local-chosen-share@theory-17.2.1-p3
  c: local-cutoff-diameter@theory-17.2.1-p12
  r: local-liquid-fraction-kept@theory-17.2.2-p4
  s: local-solute-mass@theory-17.2.2-p9
  M: local-nonvolatile-mass@theory-17.2.2-p14
  R: local-unaccounted-mass@theory-17.2.2-p14
  k: local-recovery-place@theory-17.2.2-p14
  m: local-mean-mass-per-ground-area@theory-17.2.2-p18
  A: local-ground-area@theory-17.2.2-p18
  j: local-strip-index@theory-17.2.2-p18
description: See why two sprays with the same volume median can hold different shares of fine drops, and why neither share says where the material went.
---

# 17.2 Agricultural spray spectra and drift observations

<a id="theory-17.2"></a>
<a id="theory-17.2-fig1"></a>
![Each vessel represents all the liquid in one invented spectrum, sorted by drop size. The same 300 µm line halves both. Drops below 150 µm hold 2.0% of the liquid in the narrow size spectrum and 14.0% in the broad one.](../../images/spray-spectra/toc.svg)

<a id="theory-17.2-p1"></a>
Imagine two reports of agricultural spray sizes, each drawn as a smooth curve. Both give the same volume median diameter, 300 µm. In each spray, half of the liquid is in drops smaller than that. The two vessels sort the liquid by drop diameter, with the smallest drops at the bottom. The shaded layer at the bottom holds the liquid from drops below 150 µm. Its top edge stands at 2.0% of the full height in one vessel and 14.0% in the other. Neither report is wrong. The median marks the middle of the liquid and says little about how far the rest spreads. Each vessel is drawn full, so the picture does not say which spray has more liquid.

<a id="theory-17.2-p2"></a>
Must the two sprays leave the same amounts in the air, on the leaves and on the soil? Equal medians do not require it. The different shares do not show that the amounts differ, either. A *spectrum* divides the measured liquid among drop sizes. A *budget* says where the material ended up, on the crop, on the ground or somewhere else. Some of it may *drift*, which here means that the air carries it beyond the field. A budget needs its own measurements. The examples use invented data until we reach a [published drift observation](#theory-17.2.2-p21).

## Knowledge graph

<a id="theory-17.2-p6"></a>
How can the median rise when no drop grows? The first two cases show how. The third asks where the material went. In case 2 the drops carry *solute*, material dissolved in the liquid, which does not evaporate here. There are ten small drops and one large one. In arbitrary units of length, the small ones shrink from diameter 2 to 1 and the large one from 4 to 3. Take the volume of a drop of diameter 1 as one unit. Volume grows with the cube of diameter, so each small drop starts with 8 units of liquid and the large one with 64. Each unit of liquid initially carries one unit of solute mass. Each dot represents 8 solute units.

<a id="theory-17.2-fig2"></a>
<img src="../../images/spray-spectra/graph.svg" width="440" alt="Four linked panels compare three invented cases. Case 1: leaving out drops of 100 micrometres or less keeps 95.7% of the liquid and moves the liquid median from 300 to 311 micrometres, though no drop changes. Case 2: every drop shrinks and liquid falls from 144 to 37, while solute stays 144. The large drop’s share of liquid rises from 44 to 73 percent. The liquid median rises from 2 to 3 and the solute median falls from 2 to 1. Two breaks show that sizes cannot tell us location and the mass totals belong to separate examples. Case 3, a separate recovery record, finds 88 of 100 mass units: 62 on crop, 20 on ground inside the field and 6 outside the field. The remaining 12 could reflect unmeasured places or recording error. Cases 2 and 3 both track mass, but not the same mass." />

<a id="theory-17.2-p3"></a>
Follow the panels by number. Panel 1 takes the broad spectrum from the opening picture and leaves out the smallest drops, shown as dashed circles. In panel 2 every drop shrinks, and each small one loses a greater fraction of its liquid than the large one. Both arrows lead to the box in the middle. Each time the liquid median rises, although no drop has grown.

<a id="theory-17.2-p5"></a>
Panel 2 weighs its eleven drops in two ways, by liquid volume and by solute mass. The ten small drops and one large drop start with $10\times8+64=144$ units of liquid volume and 144 units of solute mass. The liquid falls to 37 and the solute stays at 144. The small drops still carry more than half the solute, so the diameter that marks the middle of its mass falls as they shrink.

<a id="theory-17.2-p4"></a>
The scales in the middle box sort by *size*. We go from small drops to large and add up liquid or solute until we reach half of its total. Panel 3 sorts by *place*, and a drop size carries no address. The two breaks below the scales mark the limits of the comparison. Case 2 follows 144 units of solute. Case 3 starts a separate budget with 100 units of mass. We begin with what one median can tell us.

<a id="theory-17.2.1"></a>
## 17.2.1 Volume percentiles and unresolved tails

### What does the median promise?

<a id="theory-17.2.1-p1"></a>
Line up all the drops from small to large and add up their liquid as you go. The size at which the running total reaches or passes half is the *volume median diameter* (VMD). A training manual for aerial applicators describes the smooth case, with half of the spray volume in smaller drops and half in larger ones [[1]](#oconnor "O'Connor-Marer (2014 version) · p. 35, Classification of Droplet Size · Half of the spray volume lies in droplets smaller than the volume median diameter."). Liquid counts here, not the number of drops. [Volume grows with the cube of the diameter](../properties/modes-moments.md#theory-3.2.1-p2), so one 300 µm drop counts as much as eight drops of 150 µm.

<a id="theory-17.2.1-p2"></a>
Sort the drops into size groups. Group $i$ has diameter $D_i$ and holds the liquid volume $v_i$. The total measured volume is $V$, which must be more than zero. Let $F_V(d)$ be the share of that volume in drops of diameter $d$ or smaller. It runs from 0 to 1 and never falls as $d$ grows. The *lower tail* is the end of the spectrum with the small drops. We measure it by the share $F_V(d)$ at a small diameter that we choose, here 150 µm.

<a id="theory-17.2.1-p3"></a>
Turn the question around to get a percentile. Choose a share $p$ with $0<p<1$. The diameter $D_{Vp}$ is the smallest one at which the running total reaches or passes $p$. We call this the *first crossing*. The two definitions are

<a id="theory-17.2.1-eq1"></a>
[Equation 17.2.1.1](#theory-17.2.1-eq1)

$$
\begin{aligned}
F_V(d)&=\frac{1}{V}\sum_{D_i\le d}v_i,\\
D_{Vp}&=\min\{d:F_V(d)\ge p\}.\rule[-1em]{0pt}{1em}
\end{aligned}
$$

<a id="theory-17.2.1-p4"></a>
The subscript is usually written in percent. So $p=0.5$ gives $D_{V50}$, the volume median, and $p=0.1$ gives $D_{V10}$. For a smooth curve the sum becomes an integral. No single diameter then holds a share of its own, so “below” and “at or below” mean the same share. Exactly half of the liquid lies below the median, and a tenth lies below $D_{V10}$. With separate groups the two can differ. The running total can jump past one half, so more than half may lie at or below the median.

<a id="theory-17.2.1-p5"></a>
Suppose that we know only $D_{V50}=300$ µm. What share lies at or below 150 µm? The running total has not yet reached one half, so $0\le F_V(150)<0.5$. That is all. The share can be zero, and it can come as close to 50% as you like without reaching it. The manual makes the same point for one example size. Its median alone does not give the volume below a smaller diameter [[1]](#oconnor "O'Connor-Marer (2014 version) · pp. 35–36 · The median does not tell how much volume lies below a separate, smaller diameter."). The bound is our own step.

<details class="theory-proof">
<summary>Show full derivation · Why the median leaves the tail open</summary>

<a id="theory-17.2.1-p6"></a>
Compare a chosen diameter $d$ with the percentile $D_{Vp}$. If $d$ is at or above $D_{Vp}$, the running total had already reached $p$ and cannot have fallen since. So $F_V(d)\ge p$. In the other direction, if $F_V(d)\ge p$, then $d$ is one of the diameters in the set of [Equation 17.2.1.1](#theory-17.2.1-eq1), and $D_{Vp}$ is the smallest of them. The two statements say the same thing.

<a id="theory-17.2.1-eq2" tabindex="-1"></a>
[Equation 17.2.1.2](#theory-17.2.1-eq2) · A percentile is a yes-or-no test

$$
F_V(d)\ge p\quad\Longleftrightarrow\quad d\ge D_{Vp}.\rule[-1em]{0pt}{1em}
$$

<a id="theory-17.2.1-p7"></a>
Since 150 is less than 300, the test fails at one half, and $F_V(150)<0.5$. To see that every smaller share is possible, build a spray from two sizes. Put a share $a$ of the liquid at 150 µm and the rest at 300 µm. For any $a$ from 0 up to but not including 0.5, the median is 300 µm and $F_V(150)=a$. At $a=0.5$ the first crossing jumps to 150 µm. One half is therefore a limit that this median never lets the share reach.

<a id="theory-17.2.1-p8"></a>
The strict sign depends on the rule for ties. Put half of the liquid at 100 µm and half at 500 µm. The first crossing gives a median of 100 µm. A rule that takes the midpoint gives 300 µm, and then exactly half lies at or below 150 µm. If the rule guarantees at least half the liquid on each side, including ties, you can still write $F_V(150)\le0.5$. Rounding matters less here. If “300” stands for any value from 295 to 305 µm, the median is still well above 150, and the bound holds for a first crossing.

</details>

### A tenth percentile puts a bound on the tail

<a id="theory-17.2.1-p9"></a>
A second percentile narrows the range without fixing the share. Go back to the two sprays of the opening. Call the one with 2.0% below 150 µm *narrow* and the one with 14.0% *broad*. Both are *lognormal* by liquid volume. For a randomly chosen unit of liquid volume, the logarithm of its drop’s diameter follows a normal distribution. The *geometric standard deviation* $\sigma_g$ sets its width, 1.4 for the narrow spray and 1.9 for the broad one. A normal distribution is symmetric, so its mean and median coincide, here at $\ln(300)$ when we express diameters in µm. Its tenth percentile lies about 1.282 standard deviations lower. Moving down one standard deviation in log diameter divides the diameter by $\sigma_g$, so $D_{V10}\approx300\,\sigma_g^{-1.282}$ µm.

<a id="theory-17.2.1-p18"></a>
That gives 195 µm for the narrow spray. Since 150 lies below that, less than 10% of its liquid is at or below 150 µm. The broad spray has $D_{V10}=132$ µm. Its share must be at least 10% and still less than 50%. Those two ranges do not overlap. For the shares themselves we need the curves at 150 µm.

<a id="theory-17.2.1-fig1"></a>
![Line plot of two invented spectra: percent of liquid volume at or below each diameter, on a logarithmic axis from 60 to 1500 micrometres. The solid narrow curve and dashed broad curve cross at 300 micrometres and 50 percent, so their volume medians match. At 150 micrometres the broad curve is at 14.0 percent and the narrow curve at 2.0 percent.](../../images/spray-spectra/plot.svg)

[Figure 17.2.1.1](#theory-17.2.1-fig1) · The two invented sprays, drawn as running totals of liquid volume. Both are lognormal in volume with a median of 300 µm. The geometric standard deviation $\sigma_g$ is 1.4 for the narrow spray and 1.9 for the broad one. Percentages refer to the full liquid volume of each spray.

<a id="theory-17.2.1-p10"></a>
Read the plot upward at 150 µm. The curves stand at 2.0% and 14.0%, both inside the ranges we just found. To calculate them, count the standard deviations of log diameter from the median to 150 µm, $\ln(150/300)/\ln\sigma_g$. This gives $-2.06$ for the narrow spray and $-1.08$ for the broad one. The share of the standard normal distribution at or below that point is the share of liquid at or below 150 µm. We keep the unrounded values in the calculation and round only what we print.

<a id="theory-17.2.1-p22"></a>
The curves meet at 300 µm because we made them do so. A $\sigma_g$ of 1 would mean no spread at all. As $\sigma_g$ shrinks towards 1, all drops approach 300 µm and the share below 150 µm goes to zero. As it grows without limit, the share climbs towards 50% and never gets there. We chose 150 µm only to compare the curves. It does not mark drops that drift or drops that are safe.

### What was too small or too coarse to see?

<a id="theory-17.2.1-p11"></a>
Real reports often come in *bins*. A bin is a range of diameters reported with one total, so we cannot see how the liquid is spread inside it. Suppose that 40% of the liquid lies at or below 250 µm and 65% at or below 350 µm. The bin between them holds 25%, and the first crossing of one half lies in it, above 250 and at or below 350 µm. A single number needs a guess about the liquid inside the bin. A straight line in diameter gives 290 µm, and a straight line in the logarithm of diameter gives 286 µm. Two reports of the same bins can therefore print different medians. The running total never falls and stands at 40% at the 250 µm edge, so the share at or below 150 µm can be anything from 0 to 40%.

<a id="theory-17.2.1-p12"></a>
A report can also have a *cutoff*, a diameter $c$ at or below which nothing is counted. [Drops below a cutoff are unseen, not absent](../dynamics/breakup-fragments.md#theory-5.5.3-p3). If the report calls the counted liquid 100%, it has changed the whole that its percentages refer to. Take the counted liquid up to $d$ and divide by all the counted liquid. Write $F_{V,c}(d)$ for this reported share. The $V$ still stands for liquid volume, and the $c$ marks the cutoff. For $d\ge c$ and $F_V(c)<1$,

<a id="theory-17.2.1-eq3"></a>
[Equation 17.2.1.3](#theory-17.2.1-eq3)

$$
F_{V,c}(d)=\frac{F_V(d)-F_V(c)}{1-F_V(c)}.\rule[-1em]{0pt}{1em}
$$

<a id="theory-17.2.1-p13"></a>
Cut the broad spray at 100 µm, which hides 4.35% of its liquid. Another 9.66% lies between 100 and 150 µm. Of the counted liquid, that is $9.66/95.65=10.1\%$. So 14.0% of all the liquid and 10.1% of the counted liquid describe the same original spectrum. The [median of what is left](../properties/modes-moments.md#theory-3.2.2-p10) moves up from 300 to 311 µm. A sharp lower cutoff can never lower a percentile or raise the share at or below a given size. The equation assumes a sharp edge. An instrument that loses sensitivity gradually needs a detection curve instead.

<a id="theory-17.2.1-p19"></a>
Can we undo the cutoff? Only with the hidden share $F_V(c)$, which the counted drops do not contain, and only at and above $c$. There $F_V(d)=F_V(c)+[1-F_V(c)]\,F_{V,c}(d)$. Below $c$ the original curve stays unknown. Suppose that a cutoff at 100 µm hides 20% of the liquid. All of it could be in drops of 60 µm, or all of it in drops of 90 µm. The counted records are the same, and so is every restored share from 100 µm up. Yet the share at or below 75 µm is 20% in the first case and zero in the second.

<a id="theory-17.2.1-p20"></a>
Where on the full curve is the median of the counted liquid? Set $F_{V,c}(d)=0.5$ in [Equation 17.2.1.3](#theory-17.2.1-eq3) and solve for $F_V(d)$. The result is a target, $F_V(c)+0.5\,[1-F_V(c)]$, the hidden share plus half of the counted liquid. On a continuous curve, the median is the first diameter at which the running total equals the target. Separate groups can jump past it. Then take the first diameter at which the running total reaches or exceeds the target. Suppose that 20% of all the liquid is hidden and two counted groups hold 50% and 30% of all the liquid, the smaller drops first. The target is $20\%+0.5\times80\%=60\%$. The running total jumps from 20% to 70% at the first counted group, so the median is the diameter of that group.

### Run it, then move the cutoff

<a id="theory-17.2.1-p14"></a>
The program repeats the calculation for our two sprays, whose curves are continuous. For the broad spray the target is $4.35\%+0.5\times95.65\%\approx52.2\%$ of all the liquid. The full curve reaches that share above 300 µm, so the median moves up by about 11 µm. Will the narrow one move by more or less?

```python
from math import log
from statistics import NormalDist

volume_median_diameter = 300.0  # micrometers
comparison_diameter = 150.0  # micrometers
lower_cutoff_diameter = 100.0  # micrometers
if not 0 < lower_cutoff_diameter < comparison_diameter:
    raise ValueError("Keep the cutoff positive and below the comparison size.")
standard_normal = NormalDist()


def volume_fraction_below(diameter, geometric_standard_deviation):
    """Return the fraction of total liquid volume in smaller drops."""
    standardized_log_diameter = log(diameter / volume_median_diameter) / log(
        geometric_standard_deviation
    )
    return standard_normal.cdf(standardized_log_diameter)


def diameter_at_volume_fraction(volume_fraction, geometric_standard_deviation):
    """Return the diameter below which this volume fraction lies."""
    return volume_median_diameter * geometric_standard_deviation ** (
        standard_normal.inv_cdf(volume_fraction)
    )


spectrum_widths = {"Narrow": 1.4, "Broad": 1.9}
for spectrum_name, geometric_standard_deviation in spectrum_widths.items():
    fine_fraction = volume_fraction_below(
        comparison_diameter, geometric_standard_deviation
    )
    omitted_fraction = volume_fraction_below(
        lower_cutoff_diameter, geometric_standard_deviation
    )
    counted_fraction = 1.0 - omitted_fraction
    reported_median_diameter = diameter_at_volume_fraction(
        omitted_fraction + 0.5 * counted_fraction, geometric_standard_deviation
    )
    reported_fine_fraction = (
        fine_fraction - omitted_fraction
    ) / counted_fraction
    print(f"{spectrum_name} spectrum")
    print(f"  Total volume below {comparison_diameter:g} um: {fine_fraction:.2%}")
    print(f"  Volume omitted below {lower_cutoff_diameter:g} um: {omitted_fraction:.2%}")
    print(f"  Median of counted volume: {reported_median_diameter:.1f} um")
    print(f"  Counted volume below {comparison_diameter:g} um: {reported_fine_fraction:.2%}")
```

```text
Narrow spectrum
  Total volume below 150 um: 1.97%
  Volume omitted below 100 um: 0.05%
  Median of counted volume: 300.1 um
  Counted volume below 150 um: 1.92%
Broad spectrum
  Total volume below 150 um: 14.01%
  Volume omitted below 100 um: 4.35%
  Median of counted volume: 310.7 um
  Counted volume below 150 um: 10.10%
```

<a id="theory-17.2.1-p15"></a>
The narrow report hardly changes, because it has almost nothing below 100 µm to lose. The broad one changes in both numbers, though no drop changed size.

<a id="theory-17.2.1-p21"></a>
When you change an input, keep the cutoff below the comparison size. At $d=c$, [Equation 17.2.1.3](#theory-17.2.1-eq3) correctly gives a counted share of zero, but the program accepts only a strictly smaller cutoff and stops if the two are equal. Now set `lower_cutoff_diameter = 50.0`. The broad report moves closer to the full spray. Only 0.26% of its liquid is hidden, the median comes back to 300.6 µm, and the counted share below 150 µm rises to 13.78%. The 0.00% now printed for the narrow spray is rounded, not a true zero.

<a id="theory-17.2.1-p16"></a>
Put the cutoff back to 100 µm and set `comparison_diameter = 300.0`. Both total shares are 50.00%, as the median requires. Will the counted shares be higher or lower? They are 49.97% and 47.73%, and the broad spray, which hides more, falls further.

<a id="theory-17.2.1-p17"></a>
We now know how the liquid was divided among drops when it was measured. We do not know where any drop went. The spectrum weighted each drop by its liquid, and liquid can evaporate. To follow the material, we have to change what we count.

<a id="theory-17.2.2"></a>
## 17.2.2 Evaporation, deposition and observed drift

### How the liquid median can rise as every drop shrinks

<a id="theory-17.2.2-p1"></a>
Take eleven drops, ten of diameter 2 and one of diameter 4, in any unit of length. Measure liquid in units in which a drop of diameter 1 holds 1. The ten small drops hold $10\times2^3=80$, and the large one holds $4^3=64$. The small drops hold more than half, so the liquid median is 2.

<a id="theory-17.2.2-p2"></a>
Now let liquid evaporate until the small drops have diameter 1 and the large one has diameter 3. We chose these sizes. They do not come from a drying law. The small drops now hold 10 and the large one 27. Every drop has shrunk. What happened to the median?

| Group | Diameter | Liquid volume | Share of liquid | Solute mass |
| --- | ---: | ---: | ---: | ---: |
| Ten small drops | 2 → 1 | 80 → 10 | 56% → 27% | 80 → 80 |
| One large drop | 4 → 3 | 64 → 27 | 44% → 73% | 64 → 64 |
| Together | | 144 → 37 | 100% | 144 → 144 |

<a id="theory-17.2.2-p3"></a>
It rose from 2 to 3. The small drops kept one eighth of their liquid, and the large one kept 27/64, or 42%. The large drop now holds most of what is left, so the halfway point has *switched* to it. No drop grew. The *weights* changed. But a switch is not yet a rise. The median rose because the large drop, now at 3, is still larger than the old median of 2. Let the same eleven drops shrink to 0.8 and 1.9 instead. The small ones then hold $10\times0.8^3=5.12$ and the large one $1.9^3\approx6.86$. The median switches to the large drop again, and this time it falls, from 2 to 1.9.

<a id="theory-17.2.2-p4"></a>
Let $r_1$ and $r_2$ be the fractions of liquid that the small and the large drops keep, each more than 0 and less than 1. Their volumes at the start are $v_1$ and $v_2$. Which group contains the median now? A prime marks a value after shrinkage. As long as the small drops stay smaller, read the new running total $F_V'$ at their new diameter $D_1'$,

<a id="theory-17.2.2-eq1"></a>
[Equation 17.2.2.1](#theory-17.2.2-eq1)

$$
F_V'(D_1')=\frac{r_1v_1}{r_1v_1+r_2v_2}.\rule[-1em]{0pt}{1em}
$$

<a id="theory-17.2.2-p5"></a>
In the table it is $10/37\approx27\%$, less than half, so the median is in the large group. Now follow the solute. As on the map, start with one unit of solute mass per unit of liquid volume in every drop. In the theory of solution drops, the moles of a nonvolatile solute stay the same while the diameter of the drop changes [[2]](#sp "Seinfeld & Pandis (2016) · §17.1.3, p. 712, Eq. 17.11, and p. 713 · Moles of nonvolatile solute stay fixed as the drop diameter changes."). We assume in addition that none of it reacts or leaves the drop, that it takes up no appreciable volume, and that drops neither merge nor split. The small drops still carry 80 of the 144 units, or 56%. Counted by solute, the median falls with the drops, from 2 to 1.

<a id="theory-17.2.2-p6"></a>
So the two measures of the same drops moved in opposite directions. Anyone who reads the final liquid shares as shares of the material would give the small drops 27% instead of 56%. The two groups have matching liquid and solute shares only when their concentrations agree. For each group, divide its total solute mass by its total liquid volume. Here the small drops have become more than three times as concentrated as the large one.

<details class="theory-proof">
<summary>Show full derivation · When the median switches, and when it rises</summary>

<a id="theory-17.2.2-p7"></a>
By the first-crossing rule, the median starts in the small group if that group holds at least half of the liquid, $v_1\ge v_2$. It ends in the large group if the small one holds less than half at the end. By [Equation 17.2.2.1](#theory-17.2.2-eq1), that means $r_1v_1<r_2v_2$. Divide the first condition by $v_2$ and the second by $r_1v_2$, and join them.

<a id="theory-17.2.2-eq2" tabindex="-1"></a>
[Equation 17.2.2.2](#theory-17.2.2-eq2) · The median moves from the smaller drops to the larger ones

$$
1\le\frac{v_1}{v_2}<\frac{r_2}{r_1}.\rule[-1em]{0pt}{1em}
$$

<a id="theory-17.2.2-p8"></a>
In the table $80/64=1.25$, and $(27/64)/(1/8)=3.375$. Both conditions hold, so the median switches to the large group. For it to *rise*, the large drops must also end up larger than the small drops were at the start, $D_2'>D_1$. Here $3>2$. In the case that ends at 0.8 and 1.9, $r_2/r_1=(1.9/4)^3/(0.8/2)^3\approx1.67$. That is still above 1.25, so the median switches. But $1.9<2$, and it falls. We assumed that the small drops stay smaller than the large ones. If both groups keep the same fraction, $r_2/r_1=1$ and no value of $v_1/v_2$ fits. The median then shrinks with the drops.

<a id="theory-17.2.2-p9"></a>
Can the solute median rise too? Keep every drop in the count. Give group $i$ a fixed solute mass $s_i$, and let $F_s(d)$ be the share of all the solute in drops of diameter $d$ or smaller. A group that was at or below $d$ before drying is still there afterwards, with the same mass. Others may join it. With a prime for the dried drops,

<a id="theory-17.2.2-eq3" tabindex="-1"></a>
[Equation 17.2.2.3](#theory-17.2.2-eq3) · Fixed weights, shrinking drops

$$
F_s'(d)\ge F_s(d)\quad\text{for every }d.
$$

<a id="theory-17.2.2-p10"></a>
The running total reaches one half no later than before, so the solute median cannot rise. With a finite number of groups, every one of them now smaller, it must fall. The proof fails if drops leave the count. If a cutoff excluded diameters of 1 or less, all eleven would count at the start but only the large one after drying, and the measured solute median would rise from 2 to 3. In the table every drop stays in the count. The *liquid* median rises there because the liquid shares change, and the large drop’s final diameter of 3 exceeds the starting median of 2.

</details>

<a id="theory-17.2.2-p11"></a>
A budget of the liquid and a budget of the solute answer different questions. The liquid went from 144 to 37 units, so evaporation removed 107 units of liquid volume, about 74%. The solute stayed at 144 units. The loss of liquid therefore gives no measure of solute carried out of the field. If the material itself can evaporate, it is no longer nonvolatile, and its vapour needs an entry of its own.

### A separate budget for 100 units of mass

<a id="theory-17.2.2-p12"></a>
Leave the eleven drops behind. We now sort by place, not by size, and we start a new invented case with 100 units of one nonvolatile material. Later, 62 units are found on the crop, 20 on the ground inside the field and 6 outside it. The three amounts refer to the same time and the same material.

<a id="theory-17.2.2-p13"></a>
Each entry covers a distinct place. Add only the first three rows to find the total recovered.

| Place | Units of material |
| --- | ---: |
| On the crop | 62 |
| On the ground inside the field | 20 |
| Found outside the field | 6 |
| **Found altogether** | **88** |
| **Not accounted for** | **12** |
| **At the start** | **100** |

<a id="theory-17.2.2-p14"></a>
Write $M_0$ for the mass at the start and $M_k$ for the mass found in place $k$. Subtract the recovered mass to find the *residual* $R$, the amount unaccounted for.

<a id="theory-17.2.2-eq4"></a>
[Equation 17.2.2.4](#theory-17.2.2-eq4)

$$
R=M_0-\sum_kM_k=100-88=12.
$$

<a id="theory-17.2.2-p15"></a>
Did 18 units leave the field, the 6 found outside plus the 12? We cannot say. We know only about the 6. The 12 are what subtraction left over, and subtraction gives no address. They may have come down beyond the last sample. They may still be in the air, or on surfaces inside the field that nobody sampled. Some may have been lost in the analysis, or the 100 may have been wrong. Only some of these histories put material outside the field.

<a id="theory-17.2.2-p16"></a>
Suppose the starting mass and the amounts found are exact, nothing is counted twice and mass is conserved. If the missing 12 could be anywhere, the 6 found outside put the total there between 6 and 18. That range concerns final location, not how much ever crossed the boundary. With uncertain entries even that range can fail. $R$ can come out negative, which signals inconsistent totals or assumptions, such as overlapping entries.

<a id="theory-17.2.2-p29"></a>
Report “6 found outside, 12 not accounted for”, and leave the two numbers apart. No diameter appears in [Equation 17.2.2.4](#theory-17.2.2-eq4). Either spray from the opening could go with this budget or with a very different one.

### An amount per area is not an amount

<a id="theory-17.2.2-p17"></a>
Where would a number like 62 come from? Samples give mass *per area*. As in [§17.1](canopy-exchange.md#theory-17.1.1-p14), first ask which area. A load of 2 mg per m² of leaf, counting one side, on a crop with 3 m² of leaf above each m² of ground, is 6 mg per m² of ground. Add 1 mg per m² on the ground below, and the stock is 7 mg per m² of ground. Adding 2 and 1 would mix two different areas.

<a id="theory-17.2.2-p18"></a>
To get a total for place $k$, divide its ground into strips that do not overlap. Strip $j$ covers the ground area $A_j$. Write $m_{k,j}$ for the *mean* deposit of place $k$ on strip $j$, in mass per square metre of *ground*. The crop and the ground below it are different places, so they can share a strip and its area $A_j$. In the example above, the crop has 6 mg per m² there and the ground has 1. Each value goes into the total of its own place. In §17.1, $m$ was per square metre of leaf and $M$ per square metre of ground. Here $M_k$ is the total mass in place $k$, one term of the sum in [Equation 17.2.2.4](#theory-17.2.2-eq4),

<a id="theory-17.2.2-eq5"></a>
[Equation 17.2.2.5](#theory-17.2.2-eq5)

$$
M_k=\sum_jm_{k,j}A_j.\rule[-1em]{0pt}{1em}
$$

<a id="theory-17.2.2-p19"></a>
Take two more invented records of one place, a stretch of ground along a field edge 100 m long. A near strip is 10 m wide, so it covers 1000 m². The strip behind it is 40 m wide and covers 4000 m².

| Record | Near strip (mg m⁻²) | Far strip (mg m⁻²) | Total (mg) |
| --- | ---: | ---: | ---: |
| First | 0.80 | 0.05 | 800 + 200 = 1000 |
| Second | 0.40 | 0.15 | 400 + 600 = 1000 |

<a id="theory-17.2.2-p20"></a>
Close to the field, the first record is twice as high. Over both strips the totals are equal. A single reading near the edge cannot give the total, and each value must be a true mean over its strip. A concentration in air is further still from a total, because it is not yet a deposit. A dry deposition *flux* is mass per area and time, and the concentration used to estimate it must come with a height [[2]](#sp "Seinfeld & Pandis (2016) · §19.1, p. 830 · Dry deposition flux per area and time, with the concentration taken at a stated height."). By the units alone, a [flux](../measurements/turbulent-fluxes.md#theory-10.34.1-p3) has to be added up over time and area before it becomes a mass.

### Read a published drift percentage

<a id="theory-17.2.2-p21"></a>
Now a real observation. In a review for the U.S. Geological Survey, Majewski and Capel report a study by Maybank and others from 1978. During applications with ground-based equipment, reported drift ranged from less than 0.5% to 8% of the *nominal application* [[3]](#usgs "Majewski & Capel (1995) · §5.2, p. 136 · Drift during applications with ground rigs, as a percentage of the nominal application, reported from Maybank et al. (1978)."). We have read the review and not the 1978 paper, so this is a second-hand number.

<a id="theory-17.2.2-p22"></a>
Ask of it what we asked of the invented budget. *Percent of what?* Of the nominal application, the stated amount. The summary gives no independent measurement of that starting amount. *Added up over what?* The summary says during application, but not how long that lasted. It gives no distance or height either, so we cannot tell exactly what it counted as drift. *What of the rest?* The passage on this study gives no recovered fraction. Nor does it give drop spectra, so we cannot place this range beside our 2.0% and 14.0%.

<a id="theory-17.2.2-p23"></a>
One more question decides what a small number means. *How little could have been seen?* For the 1978 study we do not know. The review’s table enters that study’s detection limit as “NR”, which the table’s key explains as *not reported* [[3]](#usgs "Majewski & Capel (1995) · Table 2.2, key on p. 22 and row 23 on p. 28 · NR means not reported. The row is an off-target drift study with air and deposition samples, and its detection limit is entered as NR."). Without the limit we cannot tell how much material might have escaped detection. Nor do we know whether the study left out any observations or recalculated its percentages.

<a id="theory-17.2.2-p30"></a>
Of the process and distribution studies in that table, fewer than half reported an analytical detection limit, and some of the limits shown were inferred [[3]](#usgs "Majewski & Capel (1995) · §2.5, p. 21, on Table 2.2 · Detection limits reported for less than half of the process and distribution studies, some of them inferred."). A detection limit concerns the analytical signal, not the size of a drop. But as with the size cutoff in [§17.2.1](#theory-17.2.1-p12), a gap in the record does not establish a zero.

<a id="theory-17.2.2-p24"></a>
The passages we checked give no measured pair of sprays with equal medians and different tails, and no complete budget matched to a spectrum. Our invented examples show how to read such records. They do not replace them. The table collects what each kind of record can and cannot settle.

| What you have | What it gives | What stays open |
| --- | --- | --- |
| The first-crossing volume median | Less than half of the liquid lies at or below any smaller size | The share itself |
| A first-crossing tenth percentile $D_{V10}$ and a comparison size $d$ | At least 10% lies at or below $d$ if $D_{V10}\le d$, and less than 10% if $D_{V10}>d$ | The share itself |
| Counted shares and a cutoff | How the counted liquid is divided | The hidden share |
| Liquid spectra before and after drying | How the share of liquid in each size range changed | The solute in each size, unless the concentrations are known |
| For each place, the mean mass per ground area on separate strips, with the strip areas | The mass in each place, over those strips | Other places and other strips |
| A drift percentage with its denominator | Drift as that study defined it | The recovered share |

### Try a changed case

<a id="theory-17.2.2-p25"></a>
Decide on an answer before reading ours.

1. Two reports both give a first-crossing volume median of 300 µm. Which spray has the larger *share* of its liquid at or below 150 µm? What changes if one report adds $D_{V10}=160$ µm?
2. A report counts only drops above 100 µm and finds 10% of the counted liquid at or below 150 µm. Another measurement shows that the hidden drops held 20% of all the liquid. What share of *all* the liquid lies at or below 150 µm?
3. In the example with eleven drops, let the large drop shrink from 4 to 2 instead of 3. Where is the liquid median now?
4. In the budget of 100 units, the amount at the start turns out to have been 95. How much is not accounted for, and how much of it left the field?
5. A summary gives drift as 3% of the nominal application. Was 97% recovered?

<a id="theory-17.2.2-p26"></a>
*Answers.* (1) We cannot tell. Each share is somewhere from 0 up to but not including 50%. The added percentile puts that spray below 10%, and the other stays open. Even a larger share need not mean more liquid. Of 1000 units, 2% is 20, and of 100 units, 14% is only 14. (2) $0.20+0.80\times0.10=0.28$, or 28%. (3) The small drops hold 10 and the large one 8, so the median is 1. Both groups kept one eighth of their liquid, the weights kept their ratio, and the median shrank with the drops. (4) Now $95-88=7$ units are not accounted for. We still do not know how many of them left the field. (5) The summary does not say. What was not counted as drift was not necessarily found.

### What the median could and could not tell us

<a id="theory-17.2.2-p27"></a>
The two sprays agreed on the size that halves their liquid and differed about sevenfold in the share below 150 µm. The tenth percentiles showed that the shares differed, and the curves told us by how much. Neither finds the material. For that we need a budget of the material itself, with each deposit multiplied by the area it stands for and the rest marked as unknown. It must also say which places it covers. Rain that moves a deposit from leaves to soil takes it from the crop, but not from the field.

> Two sprays can share a volume median diameter and still have very different fractions of their total liquid volume in drops below 150 µm. Neither curve tells us where the material went. A shortfall in a budget is not a measurement of drift.

<a id="theory-17.2.2-p28"></a>
Some of the material now lies on leaves and soil. Days later, the air above the field holds particles again. Is the earlier deposit coming back, is it soil, or is it soil that carries some of the deposit? A surface cannot give back more of *that deposit* than it holds in a single departure. With nothing added, the same bound applies to net transfer. A grain that lands and leaves again can [count twice in gross removal](delayed-release.md#theory-17.3.2-p21). In the invented budget of 100 units, we found $62+20=82$ units on the crop and ground inside the field. The field may hold more, since some of the 12 unaccounted units may lie on unsampled surfaces there. The gap cannot tell us where the later particles came from. How to tell the sources apart is [the question behind the second inventory in §17.3](delayed-release.md#theory-17.3.2-p1).

[Part VI opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="oconnor"></a>
[1] P. J. O'Connor-Marer (n.d., version listed by the U.S. EPA as 2014). *Aerial Applicator's Manual: A National Pesticide Applicator Certification Study Guide*. National Association of State Departments of Agriculture Research Foundation. [EPA PDF](https://www.epa.gov/system/files/documents/2023-11/national-aerial-applicator-manual-2014.pdf). Pp. 35–36, for the definition of the volume median and its limit only. Return to [the volume median](#theory-17.2.1-p1) or [what it leaves open](#theory-17.2.1-p5).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics: From Air Pollution to Climate Change*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §17.1.3, pp. 712–713, Eq. 17.11. §19.1, p. 830. Return to [the fixed solute](#theory-17.2.2-p5) or [flux and concentration](#theory-17.2.2-p20).

<a id="usgs"></a>
[3] Michael S. Majewski and Paul D. Capel (1995). *Pesticides in the Atmosphere: Distribution, Trends, and Governing Factors*. U.S. Geological Survey Open-File Report 94-506. [doi:10.3133/ofr94506](https://doi.org/10.3133/ofr94506). §2.5, p. 21. Table 2.2, key on p. 22 and row 23 on p. 28. §5.2, p. 136. Return to [the drift percentage](#theory-17.2.2-p21), [the missing limit](#theory-17.2.2-p23) or [detection limits in the table](#theory-17.2.2-p30).
