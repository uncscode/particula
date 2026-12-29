---
theorySection: true
theorySymbols:
  E: local-number-per-fuel@theory-20.4.1-p3
  K: local-carbon-dioxide-per-fuel@theory-20.4.1-p3
  N: number-concentration@theory-20.4.1-p3
  C: local-carbon-dioxide-mass-concentration@theory-20.4.1-p3
  j: local-sample-index@theory-20.4.1-p5
  M: local-station-mean@theory-20.4.2-p1
  B: local-background-count@theory-20.4.2-p1
  f: local-plume-time-fraction@theory-20.4.2-p1
description: Split a coastal particle count into background, plume time and plume strength, then see what carbon dioxide can and cannot say about a change of ship fuel.
---

# 20.4 Ship plumes and marine background

<a id="theory-20.4"></a>
<a id="theory-20.4-fig1"></a>
![Wind carries a widening exhaust plume from a ship toward the coast. A breaking wave near shore adds pale spray, and the largest drops fall back. Both streams reach the same inlet above a small station. Sizes and distances are schematic.](../../images/ship-plumes/toc.svg)

<a id="theory-20.4-p1"></a>
An hour at a coastal station averages 1200 particles per cubic centimetre. After ships switch to a fuel with less sulfur, another hour averages 1100. Can we credit the fuel for the drop?

In this synthetic example each hour contains one ship plume. We can tell when it arrives and leaves, and the background stays steady within each hour. The first plume adds 1000 particles per cubic centimetre for 12 minutes over a background of 1000. Halve the excess, halve the duration or lower the background by 100. Each change alone gives 1100.

The minute record tells those changes apart. A weaker plume could simply be more dilute. A second measurement helps. If we know how much carbon dioxide the fuel releases and can measure its excess above background, we can estimate how much burned fuel the sampled air represents. We can then ask whether each kilogram contributed fewer particles.

## Knowledge graph

<a id="theory-20.4-fig2"></a>
<img src="../../images/ship-plumes/map.svg" width="400" alt="A station mean equals the marine background plus the fraction of time in plumes multiplied by the particle excess inside them. Wind can change all three by lifting spray, steering plumes and changing their dilution and age. Matched excess CO₂ helps separate dilution from a change in particle count per kilogram of fuel. Fuel sulfur can change the excess. In a constructed example the mean falls from 1200 to 1100 per cubic centimetre through weaker plumes, less plume time or less background. The drop alone cannot name the cause.">

<a id="theory-20.4-p2"></a>
Start with the four small plots. Blue is the background and orange is the plume's *excess*, the count above that background. Dashed outlines show the first hour. Halving the height of the orange block removes as much area as halving its width. Shaving a thin layer off the whole background removes the same area again.

Now follow the arrows. Wind reaches all three terms, so a change in weather can lower the mean with no change in fuel. Ship traffic also changes the time in plumes. In this example fuel sulfur can affect the excess through the *yield*, the number of particles counted per kilogram of fuel at the station. Dilution and *plume age*, the time since the exhaust left the ship, also affect the excess. Aging can change the yield too. The CO₂ note tells us how to measure yield, without identifying what changed it. The slashed line warns against working back from the drop alone to a change in fuel sulfur. We begin inside the plume, where the fuel could act.

<a id="theory-20.4.1"></a>
## 20.4.1 Sulfur and plume evolution

<a id="theory-20.4.1-p1"></a>
A sulfur rule limits the mass of sulfur in a kilogram of fuel. The station counts particles in a volume of air. Between them lies a third quantity, the number of particles that a kilogram of fuel still contributes when the plume reaches the counter.

<a id="theory-20.4.1-p2"></a>
Suppose sulfur falls from 1.0% to 0.1% of the fuel by mass, from 10 g to 1 g per kilogram. That tenfold cut does not fix the particle count. Exhaust also contains soot and organic material, and the number that reaches a counter depends on formation, growth and loss along the way. One possible explanation for a weaker plume is that the new fuel halves the particles counted per kilogram. The sulfur budget does not predict that factor.

### Split the weaker plume with carbon dioxide

<a id="theory-20.4.1-p3"></a>
[Section 20.1](exhaust-particles.md#theory-20.1.1-eq1) used carbon dioxide (CO₂) to take out dilution. Let $\Delta N$ be the excess number concentration in m⁻³ above a stated size limit, and $\Delta C$ the excess CO₂ in kg m⁻³. Average both over the same plume minutes and use the same dry reference volume of air. Let $K$ be the CO₂ released per kilogram of fuel. The yield on the map, $E$, is the number of particles counted per kilogram of fuel

<a id="theory-20.4.1-eq1"></a>
[Equation 20.4.1.1](#theory-20.4.1-eq1)

$$
E=K\,\frac{\Delta N}{\Delta C}.
$$

<a id="theory-20.4.1-p4"></a>
The gas excess divided by the CO₂ released per kilogram, $\Delta C/K$, gives the mass of fuel whose exhaust is present per cubic metre. Divide the particle excess by that mass per volume to get the yield. If mixing spreads both excesses through twice the volume, each halves and the ratio stays fixed. A lower gas excess alone can also mean less fuel burned. To call the change dilution we must hold the fuel burned and sampling geometry fixed.

For both fuels we assume $K=3.16$ kg kg⁻¹, the jet fuel value from Section 20.1, borrowed here for illustration. A real comparison needs the carbon content of each fuel. The first plume has $\Delta N=1000$ cm⁻³, or $10^9$ m⁻³, and $\Delta C=3.16$ mg m⁻³, or $3.16\times10^{-6}$ kg m⁻³. That gives $E=10^{15}$ particles per kilogram. In the weaker-plume case the excess is 500 cm⁻³, and two histories fit.

| Later plume | Excess count (cm⁻³) | Excess CO₂ (mg m⁻³) | Particles per kg fuel |
| --- | ---: | ---: | ---: |
| Half as many per kilogram | 500 | 3.16 | 0.5 × 10¹⁵ |
| Twice the dilution | 500 | 1.58 | 1.0 × 10¹⁵ |

Both plumes add 500 cm⁻³ above the background. The gas measurement tells them apart. Here extra dilution leaves the plume's passage time at 12 minutes, as extra vertical mixing might.

**Mixing can change the weights.** Uniform dilution cancels in the ratio. If yield varies across a plume, the parts with more excess CO₂ carry more weight. Imagine two equal six-minute intervals with yields of 0.5 and 1.5 × 10¹⁵ particles per kilogram. Equal gas excesses give a combined yield of 1.0 × 10¹⁵. If mixing leaves three times as much excess CO₂ in the first interval as in the second, the weighted yield becomes $(3 \times 0.5 + 1.5)/4 = 0.75$ in the same units. Neither interval changed its own yield.

<details class="theory-proof">
<summary>Show full derivation · A plume with uneven dilution</summary>

<a id="theory-20.4.1-p5"></a>
A real plume is thicker in some minutes than in others. Let $j$ label equal time samples within one passage. If sample $j$ holds particles at $E_j$ per kilogram of fuel, [Equation 20.4.1.1](#theory-20.4.1-eq1) gives its excess as $\Delta N_j=E_j\,\Delta C_j/K$. Add the samples before dividing. Use only times when both instruments have valid readings. Two records can cover the same number of minutes and still miss different parts of the plume.

<a id="theory-20.4.1-eq2" tabindex="-1"></a>
[Equation 20.4.1.2](#theory-20.4.1-eq2)

$$
\begin{aligned}
E &= K\,\frac{\sum_j \Delta N_j}{\sum_j \Delta C_j}\\
&= \frac{\sum_j E_j\,\Delta C_j}{\sum_j \Delta C_j}.
\end{aligned}
$$

<a id="theory-20.4.1-p6"></a>
If every sample has the same $E_j$, the sums cancel and uneven dilution has no effect. If they differ, the result is an average weighted by excess CO₂, which reflects the amount of burned fuel represented in the sampled air. With no excess CO₂ the denominator is zero and no count per kilogram exists.

</details>

### Fewer particles per kilogram, seen from an aircraft

<a id="theory-20.4.1-p7"></a>
Yu and colleagues made this kind of measurement in July 2019. Their aircraft crossed ship plumes in the English Channel, where fuel sulfur was limited to 0.1%, and over open sea near Porto, where the limit was 3.5% [[1]](#yu "Yu et al. (2020) · pp. 15604–15605 · Flight dates, regions and sulfur limits."). They estimated each ship's *apparent* fuel sulfur from the excess sulfur and CO₂ in its plume [[1]](#yu "Yu et al. (2020) · Supporting Information, p. S3 · Emission factors and apparent sulfur from integrated plume excesses."). They then compared plumes above and below 0.5%.

| Per kilogram of fuel | Above 0.5% apparent sulfur, 28 vessels | Below 0.5% apparent sulfur, 6 vessels | Below relative to above |
| --- | ---: | ---: | ---: |
| Sulfate (g) | 2.58 ± 1.3 | 0.16 ± 0.2 | −94% |
| Particles over 2.5 nm (10¹⁶) | 1.62 ± 0.7 | 0.51 ± 0.38 | −69% |
| Particles over 0.1 µm (10¹⁴) | 5.4 ± 2.9 | 2.36 ± 1.2 | −56% |

<a id="theory-20.4.1-p8"></a>
The ± values are standard deviations across vessels [[2]](#correction "Yu et al. (2023), correction · Table 1, p. 7889 · Corrected summary table with sulfate and particle numbers per kg fuel."). The correction changed cloud-nucleus concentrations and left these values unchanged. Sulfate differed more than particle number, and the number depended on the size limit. A percentage change in sulfur therefore cannot stand in for a percentage change in count.

<a id="theory-20.4.1-p9"></a>
**The flights compared regions in a single month.** The flights took place before the worldwide 0.5% limit of January 2020. The study therefore could only project the effect of that limit. Most low-sulfur plumes came from the Channel, and only one vessel was sampled in both regions [[1]](#yu "Yu et al. (2020) · pp. 15609–15610 and Supporting Information, Table S1 caption, p. S9 · Vessel groups and the one ship seen in both regions."). The authors considered the estimated engine loads similar, averaging 63% in the control area and 74% over open sea [[1]](#yu "Yu et al. (2020) · p. 15607 · Estimated engine loads by region."). Ship and region still varied with the fuel. A scrubber, which washes sulfur from the exhaust, can also lower apparent sulfur without a change of fuel.

### How plume age changes the count

<a id="theory-20.4.1-p10"></a>
CO₂ tracks common dilution, but particles can also collide and merge, deposit, or evaporate below the size limit. CO₂ does none of these. Let the old fuel give $10^{15}$ particles per kilogram at a plume age of 10 minutes, and assume that losses halve this every 30 minutes. At 40 minutes the *old* fuel gives $0.5\times10^{15}$. So does the *new* fuel at 10 minutes. Sample the original fuel twice, at 10 and 40 minutes, and the yield halves without any fuel change.

<a id="theory-20.4.1-p11"></a>
Compare plumes of equal age and the assumed fuel effect returns, a factor of two at 10 minutes and again at 40. Real plumes need not follow our loss rule. New particles, or growth past the size limit, can raise the count per kilogram instead. In one tanker plume that Yu and colleagues followed for about 50 minutes [[1]](#yu "Yu et al. (2020) · p. 15609 · Repeated crossings of a tanker plume."), the fitted number of particles over 2.5 nm per kilogram fell by about 31%, but the points scattered widely around it, with a coefficient of determination of only 0.4 [[2]](#correction "Yu et al. (2023), correction · Figure 5a, p. 7889 · Linear fit to particles over 2.5 nm per kg fuel. The 31% is our arithmetic from the printed fit."). One plume does not supply a general correction for age.

<a id="theory-20.4.2"></a>
## 20.4.2 Marine background and coastal sampling

### Build the hourly mean

<a id="theory-20.4.2-p1"></a>
The yield tells us about one kilogram of fuel. To recover a concentration, multiply by the fuel mass represented per air volume. This gives the plume excess in the same volume units as the background. What does the station report over a whole hour? Let $B$ be the background count, $f$ the fraction of the averaging time spent in plumes, and $\Delta N$ the mean excess during that time. Keep $B$ constant within the hour and use one size limit throughout. The station mean $M$ is

<a id="theory-20.4.2-eq1"></a>
[Equation 20.4.2.1](#theory-20.4.2-eq1)

$$
M=B+f\,\Delta N .
$$

<a id="theory-20.4.2-p2"></a>
In the first hour the plume lasts 12 of 60 minutes, so $f=0.20$. With $B=1000$ cm⁻³ and $\Delta N=1000$ cm⁻³ the mean is $1000+0.20\times1000=1200$ cm⁻³. The three routes on the map each remove 100.

| Later hour | Background (cm⁻³) | Plume minutes | Excess (cm⁻³) | Mean (cm⁻³) |
| --- | ---: | ---: | ---: | ---: |
| A. Weaker plume | 1000 | 12 | 500 | 1100 |
| B. Less plume time | 1000 | 6 | 1000 | 1100 |
| C. Lower background | 900 | 12 | 1000 | 1100 |

Here the dashed line marks the hourly mean. On the map, the dashed outline marked the first hour. First compare the clear minutes before and after each plume. Then compare the height and width of the plume above its own background.

<a id="theory-20.4.2-fig1"></a>
![Four one-hour records. Before, the count rises from 1000 to 2000 per cubic centimetre for 12 minutes. A peaks at 1500 for 12 minutes. B peaks at 2000 for 6 minutes. C rises from 900 to 1900 for 12 minutes. Every plume starts at minute 24.](../../images/ship-plumes/traces.svg)

**Figure 20.4.2.1.** The hourly mean drops from 1200 to 1100 cm⁻³ in all three synthetic cases. A and B have equal areas above the same background. C keeps the original plume excess and duration, but even its clear minutes have 100 fewer particles per cubic centimetre.

<a id="theory-20.4.2-p3"></a>
A plume can also spread sideways. Half the excess for twice as long gives the original contribution of 0.40 × 500 = 200 cm⁻³.

The trace tells A from B but gives no reason for either. A shorter passage could mean a wind shift or a faster ship. Over a month, fewer passages would also lower $f$. The lower height in A brings back the question that needed CO₂.

<details class="theory-proof">
<summary>Show full derivation · From plume minutes to fuel</summary>

<a id="theory-20.4.2-p4"></a>
For a fraction $1-f$ of the time the station reads $B$. For the rest it reads $B+\Delta N$ on average. Weight each by its share of the time, then replace $\Delta N$ using [Equation 20.4.1.1](#theory-20.4.1-eq1).

<a id="theory-20.4.2-eq2" tabindex="-1"></a>
[Equation 20.4.2.2](#theory-20.4.2-eq2)

$$
\begin{aligned}
M &= (1-f)B+f(B+\Delta N)\\
&= B+f\,\Delta N\\
&= B+f\,\frac{E\,\Delta C}{K}.
\end{aligned}
$$

<a id="theory-20.4.2-p5"></a>
Use SI units in the last line. For the first hour, $E\,\Delta C/K=10^{15}\times3.16\times10^{-6}/3.16=10^9$ m⁻³, which is 1000 cm⁻³. With $f=0$ the mean is the background and the hour says nothing about $E$.

</details>

<a id="theory-20.4.2-p6"></a>
With $\Delta N=E\,\Delta C/K$ in the hourly mean, the plume contribution becomes a product of three factors. Multiply the fraction of time in the plume by the yield and by the fuel mass represented per volume of air. Add the background to get the station mean. Use kg m⁻³ for the gas and m⁻³ for both particle concentrations before converting the result to cm⁻³. The station mean alone cannot tell us which of the four quantities changed.

### Predict which hours keep the same count per kilogram

<a id="theory-20.4.2-p7"></a>
The code builds minute-by-minute records and then analyzes them as a station would. Here every hour has both clear minutes and plume minutes, and only plume minutes have positive excess CO₂. This is an exact rule for the constructed data. In the field, noise can put even clear minutes above zero. Use independent passage times and check that the gas excess stands above background uncertainty.

The weaker plume appears twice, once for each explanation. All four later hours have a mean of 1100. Before reading the output, decide which of them will still show $10^{15}$ particles per kilogram.

```python
CO2_PER_FUEL = 3.16  # kg/kg, assumed for both fuels


def record(background, minutes, excess, co2_excess):
    """Return 60 counts (1/cm3) and 60 CO2 excesses (mg/m3)."""
    if type(minutes) is not int or not 1 <= minutes <= 36:
        raise ValueError("A plume starting at minute 24 must last 1–36 whole minutes.")
    plume = [24 <= minute < 24 + minutes for minute in range(60)]
    counts = [background + excess * inside for inside in plume]
    return counts, [co2_excess * inside for inside in plume]


def analyze(counts, co2):
    """Return mean, background, plume minutes and particles per kg fuel."""
    pairs = list(zip(counts, co2, strict=True))
    clear = [count for count, gas in pairs if gas == 0]
    inside = [count for count, gas in pairs if gas > 0]
    background = sum(clear) / len(clear)
    excess_sum = sum(count - background for count in inside)
    co2_sum = sum(gas for _, gas in pairs if gas > 0)
    # Convert particles per cm³ to per m³ and mg per m³ to kg per m³.
    per_fuel = CO2_PER_FUEL * (excess_sum * 1e6) / (co2_sum * 1e-6)
    return sum(counts) / len(counts), background, len(inside), per_fuel


def show(name, *inputs):
    """Print one analyzed hour."""
    mean, background, minutes, per_fuel = analyze(*record(*inputs))
    print(
        f"{name:16} {mean:5.0f} {background:6.0f} {minutes:4} {per_fuel:9.1e}"
    )


print("hour              mean  clear  min    per kg")
show("before", 1000, 12, 1000, 3.16)
show("half per kg", 1000, 12, 500, 3.16)
show("twice dilution", 1000, 12, 500, 1.58)
show("less plume time", 1000, 6, 1000, 3.16)
show("lower background", 900, 12, 1000, 3.16)
```

```text
hour              mean  clear  min    per kg
before            1200   1000   12   1.0e+15
half per kg       1100   1000   12   5.0e+14
twice dilution    1100   1000   12   1.0e+15
less plume time   1100   1000    6   1.0e+15
lower background  1100    900   12   1.0e+15
```

<a id="theory-20.4.2-p8"></a>
Only one of the four changes the count per kilogram. The clear-air count and the plume minutes identify the last two hours.

Now change the case. Keep the halved count per kilogram and let the background *rise* to 1100 cm⁻³. Predict the mean with [Equation 20.4.2.1](#theory-20.4.2-eq1), then run this after the first block.

```python
show("changed case", 1100, 12, 500, 3.16)
```

```text
changed case      1200   1100   12   5.0e+14
```

The mean is back at 1200, as if nothing had happened, yet each kilogram of fuel contributes half as many particles. An unchanged hourly mean can hide a change in yield.

**What if the gas record has gaps?** Keep all valid particle minutes for the station mean. Use only paired minutes for the yield and report how much of the plume they cover. Suppose the particle excess stays at 500 cm⁻³ for 12 minutes. The CO₂ excess is 1.58 mg m⁻³ for the first six and 4.74 for the last six. Both halves together give 0.5 × 10¹⁵ particles per kilogram. Lose the last six gas readings and the first half alone gives 1.0 × 10¹⁵. That ratio describes half the passage. It cannot reconstruct the whole hour.

### Background is more than spray

<a id="theory-20.4.2-p9"></a>
Wind raises spray, but the [effective spray flux of Section 11.3](../marine/spray-flux.md#theory-11.3.1-p3) counts particles crossing a height per square metre and second. The background $B$ counts particles in a volume of air. As at the [bus stop](street-canyons.md#theory-20.3.2-p18), the sampling location matters. That air has crossed other water and perhaps land, and it also holds particles that are not spray. We cannot calculate $B$ from the local wind, or subtract a spray flux from a count.

<a id="theory-20.4.2-p10"></a>
Distant ships contribute too, once their plumes have merged and no longer stand out as peaks. A fuel change across a whole fleet could therefore lower the background as well as the visible plumes [[3]](#falsterbo "Ausmeel et al. (2020) · p. 9142 · Possible shipping contribution to the background."). The map leaves out that path. Compare clear minutes from the same season and the same range of wind directions, or *wind sector*.

### At the coast, the CO₂ signal may be too small

<a id="theory-20.4.2-p11"></a>
Falsterbo, in southern Sweden, lies about 10 km from a busy shipping lane, some 30 minutes downwind. For winter 2016, Ausmeel and colleagues estimated plume time on days with wind from the lane. With 73 ships a day and 10 minutes per plume, the passages fill about 51% of the day if they do not overlap. The authors used a typical excess of 750 cm⁻³ for particles from 4 nm to 10 µm [[3]](#falsterbo "Ausmeel et al. (2020) · §2, pp. 9137 and 9141, Table 1, p. 9143 · Site, winter plume time and count."). This reproduces their estimate of the daily contribution, $0.51\times750\approx380$ cm⁻³.

<a id="theory-20.4.2-p12"></a>
The distinction between a typical plume and a mean matters here. The 2020 table calls the plume values averages. The methods paper lists 750 cm⁻³ as a median [[4]](#methods "Ausmeel et al. (2019) · Table 3, p. 4487 · Median winter excess for the condensation particle counter."). A few strong plumes can raise the mean above the median. The estimate illustrates the calculation without independently testing [Equation 20.4.2.1](#theory-20.4.2-eq1).

<a id="theory-20.4.2-p13"></a>
**The CO₂ step failed there.** Ship CO₂ could not be separated from the background, so the authors could not calculate emissions per kilogram of fuel [[3]](#falsterbo "Ausmeel et al. (2020) · §3.1, p. 9142 · Ship contributions to CO₂ not detected about 10 km from the lane."). In the synthetic example the CO₂ excess of 3.16 mg m⁻³ is about 1.6 ppm at 0 °C and 1 atm, and doubling the dilution leaves 0.8 ppm. A closer station or a more precise analyzer could help. Both Falsterbo campaigns took place in 2016, after the Baltic sulfur limit fell to 0.10% in January 2015, so they cannot show a before and after.

### Ten years on a Baltic island

<a id="theory-20.4.2-p14"></a>
Utö, an island off Finland, does span the change. Seppälä and colleagues counted particles of 7–537 nm there from 2007 to 2016, while the regional sulfur limit tightened twice [[5]](#uto "Seppälä et al. (2021) · abstract, p. 3215, and §2.3, p. 3218 · Measurement years, sulfur limits and size range.").

The counts below are means of annual means. Ship hours add up the time each vessel spent within 25 km, so two ships present for an hour contribute two ship hours. This is a traffic measure, different from the fraction of time the station sampled a plume.

| Sulfur limit | Mean plume excess (cm⁻³) | Mean count in all air (cm⁻³) | Ship hours per day within 25 km |
| --- | ---: | ---: | ---: |
| 1.50%, to June 2010 | 1379 ± 30 | 2910 ± 110 | 71.1 |
| 1.00%, to December 2014 | 1290 ± 170 | 2960 ± 1140 | 64.2 |
| 0.10%, from January 2015 | 1010 ± 90 | 1970 ± 200 | 48.7 |

<a id="theory-20.4.2-p15"></a>
The paper prints the ± values without specifying their meaning for these period means. From the first period to the last, the plume excess fell by 369 cm⁻³ (27%) and the count in all air by 940 cm⁻³ (32%). Ship hours fell by 32% as well [[5]](#uto "Seppälä et al. (2021) · §2.2, p. 3218, §3.2, p. 3220, and §3.5, pp. 3224–3225 · Period means and ship residence time. The 32% fall in ship hours is our arithmetic."). Only the fraction $f$ of the plume excess enters the station mean in [Equation 20.4.2.1](#theory-20.4.2-eq1). We lack that time fraction, and the two means cover different samples. Subtracting 369 from 940 cannot give the background change.

<a id="theory-20.4.2-p16"></a>
The authors read the change mainly as an effect of the fuel limits. They assume a gradual decline in traffic and point to a step in the count. They also argue that a mean plume excess does not depend on how many plumes pass [[5]](#uto "Seppälä et al. (2021) · §4, p. 3230 · Authors' interpretation and the traffic caveat.").

<a id="theory-20.4.2-p17"></a>
Now compare only the periods on either side of January 2015. Plume excess fell by 22%, the count in all air by 33% and ship hours by 24%. Cleaned data cover about 26% of 2015 and 94% of 2016 [[5]](#uto "Seppälä et al. (2021) · Supplement Figure S1 · Approximate annual coverage read from the blue bars."). The last period contains only these two years, and the highest annual means came in 2014, *before* the strictest limit. That year the plume excess averaged 1570 cm⁻³ and the count in all air reached 4840 cm⁻³ [[5]](#uto "Seppälä et al. (2021) · §3.2, p. 3220, and §3.5, p. 3225 · Highest annual plume and total means in 2014."). That high year raises the middle row and makes the last step look steeper. It does not enter the first-to-last comparison.

<a id="theory-20.4.2-p18"></a>
The selection rule also depends on the background. The authors estimated it with the 25th percentile of 40 consecutive scans, about 3.6 hours at 5 minutes 20 seconds per scan. A peak qualified as a plume if it exceeded the background by at least 500 cm⁻³ or if the total reached 1.5 times the background [[5]](#uto "Seppälä et al. (2021) · §§2.3–2.4, p. 3218 · Scan duration and two alternative criteria for detecting a plume."). An excess of 400 cm⁻³ fails over a background of 1000 cm⁻³ but passes over 800 cm⁻³. A lower background can thus admit weaker plumes and lower their average with no change in the ships.

We cannot tell how much this affected the result. The paper describes no CO₂ measurement that would turn these excesses into counts per kilogram. The record is consistent with a fuel effect but does not isolate one.

<a id="theory-20.4.2-p19"></a>
What would come closer? Follow the same ships at similar engine loads before and after the change. Measure particles and a clear CO₂ excess together, at matched plume ages and with one size limit. Compare hours from the same wind sector, and keep the clear-air count, detection rule, number of passages and their durations beside the result.

<a id="theory-20.4.2-p20"></a>
> A lower coastal mean does not name its cause. In our example, a weaker plume, a shorter one and a lower background count each lower the hourly mean from 1200 to 1100 cm⁻³. With a steady background and resolved plume boundaries, the time record separates these three. With a measurable CO₂ excess, known fuel conversion and matched sampling, we can compare the yield of the sampled air. Blaming the fuel still requires matched plume age, engine load and ships. A count alone says nothing about what the particles are made of or how clouds respond.

<a id="theory-20.4.2-p21"></a>
A ship plume mixes into marine air near the surface. An aircraft can leave its exhaust in air cold enough for ice. Would two flights with the same count per kilogram of fuel leave the same trail? [§20.5](aircraft-contrails.md#theory-20.5-p1) turns to aircraft particles and contrails.

[Part VI opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="yu"></a>
[1] Yu et al. (2020). [Characterizing the Particle Composition and Cloud Condensation Nuclei from Shipping Emission in Western Europe](https://doi.org/10.1021/acs.est.0c04039). *Environmental Science & Technology* 54, 15604–15612. Pages 15604–15605, 15607, 15609 and 15610, and Supporting Information, pp. S3 and S9. Use with the correction below.
[Return to the flights](#theory-20.4.1-p7), [the limits of the contrast](#theory-20.4.1-p9) and [the tanker](#theory-20.4.1-p11).

<a id="correction"></a>
[2] Yu et al. (2023). [Correction to the 2020 article](https://doi.org/10.1021/acs.est.3c03005). *Environmental Science & Technology* 57, 7888–7889. [Open copy](https://eprints.whiterose.ac.uk/200478/1/acs.est.3c03005.pdf), Table 1 and Figure 5a, p. 7889.
[Return to the corrected table](#theory-20.4.1-p8) and [the aging plume](#theory-20.4.1-p11).

<a id="falsterbo"></a>
[3] Ausmeel et al. (2020). [Ship plumes in the Baltic Sea Sulfur Emission Control Area: chemical characterization and contribution to coastal aerosol concentrations](https://doi.org/10.5194/acp-20-9135-2020). *Atmospheric Chemistry and Physics* 20, 9135–9151. §2, pp. 9137 and 9141, §3.1, p. 9142, and Table 1, p. 9143.
[Return to the background](#theory-20.4.2-p10), [the plume contribution](#theory-20.4.2-p11) and [the missing CO₂](#theory-20.4.2-p13).

<a id="methods"></a>
[4] Ausmeel et al. (2019). [Methods for identifying aged ship plumes and estimating contribution to aerosol exposure downwind of shipping lanes](https://doi.org/10.5194/amt-12-4479-2019). *Atmospheric Measurement Techniques* 12, 4479–4493. Table 3, p. 4487.
[Return to the median](#theory-20.4.2-p12).

<a id="uto"></a>
[5] Seppälä et al. (2021). [Effects of marine fuel sulfur restrictions on particle number concentrations and size distributions in ship plumes in the Baltic Sea](https://doi.org/10.5194/acp-21-3215-2021). *Atmospheric Chemistry and Physics* 21, 3215–3234. Abstract, §2.2–2.4, §3.2, §3.5 and §4. [Supplement](https://doi.org/10.5194/acp-21-3215-2021-supplement), Figure S1.
[Return to the island record](#theory-20.4.2-p14), [the period means](#theory-20.4.2-p15), [the authors’ interpretation](#theory-20.4.2-p16), [the choice of years](#theory-20.4.2-p17) and [the selection rule](#theory-20.4.2-p18).
