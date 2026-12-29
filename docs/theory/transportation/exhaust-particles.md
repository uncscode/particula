---
theorySection: true
theorySymbols:
  N: number-concentration@theory-20.1.1-p1
  C: local-carbon-dioxide-mass-concentration@theory-20.1.1-p1
  K: local-carbon-dioxide-per-fuel@theory-20.1.1-p2
  E: local-number-per-fuel@theory-20.1.1-p2
  v: local-exhaust-volume-per-fuel@theory-20.1.1-p3
  F: local-dilution-factor@theory-20.1.1-p3
  i: bin-index@theory-20.1.1-p7
  a: lower-edge@theory-20.1.1-p7
  D: diameter@theory-20.1.1-p7
  δ: local-diameter-gain@theory-20.1.1-p7
  m: local-coating-mass-per-fuel@theory-20.1.1-p12
  π: local-circle-constant@theory-20.1.1-p12
  ρ: local-coating-density@theory-20.1.1-p12
  L: local-number-per-distance@theory-20.1.2-p1
  W: local-number-per-brake-work@theory-20.1.2-p1
  g: local-fuel-per-distance@theory-20.1.2-p1
  w: local-fuel-per-brake-work@theory-20.1.2-p1
description: Use a gas tracer to remove dilution from an exhaust count, then see how growth and new particles can produce the same readings.
---

# 20.1 Exhaust particles and early dilution

<a id="theory-20.1"></a>
<a id="theory-20.1-fig1"></a>
![Exhaust thins as it leaves a tailpipe. Near the pipe a bare solid particle is smaller than the counter's size limit and is not counted. Downstream the same solid wears a coat of condensed vapor, exceeds the limit and is counted. Sizes are exaggerated.](../../images/exhaust-particles/toc.svg)

<a id="theory-20.1-p1"></a>
Two ideal counters sample the same engine's exhaust, one near the tailpipe and one downstream. Each counts every particle of at least 23 nm. We compare both samples at the same reference temperature and pressure on a dry basis. That means excluding water vapor from the reference gas volume without drying the particles. After background subtraction, the downstream sample holds one fiftieth as many particles per cubic metre, yet twice as many per kilogram of fuel. Did the engine emit more solid particles? In this synthetic example it did not. The drawing exaggerates the coating to make it visible. Between the two stations, dilution spread the same exhaust through 100 times the volume. We also assumed enough cooling and condensable vapor to add 6 nm to each diameter, a coating 3 nm thick. That was enough to carry some of the particles past the 23 nm size limit.

## Knowledge graph

<a id="theory-20.1-fig2"></a>
<img src="../../images/exhaust-particles/map.svg" width="380" alt="Mixing with ambient air spreads the same excess particles and carbon dioxide through a larger volume. Both excesses fall by the same factor, so their ratio, with particles in the numerator and carbon dioxide in the denominator, does not change. In a separate panel at fixed dilution, gold rings around teal cores show a coating that increases each diameter by 6 nm. Four particles missed before growth cross the 10 nm size limit. The count rises from 6 to 10 while carbon dioxide stays the same, so growth does not cancel.">

<a id="theory-20.1-p2"></a>
The surrounding air has particles and carbon dioxide (CO₂) of its own. Subtract its reading from each concentration, and what remains is the *excess* that came from the exhaust. Mixing alone thins both excesses by the same factor, so the ratio of excess particles to excess CO₂ survives.

The lower panel of the map holds dilution fixed and uses a smaller size limit of 10 nm. Each dot represents 10¹⁴ particles per kilogram of fuel. Six already meet that limit. The four smallest grow from 8 to 14 nm and cross it, raising the count from 6 to 10.

At the original 23 nm limit, a different group causes the doubling. Three dots grow from 18 to 24 nm, raising the count from 3 to 6. In both cases the CO₂ excess stays put, so the ratio rises with the count.

Growth is not the only explanation, because vapor can also form new particles. Before asking which process raised the count, we turn the ratio into a count per kilogram of fuel.

<a id="theory-20.1.1"></a>
## 20.1.1 Volatile and solid fractions

### Take out the dilution

<a id="theory-20.1.1-p1"></a>
Burning fuel releases CO₂ along with the particles. Assume both stations sample the same engine operation, with no other source contributing to either excess. Measure both quantities in the same parcel, over the same time and per cubic metre of air at one reference temperature and pressure, all on a dry basis or all on a wet one. Subtracting matched backgrounds leaves the excess number concentration $\Delta N$ in m⁻³, for particles at or above a stated size limit, and the excess CO₂ mass concentration $\Delta C$ in kg m⁻³. Unlike the [gradual response of the room sampler](../indoor/inhalable-fractions-physical-deposition.md#theory-19.4.1-p6), the ideal counters here have a sharp size threshold.

<a id="theory-20.1.1-p2"></a>
Let $K$ be the CO₂ released per kilogram of fuel. A common value for jet fuel is 3.16 kg kg⁻¹, which assumes that all the carbon becomes CO₂ [[1]](#lax "Moore et al. (2017) · Methods, emission index equation · Background-subtracted peak areas and 3160 g CO₂ per kg fuel."). We use it for the synthetic engine too. Another fuel may need a different value. The number of particles per kilogram of fuel that meet the size limit, $E$, is then

<a id="theory-20.1.1-eq1"></a>
[Equation 20.1.1.1](#theory-20.1.1-eq1)

$$
E=K\,\frac{\Delta N}{\Delta C}.
$$

<a id="theory-20.1.1-p3"></a>
Let $v$ be the exhaust volume from one kilogram of fuel, in m³ kg⁻¹, and let the dilution factor $F$ be the mixed volume divided by the exhaust volume. Both volumes are at the reference state. Mixing divides each initial excess by $F$, leaving $E$ unchanged. The cancellation follows the same reasoning used to compare [organic mass with carbon monoxide in smoke](../dynamics/smoke-aging.md#theory-13.3.1-eq2). A different size limit, growth, evaporation, coagulation or a loss in the sampling line can still change $E$.

**Check the CO₂ excess before dividing.** At zero excess the ratio is undefined. When the excess is no larger than the uncertainty in the background, do not report a count per kilogram of fuel, however strong the particle signal. Even at twice that uncertainty, a background error can matter. If we use twice the true CO₂ excess, we infer only half the correct count per kilogram.

<details class="theory-proof">
<summary>Show full derivation · Why the dilution factor cancels</summary>

<a id="theory-20.1.1-p4"></a>
Give the surrounding air a uniform background, which need not be zero. In its exhaust volume $v$, one kilogram of fuel supplies $E$ particles and a mass $K$ of CO₂ above that background. The air mixed in is at the background concentration, so it adds volume but no excess. The same two excess amounts now fill the mixed volume $vF$.

<a id="theory-20.1.1-eq2" tabindex="-1"></a>
[Equation 20.1.1.2](#theory-20.1.1-eq2) · Excesses after mixing

$$
\begin{aligned}
\Delta N &= \frac{E}{vF},\\
\Delta C &= \frac{K}{vF}.
\end{aligned}
$$

<a id="theory-20.1.1-p5"></a>
Divide the first line by the second. Both $v$ and $F$ cancel, and multiplying by $K$ gives [Equation 20.1.1.1](#theory-20.1.1-eq1). We never needed to measure $F$.

</details>

<a id="theory-20.1.1-p6"></a>
For the example, take $v=12$ m³ kg⁻¹ on a dry basis at 273.15 K and 1 atm. The dilution factor is $F=10$ near the tailpipe and $F=1000$ downstream, so the exhaust from one kilogram of fuel fills 120 m³ near the tailpipe and 12,000 m³ downstream. Dividing each excess amount by that volume gives the concentrations below.

| Sample | Excess CO₂ (g m⁻³) | Excess count, ≥23 nm (cm⁻³) | Count per kg fuel |
| --- | ---: | ---: | ---: |
| Near, $F=10$ | 26.3 | 2,500,000 | 3 × 10¹⁴ |
| Downstream, $F=1000$ | 0.263 | 50,000 | 6 × 10¹⁴ |

The table uses rounded values in customary units, so convert before substituting. Downstream, 50,000 cm⁻³ is $5.0\times10^{10}$ m⁻³ and 0.263 g m⁻³ is $2.63\times10^{-4}$ kg m⁻³. [Equation 20.1.1.1](#theory-20.1.1-eq1) uses their ratio, about $1.90\times10^{14}$ particles per kilogram of CO₂. Multiplying by 3.16 gives $E\approx6.0\times10^{14}$ particles per kilogram of fuel.

The CO₂ excess fell 100-fold and the particle excess only 50-fold. The remaining factor of two needs an explanation other than mixing.

### Grow the same solids

<a id="theory-20.1.1-p7"></a>
Give the engine three sizes of solid particle, indexed by $i$. Each kilogram of fuel yields $4\times10^{14}$ at 8 nm, $3\times10^{14}$ at 18 nm and $3\times10^{14}$ at 40 nm. Here $D_i$ is the diameter of a sphere and $E_i$ the number per kilogram of fuel. Let vapor add the same amount $\delta$ to every **diameter**. An ideal counter with size limit $a$ includes each particle whose diameter is at least $a$. Its count per kilogram of fuel, the $E$ of [Equation 20.1.1.1](#theory-20.1.1-eq1) at that limit, is

<a id="theory-20.1.1-eq3"></a>
[Equation 20.1.1.3](#theory-20.1.1-eq3)

$$
E_{\ge a}=\sum_{i:\,D_i+\delta\ge a}E_i .
$$

<a id="theory-20.1.1-p8"></a>
With $\delta=6$ nm the sizes become 14, 24 and 46 nm. The middle group crosses 23 nm, and the count at that limit rises from 3 to $6\times10^{14}$ kg⁻¹. The smallest group crosses 10 nm but stays below 23 nm, so it raises only the 10 nm count, from 6 to $10\times10^{14}$ kg⁻¹. The solids and the total number, $10\times10^{14}$ kg⁻¹, have not changed.

### Could they be new particles?

<a id="theory-20.1.1-p9"></a>
Leave the solids bare. Instead, let vapor form $1\times10^{14}$ new particles at 12 nm and $3\times10^{14}$ at 30 nm per kilogram of fuel. All $4\times10^{14}$ exceed 10 nm and $3\times10^{14}$ of them exceed 23 nm. The two counts rise by those amounts, exactly as they did for growth.

<a id="theory-20.1.1-fig1"></a>
![Grouped bars of particles per kilogram of fuel, in units of ten to the fourteenth. Unchanged, grown and new-particle cases are 6, 10 and 10 at 10 nm and above, then 3, 6 and 6 at 23 nm and above, and 10, 10 and 14 for all sizes.](../../images/exhaust-particles/counts.svg)

**Figure 20.1.1.1.** In these two scenarios, growth alone and formation alone give the same counts at both limits. Counting all sizes separates the coated population from the one with added 12 and 30 nm particles. Their totals are $10\times10^{14}$ and $14\times10^{14}$ particles per kilogram of fuel, respectively. All inputs are synthetic and the counters are ideal.

<a id="theory-20.1.1-p10"></a>
Two limits still rule out some explanations. If all the new particles were 12 nm, the 23 nm count would stay at $3\times10^{14}$ kg⁻¹. But neither limit can say whether a particle grew past it or formed beyond it. Without other sources, coagulation or losses, only formation increases the total in these two cases.

What if both processes occur? Grow the solids as before and add $4\times10^{14}$ particles per kilogram at 5 nm. This mixed case matches all three bars for the new-particle case, yet growth alone raised the count at 23 nm. The total reveals an addition but not which particles crossed the limit.

<a id="theory-20.1.1-p11"></a>
Could a vapor budget decide? Assume 10 mg of condensable material per kilogram of fuel and a density of 1000 kg m⁻³. Coating the solids takes more material than forming the new particles here because 75% of the coating goes to the 40 nm group.

| Where the vapor goes | Mass needed (mg per kg fuel) |
| --- | ---: |
| Coats on all three sizes | 6.96 |
| New 12 and 30 nm particles | 4.33 |
| Coats plus new 5 nm particles | 6.99 |
| Coats plus new 12 and 30 nm particles | 11.29 |

The first three cases all fit the supply, so the budget cannot distinguish them. Only the last combination exceeds it.

A mistake about thickness can also break the budget. Reading 6 nm as the coat's *thickness* adds 12 nm to the diameter. The three plotted counts stay the same, but the coat would need 16.9 mg.

<details class="theory-proof">
<summary>Show full derivation · Mass of coats and new particles</summary>

<a id="theory-20.1.1-p12"></a>
Here $\pi$ is the ratio of circumference to diameter. Take spheres and a coating of density $\rho$ in kg m⁻³. With diameters in metres, subtract each bare volume from its coated volume and add over the groups to get the coating mass $m$ per kilogram of fuel.

<a id="theory-20.1.1-eq4" tabindex="-1"></a>
[Equation 20.1.1.4](#theory-20.1.1-eq4)

$$
m=\frac{\pi\rho}{6}\sum_i E_i\left[(D_i+\delta)^3-D_i^3\right].
$$

<a id="theory-20.1.1-p13"></a>
For $\delta=6$ nm the sum is $1.329\times10^{19}$ nm³ kg⁻¹, or $1.329\times10^{-8}$ m³ kg⁻¹. Multiplying by $\pi\rho/6$ gives $6.96\times10^{-6}$ kg kg⁻¹. The 40 nm group takes 75% of it. At $\delta=0$ the mass is zero, as it should be.

A new particle has no bare core to subtract. For each new size, set the initial diameter to zero and the gain to the full final diameter, and the same sum gives the mass of whole spheres. At the same density, the 12 and 30 nm groups need 4.33 mg per kilogram of fuel. In the mixed case, the 5 nm particles add only 0.03 mg to the 6.96 mg coat.

</details>

<a id="theory-20.1.1-p14"></a>
We imposed the growth. In a real plume, mixing cools the exhaust, which favors [condensation](../thermodynamics/condensation-kinetics.md#theory-4.4.1-p2), and thins the vapor, which opposes it. The outcome depends on the vapor and the time spent at each stage, so the final dilution factor cannot settle it alone.

### Compare bare solids, coated solids and new particles

<a id="theory-20.1.1-p15"></a>
The code dilutes the bare, grown and new-particle populations, then recovers the count per kilogram of fuel from the two excesses. It computes the excesses directly, with the background already subtracted. A population is a list of diameters and numbers, so groups that share a diameter add together. Before reading the output, predict the last column, `per kg fuel`, at the 25 nm limit for each population.

```python
CO2_PER_FUEL = 3.16  # kg/kg
EXHAUST_VOLUME = 12.0  # reference m3 per kg fuel

# Each pair gives diameter (nm) and particles per kg fuel.
solids = [(8, 4e14), (18, 3e14), (40, 3e14)]
grown = [(diameter + 6, number) for diameter, number in solids]
with_new = solids + [(12, 1e14), (30, 3e14)]


def sample(population, limit, dilution):
    """Return excess number (1/m3) and excess CO2 (kg/m3)."""
    volume = EXHAUST_VOLUME * dilution
    counted = sum(
        number for diameter, number in population if diameter >= limit
    )
    return counted / volume, CO2_PER_FUEL / volume


cases = [
    ("near, bare", solids, 10),
    ("down, grown", grown, 1000),
    ("down, new", with_new, 1000),
]
print("case         limit      per cm3   per kg fuel")
for name, population, dilution in cases:
    for limit in (0, 10, 23, 25):  # nm, 0 counts every size
        number, co2 = sample(population, limit, dilution)
        per_fuel = CO2_PER_FUEL * number / co2
        print(f"{name:12} {limit:5} {number / 1e6:12,.0f} {per_fuel:13.1e}")
```

```text
case         limit      per cm3   per kg fuel
near, bare       0    8,333,333       1.0e+15
near, bare      10    5,000,000       6.0e+14
near, bare      23    2,500,000       3.0e+14
near, bare      25    2,500,000       3.0e+14
down, grown      0       83,333       1.0e+15
down, grown     10       83,333       1.0e+15
down, grown     23       50,000       6.0e+14
down, grown     25       25,000       3.0e+14
down, new        0      116,667       1.4e+15
down, new       10       83,333       1.0e+15
down, new       23       50,000       6.0e+14
down, new       25       50,000       6.0e+14
```

<a id="theory-20.1.1-p16"></a>
At 25 nm the middle group, now 24 nm, no longer counts. Growth leaves the reading at $3\times10^{14}$ kg⁻¹, the same as for bare solids. The new 30 nm particles still count, so that case stays at $6\times10^{14}$ kg⁻¹.

Is 25 nm then a general test? Keep the new-particle case as it is and build another mixed case to rival it. Grow the solids by 7 nm instead of 6, and add $4\times10^{14}$ new particles per kilogram at 5 nm. The middle group now reaches exactly 25 nm and counts. The two cases have the same total count and agree at 10, 23 and 25 nm, and the mixed one needs 8.42 mg of vapor, within the 10 mg supply.

Run this after the first block. At which limit will the two counts first differ?

```python
mixed = [(diameter + 7, number) for diameter, number in solids] + [(5, 4e14)]
for limit in (0, 10, 23, 25, 26):
    mixed_count, _ = sample(mixed, limit, 1000)
    new_count, _ = sample(with_new, limit, 1000)
    print(limit, mixed_count == new_count)
```

The first four comparisons print `True`. At 26 nm the result is `False` because the coated 25 nm particles drop out while the new 30 nm particles still count.

### Real counters respond gradually

<a id="theory-20.1.1-p17"></a>
An ideal counter switches from missing every particle to counting every particle at one diameter. A real counter's efficiency rises gradually with size. Its quoted size is usually the *half size*, the diameter at which it detects half the particles, and that [depends on the particle material](../measurements/condensation-counters.md#theory-10.6.1-p13). A counter’s half size describes detection. A [mobility diameter](../measurements/electrical-and-optical-sizing.md#theory-10.2.1-p2) describes how a charged particle moves in an electric field.

A broad size distribution softens the jumps even for an ideal counter. For this comparison only, replace the three solid sizes with one lognormal number distribution that has a median of 20 nm and a geometric standard deviation of 1.8. After 6 nm of growth, a particle counts if its original diameter was at least the limit minus 6 nm. To find the fraction above a threshold, divide the threshold by 20 nm and take the natural logarithm. Divide that result by the natural logarithm of 1.8 and look up the standard normal probability above that value.

Divide the fraction above 4 nm by the fraction above 10 nm, then subtract one. Repeat with 17 and 23 nm. The increases are 13% at 10 nm and 50% at 23 nm, compared with 67% and 100% for the three discrete sizes.

<a id="theory-20.1.1-p18"></a>
In the field, much of the count can lie at the smallest sizes. In February 2018, two counters sampled 132 takeoff plumes about 180 m from a runway centerline at Narita airport. The median was $1.1\times10^{17}$ particles per kilogram of fuel for the counter with a half size of 2.5 nm, and $4.2\times10^{16}$ for the one at 10 nm [[2]](#narita "Takegawa et al. (2021) · §2.1 and §3.2.4, Table 2, p. 1096 · Unheated medians for 132 plumes, not corrected for particle losses or detection efficiency."). The authors did not correct for particles missed in the tubes and counters, so they treat these as lower limits.

### Count what survives heating

<a id="theory-20.1.1-p19"></a>
Heating asks a different question. Evaporate the volatile material and count what is left. Go back to the three discrete sizes, 8, 18 and 40 nm. Ideal heating removes coats and new particles alike, returning every case to those bare solids, $3\times10^{14}$ kg⁻¹ at 23 nm. If the heated count rose downstream too, we would check for additional solids or a change in sampling losses.

To read a real difference between heated and unheated counts as volatile particles, ask three things. Did both lines sample the same exhaust at the same time? Did both counters detect the same sizes? What did the heater leave behind, and what did each line lose?

<a id="theory-20.1.1-p20"></a>
**Same exhaust.** At a roadside in Gothenburg, exhaust from passing heavy-duty trucks was split between an unheated line and one held at 250 °C. Matching spectrometers covered 5.6–560 nm on both lines at once. In the average size distributions, most particles in the mode near 6–10 nm disappeared from the measured range on heating [[3]](#trucks "Zhou et al. (2020) · §2.2, p. 1703, and §3.4, p. 1712 · Simultaneous bypass and thermodenuder lines."). They lost volatile material, but even a surviving core would disappear from view if it shrank below 5.6 nm.

<a id="theory-20.1.1-p21"></a>
At Narita the heated and unheated plumes were *different* plumes, because a valve switched between the two modes every 8 hours. The 63 plumes heated to 350 °C gave a median of $5.7\times10^{15}$ kg⁻¹ at 2.5 nm, about 19 times below the unheated median [[2]](#narita "Takegawa et al. (2021) · §2.1, p. 1088, and §3.2.4, Table 2, p. 1096 · Heated medians for 63 plumes, with the valve switched every 8 h."). Engines and plume conditions may also have differed between periods, so subtracting the medians would not give the volatile count of any plume.

<a id="theory-20.1.1-p22"></a>
**Same sizes.** At Los Angeles airport in 2014, the unheated counter detected particles from about 4 nm and the one behind a 350 °C heater from 7 nm. The authors judged the comparison sound because they expected nonvolatile particles to exceed 10–20 nm [[1]](#lax "Moore et al. (2017) · Methods, particle number and non-volatile particle number · Counter limits and the authors' argument.").

Raising an ideal counter’s limit from 4 to 7 nm hides *additional* survivors from 4 nm up to, but not including, 7 nm. Imagine no losses in either line. Send in 8 nm particles, which the unheated counter detects, and let heating leave solid cores of 3, 5 or 8 nm. The 3 nm core would be missed even if the heated counter also had a 4 nm limit. The 5 nm core is missed only because that limit is 7 nm. The unchanged 8 nm core is counted either way.

<a id="theory-20.1.1-p23"></a>
Real efficiencies rise gradually, so a heated counter can also miss some survivors above 7 nm. The unheated counter responds to a particle's size before heating, and the heated counter to the size that remains. Lower detection efficiency after heating can inflate the inferred volatile share. At Narita, the median share of the heated count below 10 nm was 54% [[2]](#narita "Takegawa et al. (2021) · §3.2.4, Table 2, p. 1096 · Median heated sub-10 nm fraction 0.54."). Small particles can survive heating, but this does not tell us how many lay between 4 and 7 nm at Los Angeles.

<a id="theory-20.1.1-p24"></a>
**What the heater leaves and the lines lose.** “Nonvolatile” means what survives a particular heater. In a laboratory test of the Narita heater with 50 nm particles of a heavy alkane, about 5% were still detected by the counter with the 2.5 nm half size, perhaps as shrunken remnants [[2]](#narita "Takegawa et al. (2021) · §2.3, §3.1 and Table 1, p. 1092 · Tetracontane removal test."). Remnants like these would pass for solids.

Losses to the walls of the heater and tubing push the other way. Suppose the exhaust holds only bare solids, and the heated line delivers 8 for every 10 that the unheated line delivers. The missing 20% would pass for volatile particles, even with identical counters. Report the temperature and time in the heater, and the losses in each line, with the count.

<a id="theory-20.1.1-p25"></a>
A heater shows what survives at one point in the plume. How the particles got there also depends on dilution and age, even with the same engine. In a laboratory comparison of two gasoline cars, published in 1976, lower dilution rates or more time to age produced larger particles [[4]](#history "Sem, Bischof and Kittelson (2011) · Chapter 20, p. 534 · Review of the Miller et al. experiment."). Neither that experiment nor the truck study followed one plume from tailpipe to roadside with paired heated and unheated counters. We cannot tell from them how much of a roadside count formed along the way.

<a id="theory-20.1.2"></a>
## 20.1.2 Distance, work and fuel denominators

<a id="theory-20.1.2-p1"></a>
The airport studies used CO₂ to estimate particle counts per kilogram of fuel. A driver may care instead about particles per kilometre, and an engine tester about particles per unit of work. Knowing the fuel burned over that distance or for that work converts one count into the others.

Keep $E$ as the count per kilogram of fuel from [Equation 20.1.1.1](#theory-20.1.1-eq1), at one stated size limit and heating treatment. Let $g$ be the fuel burned per distance in kg km⁻¹. Let $w$ be the fuel burned per unit of brake work in kg kWh⁻¹. *Brake work* is the work delivered at the engine shaft and has nothing to do with the wheel brakes. The number per distance $L$ in km⁻¹ and the number per brake work $W$ in kWh⁻¹ are

<a id="theory-20.1.2-eq1"></a>
[Equation 20.1.2.1](#theory-20.1.2-eq1)

$$
\begin{aligned}
L &= E\,g,\\
W &= E\,w.
\end{aligned}
$$

<a id="theory-20.1.2-p2"></a>
Use fuel and particles from the same interval. Put our synthetic engine in a vehicle that burns 0.060 kg km⁻¹ and 0.200 kg kWh⁻¹. It does $0.060/0.200=0.30$ kWh of brake work per kilometre.

| Count at ≥23 nm | Per kg fuel | Per km | Per kWh brake work |
| --- | ---: | ---: | ---: |
| Bare solids | 3 × 10¹⁴ | 1.8 × 10¹³ | 6 × 10¹³ |
| After 6 nm of growth | 6 × 10¹⁴ | 3.6 × 10¹³ | 1.2 × 10¹⁴ |

The factor of two survives every conversion. A new denominator cannot repair a mismatch in size limit or heating.

### Changing from fuel to work can reverse the ranking

<a id="theory-20.1.2-p3"></a>
Call our synthetic engine X and compare it with engine Y before any coating or particle formation. Both samples contain only bare solids. At the same 23 nm limit, Y emits 1.2 times as many particles per kilogram of fuel but needs only 0.160 kg kWh⁻¹. Per unit of work, Y emits $1.2\times0.160/0.200=0.96$ times as many as X. Y looks worse per fuel and slightly better per work. The two rankings answer different questions.

<a id="theory-20.1.2-p4"></a>
Return to the vehicle with engine X. Let it burn an extra 0.020 kg while idling during a 1 km trip, still emitting $3\times10^{14}$ particles per kilogram of fuel. The trip total rises from $1.8\times10^{13}$ to $2.4\times10^{13}$, a third more per kilometre, while the count per fuel stays the same. During the idle alone, distance is zero and the count per kilometre is undefined. If the idling engine also delivers no brake work, so is the count per kilowatt-hour. Add particles, distance and work over the whole trip before dividing.

<a id="theory-20.1.2-p5"></a>
> Downstream, the excess CO₂ concentration fell 100-fold and the excess particle concentration at or above 23 nm fell 50-fold, so the count per kilogram of fuel doubled. Matched CO₂ takes out the dilution but does not name the cause of the doubling. In this example, growth alone and formation alone give the same counts at 10 and 23 nm. Counting all sizes separates those two cases if no other source, loss or coagulation intervenes. When both processes act, even that total can leave the cause unresolved. State the size limit, heating, dilution and plume age beside every count per fuel, distance or work.

<a id="theory-20.1.2-p6"></a>
A brake pad sheds particles without burning fuel. How much of that wear enters the air on this trip? [§20.2 separates direct release from dust lifted off the road](road-dust.md#theory-20.2.1-p1).

[Part VI opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="lax"></a>
[1] Moore et al. (2017). [Take-off engine particle emission indices for in-service aircraft at Los Angeles International Airport](https://doi.org/10.1038/sdata.2017.198). *Scientific Data* 4, 170198. [Author manuscript](https://ntrs.nasa.gov/api/citations/20190025880/downloads/20190025880.pdf), Methods, particle number, non-volatile particle number and emission index calculation.
[Return to the tracer ratio](#theory-20.1.1-p2) and [the unequal limits](#theory-20.1.1-p22).

<a id="narita"></a>
[2] Takegawa et al. (2021). [Characteristics of sub-10 nm particle emissions from in-use commercial aircraft observed at Narita International Airport](https://doi.org/10.5194/acp-21-1085-2021). *Atmospheric Chemistry and Physics* 21, 1085–1104. §2.1, §2.3, §3.1, Table 1, §3.2.4 and Table 2.
[Return to the two counters](#theory-20.1.1-p18), [the heated plumes](#theory-20.1.1-p21), [small nonvolatile particles](#theory-20.1.1-p23) and [the heater test](#theory-20.1.1-p24).

<a id="trucks"></a>
[3] Zhou et al. (2020). [A transition of atmospheric emissions of particles and gases from on-road heavy-duty trucks](https://doi.org/10.5194/acp-20-1701-2020). *Atmospheric Chemistry and Physics* 20, 1701–1722. §2.2, p. 1703, and §3.4, p. 1712.
[Return to the paired lines](#theory-20.1.1-p20).

<a id="history"></a>
[4] Sem, G. J., Bischof, O. F., and Kittelson, D. B. (2011). Review of particle size distribution measurements of engine exhaust before 1985. In D. S. Ensor (ed.), [Aerosol Science and Technology: History and Reviews](https://www.rti.org/rti-press-publication/aerosol-science-and-technology-history-and-reviews), RTI Press, chapter 20, p. 534.
[Return to dilution and aging](#theory-20.1.1-p25).
