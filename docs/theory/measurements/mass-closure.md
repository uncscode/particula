---
theorySection: true
theorySymbols:
  i: local-component-index@theory-10.3.1-p4
  y: local-reported-mass@theory-10.3.1-p4
  R: local-channel-response@theory-10.3.1-p4
  P: local-size-ratio@theory-10.3.1-p4
  m: local-component-mass@theory-10.3.1-p4
  r: local-residual@theory-10.3.1-p6
  σ: local-standard-uncertainty@theory-10.3.1-p19
  c: local-air-concentration@theory-10.3.2-p22
  b: local-slope@theory-10.3.2-p22
  q: local-carbon-per-sulfate-salt@theory-10.3.2-p27
  ρ: local-correlation@theory-10.3.2-p29
description: Compare the sum of chemical components with a weighed mass, match size cuts first, and test which cause leaves the residual.
---

# 10.3 Chemical composition and mass closure

<a id="theory-10.3"></a>
<a id="theory-10.3-fig1"></a>
![A balance under the words Where is the rest? On the left stands one block, 427 µg weighed. On the right stands a stack of five coloured components, 392 µg explained, with an open dashed block on top, marked with a question mark and 35.](../../images/mass-closure/toc.svg)

<a id="theory-10.3-p1"></a>
What portion of gravimetric mass can the chemical channels explain? In Pittsburgh, in summer 2001, about 83%. **Gravimetric mass** is the mass that a filter gains on a scale, here 24.1 µg m⁻³. A **chemical channel** is one analysis that reports one or more components, such as ions, carbon or dust. Together the channels found about 20 µg m⁻³ [[1]](#robinson-2005 "Robinson et al. (2005) · Slide 16 · Weighed mass and component bars, summer 2001. The sum is our reading of the bars."). The **residual** is the weighed mass minus the sum of the components, here about 4 µg m⁻³. The authors estimated two causes with opposite signs. Water that was still in the weighed particles had added 3.9 µg m⁻³. Organic matter and nitrate had evaporated from the weighed filter, 1.3 µg m⁻³, but the channels still counted them. Add the water to the 20 µg m⁻³ and take away the evaporated part, and 94% of the weighed mass is explained. Only 1.5 µg m⁻³ stays open.

<a id="theory-10.3-p2"></a>
Is 100% the goal, then? No. In the next winter the channels gave 11.9 µg m⁻³ and the scale 11.6, so they explained 103% [[1]](#robinson-2005 "Robinson et al. (2005) · Slide 17 · The same for winter 2002."). But water and evaporation were at work again, with about +0.6 and −1.0 µg m⁻³, and they nearly cancelled. So **mass closure**, the comparison of the two masses, does not aim at 100%. It asks whether a residual is larger than chance, and what causes it.

<a id="theory-10.3-p3"></a>
We practise on two invented cases, where the truth is known: the day that this chapter has followed, and a season of 120 days. The component masses of Pittsburgh are our readings of the authors' bars, good to about 0.1 µg m⁻³. Calculations without a citation are ours.

## Knowledge graph

<a id="theory-10.3-fig2"></a>
<img src="../../images/mass-closure/graph.svg" width="510" alt="Map titled How much of the weighed mass do the channels explain? For an invented day, the weighed filter, 427 µg, and the channels as read, 279 µg, are matched: same size cut, hours and air volume, every component counted once. This gives the sum, 392 µg or 92%, and leaves the residual, 35 µg. Is the shared error of the factors below 24 µg? Filters, 16 µg: yes. Spectrometer, 60 µg: no, so change the channels or stop. Is the residual larger than 24 µg, twice its random error? If not, report the limit. If yes, list the causes: water, organic multiplier, sea salt, size cut, air volume. Then test them one at a time: dry, add ions, measure the multiplier, one PM₁ inlet. If enough is found, the cause is supported, for the amount found. If not, the result is open, and many days help only if components vary apart." />

<a id="theory-10.3-p4"></a>
Read the map from the top. The first two boxes cannot be subtracted yet, because the channels did not see the same particles as the scale. First match them. Then ask two questions. Is the **shared error** small enough? It comes from the factors that turn a reading into a mass, and it is the same every day. Our day begins with a spectrometer, an instrument that evaporates particles and weighs the fragments. Its shared error of 60 µg is too large. So chemical analyses of filters, with 16 µg, take over. Is the residual larger than twice its **random error**, the typical size of a chance difference? Only then look for causes, and test them one at a time. A small residual proves little, because causes can cancel, as in the winter of Pittsburgh.

<a id="theory-10.3-p5"></a>
Three terms in the map need a meaning. A **PM₁ inlet** is made to pass only particles below 1 µm. The **size cut** is the particle size above which an inlet or an instrument lets fewer than half of the particles through. The **organic multiplier** is the organic matter per organic carbon, because an analysis finds only the carbon.

<a id="theory-10.3.1"></a>
## 10.3.1 Composition response and size cuts

### What must match before we subtract?

<a id="theory-10.3.1-p1"></a>
The scale and the channels must describe the same particles from the same air. We return to [the invented day](filter-chemistry.md#theory-10.14.1-p3). In 24.0 m³ of outside air, 392 µg of dry particles smaller than about 2.5 µm (PM₂.₅) reach a filter of PTFE (Teflon), which is weighed. This time their sulfate never dried, and the filter is weighed at 40% relative humidity (RH). The scale shows 427 µg, after the gain of an unused filter was subtracted. We pretend not to know why.

| What can differ | Weighed filter | Chemical channels |
| --- | --- | --- |
| Size cut | Its inlet, here 2.5 µm | Another inlet, or the lens that focuses particles into a spectrometer |
| Hours | One deposit, often 24 h | Minutes to hours, with gaps |
| Air volume | Outside air through this sampler | Another flow, or air at a standard temperature and pressure |
| Water | What the deposit holds at the RH of the weighing room | Usually not measured |
| Evaporation | Gone from the PTFE filter | May still be found on nylon or in a spectrometer |

<a id="theory-10.3.1-p2"></a>
The first three rows are matters of sampling. Make them equal before you subtract, with the instruments if possible, and with a calculation if not. The last two rows are real differences between the filter and the analyses, so they belong in the residual, where we want to find them.

### What does one channel report?

<a id="theory-10.3.1-p3"></a>
It reports the mass that its size cut lets through, times its response to that component.

<a id="theory-10.3.1-p4"></a>
Number the components with $i$. Let $m_i$ be the dry mass of component $i$ that arrives behind the inlet of the scale, in µg. Choose one channel for it, and let $y_i$ be the mass that this channel reports, scaled to the air volume of the scale. The **response** $R_i$ is the reported mass per mass of the component that the channel receives. The **size ratio** $P_i$ is the mass that passes the size cut of the channel, over the mass that passes the inlet of the scale. If the channel lets larger particles through than the scale does, $P_i$ is above 1.

<a id="theory-10.3.1-eq1"></a>
[Equation 10.3.1.1](#theory-10.3.1-eq1)

$$
y_i=R_i\,P_i\,m_i .
$$

<a id="theory-10.3.1-p5"></a>
On our day, 75 µg of organic carbon stand for 135 µg of organic matter, so $R$ = 75/135 = 1/1.8 = 0.56. The 1.8 is the organic multiplier. It is [assumed, not measured](filter-chemistry.md#theory-10.14.3-p15). The five elements that X-rays find in the dust weigh 12.8 of its 30 µg, so $R$ = 0.43. An aerosol mass spectrometer is already corrected for [the particles that bounce](aerosol-mass-spectrometry.md#theory-10.15.3), so $R$ = 1. But its lens passes only 0.76 of the PM₂.₅ mass that can evaporate, so [$P$ = 0.76](aerosol-mass-spectrometry.md#theory-10.15.1-p6).

<a id="theory-10.3.1-p6"></a>
These numbers, $R$, $P$ and the multiplier, are the **factors** that turn a reading into a mass. Divide each reading by its $R$ and $P$, and add each component once. This gives the sum $m_\text{sum}$ behind the inlet of the scale. Subtract it from the weighed gain $\Delta m$ to find the residual $r$. In the [spectrometer section](aerosol-mass-spectrometry.md#theory-10.15.3), $R$ and $r$ mean other things.

<a id="theory-10.3.1-eq2"></a>
[Equation 10.3.1.2](#theory-10.3.1-eq2)

$$
m_\text{sum}=\sum_i\frac{y_i}{R_i\,P_i},\qquad
r=\Delta m-m_\text{sum} .
$$

<a id="theory-10.3.1-p7"></a>
A positive $r$ means that the sum lacks mass. The ratio $m_\text{sum}/\Delta m$ is the [explained fraction](filter-chemistry.md#theory-10.14.3-p17). The equation fails if a response is zero. The spectrometer does not see soot or dust, so no factor can bring them back from its reading. They need channels of their own.

### How much of our day do the channels explain?

<a id="theory-10.3.1-p8"></a>
The spectrometer and the soot channel alone, as read and without the X-rays, give 279 of 427 µg, or 65%. With dust from X-rays and a matched size cut, it is 92%. Here are the channels, in µg.

| Component | Channel | $y$ | $R$ | $P$ | $y/(RP)$ |
| --- | --- | ---: | ---: | ---: | ---: |
| Sulfate | Spectrometer | 66.3 | 1 | 0.76 | 87.2 |
| Nitrate | Spectrometer | 54.2 | 1 | 0.76 | 71.3 |
| Ammonium | Spectrometer | 40.7 | 1 | 0.76 | 53.5 |
| Organic matter | Spectrometer | 102.6 | 1 | 0.76 | 135 |
| Soot, as elemental carbon | Heated quartz filter | 15.0 | 1 | 1 | 15 |
| Dust | X-rays on the weighed filter | 12.8 | 0.43 | 1 | 30 |
| Sum | | 279 without dust | | | 392 |

<a id="theory-10.3.1-fig1"></a>
<img src="../../images/mass-closure/match.svg" width="510" alt="Four horizontal bars. The weighed filter, 427 µg. Channels as read, 279 µg or 65%, with 148 µg missing. Dust added, 309 µg or 72%, with 118 missing. Size cut matched, 392 µg or 92%, with 35 missing. The ions are drawn as ammonium sulfate and ammonium nitrate." />

**Figure 10.3.1.1.** Most of the first gap is not missing chemistry. The three ions are drawn as two salts: 32.8 µg of the ammonium belongs to the sulfate and 20.7 µg to the nitrate. This makes 120 and 92 µg, or 91 and 70 µg as read.

<a id="theory-10.3.1-p9"></a>
Two corrections lead from 279 to 392 µg. Dust adds 30 µg. The lens correction, 264/0.76 = 347 instead of 264 µg, adds 83 µg.

<a id="theory-10.3.1-p10"></a>
How sure is the lens correction? The 0.76 rests on [an assumed size distribution and density](aerosol-mass-spectrometry.md#theory-10.15.1-p6). For values from 0.74 to 0.80, the sum runs from 401 to 375 µg, and the residual from 26 to 52 µg. The response is less certain still. It is [uncertain by about 17%](aerosol-mass-spectrometry.md#theory-10.15.3-p30), mostly because particles bounce. That is 59 of the 347 µg, more than the 35 µg that we want to explain. So we cannot search with the spectrometer.

### Does one inlet give one size cut?

<a id="theory-10.3.1-p11"></a>
Not if an instrument has a finer cut of its own. Suppose that we kept the spectrometer. Put it, the scale and the soot channel behind one PM₁ inlet, and dry the deposit completely. The scale then shows 330 µg. The spectrometer and the soot channel give 276 µg, so 54 µg is still missing. The lens takes 51 of it, and dust is the other 3. The lens passes one half at about 680 nm of the [aerodynamic diameter](../properties/equivalent-diameters.md#theory-3.4.2-p1) that rates an inlet. So behind the PM₁ inlet the size ratio is 0.84, not 1.

<a id="theory-10.3.1-p12"></a>
Two filters can disagree in the same way. The program below lets one filter for the chemistry sample behind a PM₁ inlet, while the weighed filter sits behind the PM₂.₅ inlet. Salts, organic matter and elemental carbon share the [fine mode of the filter section](filter-gravimetry.md#theory-10.12.1-fig1), and all dust is in its coarse mode.

```python
import numpy as np
import particula as par
from scipy.stats import norm

# Invented day: dry mass behind the 2.5 µm inlet (µg) and its size mode
below_inlet = np.array([212.0, 135.0, 15.0, 30.0])
names = ("salts", "organic matter", "elemental carbon", "dust")
median = np.array([0.4e-6, 0.4e-6, 0.4e-6, 6.0e-6])  # aerodynamic, by mass, m
spread = np.array([2.0, 2.0, 2.0, 2.2])  # geometric standard deviation
diameter = np.geomspace(1e-9, 1e-3, 4001)  # far wider than every mode, m


def passed(cut, width=1.2):
    """Return the share of each component that a separator lets through."""
    curve = norm.cdf(np.log(cut / diameter) / np.log(width))
    share = []
    for mode in zip(median, spread, strict=True):
        density = par.particles.get_lognormal_pdf_distribution(
            diameter, *(np.array([value]) for value in mode), np.array([1.0])
        )
        share.append(np.trapezoid(curve * density, diameter))
    return np.array(share)


below_one = below_inlet * passed(1.0e-6) / passed(2.5e-6)
for name, *masses in zip(names, below_one, below_inlet, strict=True):
    print(f"{name:16s} PM1 {masses[0]:5.1f}  PM2.5 {masses[1]:5.1f} µg")
weighed = below_inlet.sum()  # dry, nothing lost, no weighing error
for label, total in (("PM1", below_one.sum()), ("PM2.5", below_inlet.sum())):
    print(f"{label} sum {total:.0f} µg, residual {weighed - total:.0f} µg")
```

It prints:

```text
salts            PM1 191.7  PM2.5 212.0 µg
organic matter   PM1 122.1  PM2.5 135.0 µg
elemental carbon PM1  13.6  PM2.5  15.0 µg
dust             PM1   2.9  PM2.5  30.0 µg
PM1 sum 330 µg, residual 62 µg
PM2.5 sum 392 µg, residual 0 µg
```

<a id="theory-10.3.1-p13"></a>
The first residual is 62 µg, or 16% of the weighed mass, and nothing is missing, lost or wet.

### What do real comparisons show?

<a id="theory-10.3.1-p14"></a>
The size cut can decide between agreement and a gap of 30%. At Melpitz, in Germany, a chemical monitor and a black carbon monitor were compared with weighed filters for more than five years. Against PM₁ filters the slope was 1.02, and against PM₂.₅ filters it was 0.69 [[2]](#poulain-2020 "Poulain et al. (2020) · Abstract and pp. 4984–4985 · Slopes against weighed PM1 and PM2.5 filters."). A slope of 1.02 means that the monitors gain 1.02 µg m⁻³ when the scale gains 1. This test is fair, because the efficiency of the chemical monitor came from the composition and not from the filters. The first slope is for days on which PM₁ was more than 0.6 of PM₂.₅. In autumn that slope was 1.31, so part of the good agreement is an average.

<a id="theory-10.3.1-p15"></a>
Do not carry a size ratio from one place to another. In Nanjing, in humid autumn haze, two spectrometers stood side by side, one with a PM₁ and one with a PM₂.₅ lens. Of the 68.7 µg m⁻³ that the second one saw, 53% was missing from the first, which also had another kind of vaporizer [[3]](#zhang-2017 "Zhang et al. (2017) · Abstract and pp. 14506–14508 · Mass between 1 and 2.5 µm.").

<a id="theory-10.3.1-p16"></a>
Even samplers with the same nominal cut can disagree. At six sites in the United States, two networks measured the same air from 2019 to 2022. Their component sums were 8.6 and 8.5 µg m⁻³, but their weighed masses were 7.8 and 9.0 [[4]](#hand-2024 "Hand et al. (2024) · Table 3, p. 8, and §2.3, p. 6 · Annual averages of IMPROVE and CSN at collocated sites."). By our subtraction, the residual is −0.8 µg m⁻³ in one network and +0.5 in the other. So a residual describes the samplers and formulas as well as the air.

### How large must a residual be?

<a id="theory-10.3.1-p17"></a>
Larger than twice its random error. A smaller one may be chance, so do not search for its cause. We state every error as a **standard uncertainty**, one standard deviation.

<a id="theory-10.3.1-p18"></a>
For the search, filters replace the spectrometer. Ions now come from a nylon filter, which also holds nitrate that evaporates, carbon from a quartz filter, and dust from X-rays on the weighed filter. All sit behind the same kind of 2.5 µm inlet, so every $P$ is 1. These are three samplers, each with its own air volume. We built both sets from the same air, so the sum is again 392 µg.

<a id="theory-10.3.1-p19"></a>
Let $\sigma_\text{w}$ be the random error of the weighed gain, $\sigma_\text{sum}$ that of the sum and $\sigma_r$ that of the residual, all in µg. The weighing and the analyses are independent, so their squares add, although we subtract the masses.

<a id="theory-10.3.1-eq3"></a>
[Equation 10.3.1.3](#theory-10.3.1-eq3)

$$
\sigma_r^2=\sigma_\text{w}^2+\sigma_\text{sum}^2 .
$$

<a id="theory-10.3.1-p20"></a>
We take 5 µg for the weighing, and [11.1 µg for the sum](filter-chemistry.md#theory-10.14.3-p24). Then $\sigma_r=\sqrt{5^2+11.1^2}$ = 12 µg, and twice this is 24 µg. Our 35 µg is larger. Calculate this limit for each filter, because the 5 µg does not shrink with the deposit. The equation holds if all filters sampled the same volume of air. If each of the three volumes has an independent error of 2%, $\sigma_r$ rises to 15.5 µg and the limit to 31 µg. If a common reference meter leaves only 0.5%, $\sigma_r$ stays at 12 µg, and we assume this for our day.

<a id="theory-10.3.1-p21"></a>
The errors of the factors are shared by all similar filters, so they do not belong in $\sigma_r$. On our day every $P$ is 1, and two factors matter. The organic multiplier of 1.8 may be wrong by 0.2, which moves the sum by 0.2 × 75 = 15 µg. The factor for dust may be wrong by 15%, or 4.5 µg. The shared error is √(15² + 4.5²) = 16 µg. This is below our limit of 24 µg, and the 60 µg of the spectrometer set is not. Above the limit, a wrong factor alone could look like a residual. Below it a search is worthwhile, but the factors are not excluded. If you average 100 similar days, the 12 µg of random error falls to 1.2 µg, and the 16 µg stays.

<a id="theory-10.3.1-p22"></a>
So two numbers answer two questions. The 35 µg is 2.9 times the random error, so the scale and the channels really differ. It is only 1.8 times both errors together, √(12² + 16²) = 20 µg, so a wrong factor may be the reason. How can we find out?

<a id="theory-10.3.2"></a>
## 10.3.2 Water, volatility and missing mass

### How much water can the salts hold?

<a id="theory-10.3.2-p1"></a>
Exactly enough. Our day has 120 µg of ammonium sulfate and 92 µg of ammonium nitrate. From here on, “sulfate” and “nitrate” mean these salts. If the sulfate is still a solution at 40% RH, it [holds 35 µg of water](filter-gravimetry.md#theory-10.12.2-p5), which no channel reports. If it has crystallized, it holds none. We assume that nitrate and organic matter are dry, but on a real filter they [can hold water too](filter-gravimetry.md#theory-10.12.2-p12).

| RH of the weighing room | Water if the sulfate is still liquid (µg) | Water if it has crystallized (µg) |
| ---: | ---: | ---: |
| 30% | 22 | 0 |
| 35% | 28 | 0 |
| 40% | 35 | 0 |
| 45% | 43 | 0 |

<a id="theory-10.3.2-p2"></a>
[Its history decides](filter-gravimetry.md#theory-10.12.2-p4) which column applies. A drying drop of pure ammonium sulfate crystallizes near 35% RH, and the crystal stays dry until about 80%. Acidic sulfate, or sulfate mixed with other compounds, can stay liquid below 35%.

<a id="theory-10.3.2-p3"></a>
The table shows what is possible, not what is there. Weighed filters from real sites [held much less water](filter-gravimetry.md#theory-10.12.2-p13) than fully liquid sulfate would. So do not add calculated water to the sum and call the budget closed. And a small residual does not exclude water. Weigh the same liquid deposit at 30% RH, and the residual is 22 µg. This is below our 24 µg, so one day cannot show it, although the water is there.

<a id="theory-10.3.2-p4"></a>
Is water seen in real residuals? In 2011 IMPROVE, a network in the United States that monitors particles and visibility, moved its scales to a room without its own humidity control. From then on, the ratio of the weighed mass to the component sum was higher, most clearly for filters weighed at high humidity [[5]](#white-2016 "White (2016) · pp. 1–2 and Fig. 2 · Ratio of weighed to reconstructed mass by laboratory humidity."). The comparison used only filters with little ammonium nitrate, so that its loss could not hide the effect. This points to water, but gives no amount.

### What else leaves the same residual?

<a id="theory-10.3.2-p5"></a>
At least four other causes. Two of them are the size cut and the air volume, although we have matched both. A match uses the rated cut of an inlet and the recorded flow, and either can be wrong until it is checked. In each row below, the readings are the same: the scale shows 427 µg, the components add up to 392 µg, and the charges of the three ions balance. Trace the [losses between the air and each instrument](inlet-sampling.md#theory-10.1.1-eq1) separately.

| Cause | What would have to be true |
| --- | --- |
| Water | All the sulfate is still liquid at 40% RH |
| Multiplier | The organic matter is 2.27 times its carbon, not 1.8 times |
| Sea salt | 14 µg of sodium and 21 µg of chloride were not analysed |
| Size cut | Ions and carbon were sampled behind a cut near 1 µm and miss 9% of their mass |
| Air volume | The ion and carbon samplers drew 9% less air than they recorded |

<a id="theory-10.3.2-p6"></a>
The numbers follow from the 35 µg. The multiplier needs 1.8 + 35/75 = 2.27, inside the range [reported for aged particles](filter-chemistry.md#theory-10.14.3-p15). The ion and carbon samplers found 392 − 30 = 362 µg, because dust is measured on the weighed filter itself. If the true mass is 362 + 35 = 397 µg, they found 91% of it.

<a id="theory-10.3.2-p7"></a>
If no cause is tested, raising the multiplier to 2.27 closes the budget on this day in all five cases. It is right in only one.

### Which test tells them apart?

<a id="theory-10.3.2-p8"></a>
One on which the causes disagree. Four tests and a check of the air flow cover our five causes. A fifth test looks for losses.

<a id="theory-10.3.2-fig1"></a>
<img src="../../images/mass-closure/tests.svg" width="510" alt="Table of small bars, five causes by four tests, with the residual left in µg. Water: 0 after test A, 32 after B, 35 after C and D. Multiplier: 35, 32, 35 and 0. Sea salt: 35, 3, 0 and 35. Size cut: 35, 0, 35 and 35. Air volume: 35, 32, 35 and 35, so none responds. The errors of the tests are 7, 17, 2.5 and 14 µg." />

**Figure 10.3.2.1.** Each test removes the residual for some causes and leaves it for the others. The number under each test is its own standard uncertainty. The residual that is left keeps its 12 µg after A and C, and has 18 µg after D. Test B leaves 32 µg even where it finds nothing, because only 0.90 of the fine mass passes the PM₁ inlet.

<a id="theory-10.3.2-p9"></a>
**A. Dry the weighed filter** below 30% RH, bring it back to 40% and weigh it again. Liquid sulfate crystallizes and loses its 35 µg of water. The other four causes predict no change. Two weighings of 5 µg each give an uncertainty of 7 µg. This works on our day, because the sulfate is neutral and in particles of its own. Mixed with nitrate it can stay liquid [down to about 20% RH](filter-gravimetry.md#theory-10.12.2-p12), and acidic sulfate may not crystallize at all. Water in nitrate or organic matter can come back at 40%. In all these cases, *no change* does not exclude water. Weigh at several humidities instead, and see whether the mass follows them.

<a id="theory-10.3.2-p10"></a>
Nitrate and organic matter can evaporate in dry air, and this lowers the mass too. So dry the filter a second time. A crystal has no more water to lose, but evaporation usually goes on. A second loss above 14 µg flags continued loss. A smaller one cannot rule out nitrate or organic matter leaving entirely in the first drying. For the organic material, compare [the share in particles at equilibrium](../thermodynamics/organic-partitioning.md#theory-4.3.2-p1) with what remains after drying.

<a id="theory-10.3.2-p11"></a>
**B. Use one kind of PM₁ inlet** for the weighed filter and all filters for the chemistry. This needs new days, so run the old inlets beside it. If the size cuts were the cause, they are now equal and the residual is gone. If fine material was missing, the part of it that passes PM₁ still is. On our day this is 0.90, or 32 µg. In haze with larger particles it can be far less, so measure it: take the ratio of the sulfate behind the two sets of inlets, new over old. Sea salt is mostly coarse. With the size distribution of our dust, only 3 of its 35 µg pass this inlet.

<a id="theory-10.3.2-p12"></a>
**C. Analyse sodium and chloride** in the extract of the ions. An error of 5% in each ion gives 1.3 µg. We take 2.5 µg, to leave room for what an unused filter releases.

<a id="theory-10.3.2-p13"></a>
**D. Measure the multiplier.** A high-resolution spectrometer finds [the oxygen and hydrogen per carbon](aerosol-mass-spectrometry.md#theory-10.15.2) of the organic matter. For single compounds the mean error is [8%](aerosol-mass-spectrometry.md#theory-10.15.2). This is 0.08 × 135 = 11 µg, or 14 µg if the multiplier is 2.27. Such a test misses the 35 µg about 3 times in 10. It depends on the compounds, so measuring the same organic matter again hardly helps.

<a id="theory-10.3.2-p14"></a>
**E. Compare nitrate ion masses** for the same air volume. Take PTFE minus nylon, with nitric acid gas removed before the nylon filter. Extract the PTFE after both dryings because extraction destroys the deposit. A negative difference means less nitrate remains on PTFE. If the missing salt is ammonium nitrate, multiply the signed ion difference and its uncertainty by 80/62 to get salt masses.

<a id="theory-10.3.2-p40"></a>
For this example, take independent standard uncertainties of 3.55 µg on each filter, about 5% of the reference load of 71.3 µg of nitrate ion. Their difference has uncertainty $\sqrt{2}\times3.55$ µg, about 5 µg of nitrate ion. We keep the same absolute uncertainties at lower loads. For other filters use the uncertainties at the actual loads and account for any shared errors.

<a id="theory-10.3.2-p41"></a>
Suppose nylon retains the nitrate from 20 µg of ammonium nitrate. If PTFE loses all that salt before weighing, A reads 0 then 0 µg and the original residual falls by 20 µg. If the salt leaves during the first drying, A reads 20 then 0 µg and the original residual is unchanged. Either way E reads −15.5 µg of nitrate ion, equivalent to −20 µg of salt. With 10 µg of water also present at weighing and lost on first drying, the latter case gives 30 then 0 µg. The signed balance $30-20=10$ µg is correct. The salt lost during drying cancels. Calling all 30 µg water and all 20 µg salt lost before weighing would give the right net mass for the wrong reasons.

<a id="theory-10.3.2-p42"></a>
How much salt was already missing at weighing? Assume matched collection, quantitative nitrate recovery on the reference, no mass gains, and only nonnegative losses. Attribute the entire nitrate deficit to ammonium nitrate and assume no salt escapes between weighing and extraction outside the two measured dryings. Let $L$ be the total salt deficit in µg, the negative of the signed salt difference in E. Let $D$ be the cumulative mass decrease in µg over **both** dryings in A. At most $D$ µg of salt could have left during drying. With exact observations the loss before weighing therefore lies between $\max(0,L-D)$ and $L$. If $L=20$ µg and the dryings remove 3 and 2 µg, at least 15 and at most 20 µg left before weighing. With no drying loss at all, the entire deficit predates drying.

<a id="theory-10.3.2-p43"></a>
Use both readings even when the second loss falls below the 14 µg screening threshold. The middle weighing cancels in their sum. With independent 5 µg errors on the initial and final weighings, $D$ has standard uncertainty $\sqrt{5^2+5^2}$ ≈ 7 µg. For independent tests A and E, combine the uncertainties of $L$ and $D$ in quadrature before testing whether $L-D$ exceeds zero. Otherwise include their covariance. The residual shares the initial weighing with $D$ and the reference analysis with $L$. Do not treat it as independent evidence or use it to supply a missing drying measurement.

<a id="theory-10.3.2-p44"></a>
To separate the two stages directly, measure nitrate independently at the original weighing or extract a matched undried replicate then. Within the bounds, the timing and the split between water and volatile material remain open.

<a id="theory-10.3.2-p45"></a>
For organic vapour on the quartz filter, the test is a [backup filter](filter-chemistry.md#theory-10.14.3-p13). If both PTFE filters lost the same nitrate before weighing and the second supplies the ions, both sides lack it. Then the residual is zero, and [nothing shows the loss](filter-chemistry.md#theory-10.14.3-fig1).

<a id="theory-10.3.2-p15"></a>
When is a cause supported? Tests A, C, D and E measure a drying loss, omitted sea salt, a change in assigned organic matter and a nitrate difference. Call an amount *found* if its magnitude exceeds twice the uncertainty of its test, which is 14 µg for test A. Subtract only signed contributions established for the original weighing. The causes are supported, for these amounts, if the rest lies within twice its own random error of zero.

<a id="theory-10.3.2-p16"></a>
For independent errors in the rest, add the squares of $\sigma_r$ and of the uncertainty of each found amount. After test D this is √(12² + 14²) = 18 µg, so the limit is 37 µg. Test A is the exception. Its dry weighing replaces the first one, so the rest keeps 12 µg and the limit 24 µg.

<a id="theory-10.3.2-p17"></a>
Do all the tests, also after one has found something, because causes can add up. Suppose we have excluded volatile losses and that 35 µg of water and 35 µg of sea salt leave a residual of 70 µg. Test A finds the water, but the 35 µg that is left is above the limit. Test C finds the rest. Small amounts can hide. If half of our 35 µg is water and half is a wrong multiplier, test A finds about 17 ± 7 µg and test D too little to count. Then report 17 µg of water and 18 ± 12 µg that may be chance or a second cause.

<a id="theory-10.3.2-p18"></a>
Test B gives no amount for the first day. It shows only whether the missing mass is **coarse**, which here means that less of it passes the PM₁ inlet than of the sulfate. On one day the difference between the two sets is uncertain by √(12² + 12²) = 17 µg, and on the average of four days by 9 µg. The shared error hardly matters, because both sets contain it. A coarse result does not prove a wrong cut, because a coarse component that no channel sees also stops at the PM₁ inlet.

<a id="theory-10.3.2-p19"></a>
A wrong air volume looks the same as any fine material that no channel sees. So first check the flows with a reference meter.

### What did tests in the field show?

<a id="theory-10.3.2-p20"></a>
**One cause passed its test.** In Taiwan, on 26 days, weighed filters gave 12.5% less mass than a monitor that corrects for evaporation. The authors measured this loss in a second sampler, which catches the ions that evaporate from its filter. With these ions added, the filter mass was 5.4% above the monitor [[6]](#liu-2014 "Liu et al. (2014) · Abstract and §3.4, p. 52 · Weighed mass against an FDMS monitor before and after adding evaporated ions."). The gap moved as evaporation predicts, but too far. The authors explain it: the second sampler strips vapours from the air before its filter, so more evaporates there than from the weighed filter. A test must describe the filter that it corrects.

<a id="theory-10.3.2-p21"></a>
**Another correction closed the budget but failed the test.** On Crete, in summer 2001, water on the salts could have been the missing mass. If the salts were multiplied by 1.29, a published factor for bound water, the budget closed on average. But the residual was +11.5% of the weighed mass until 12 August and −3.8% after it, and the salts did not change with it. The ratio of black carbon to total carbon did. This suggested to the authors that the organic multiplier mattered more than water [[7]](#sciare-2005 "Sciare et al. (2005) · pp. 2259–2260 and Fig. 4 · Bound water factor, change of the residual on 12 August, and fitted multipliers."). The first period would need a multiplier of 2.7 to 2.9, which they called unrealistic. They named another possibility: organic matter lost from the quartz filter for the carbon analysis, which makes the sum too low.

### What can many days tell us?

<a id="theory-10.3.2-p22"></a>
Each cause has its own companion: water follows the salts, and a wrong multiplier follows the carbon. So if the components change from day to day, a fit can share out the residual. Let $c$ be a concentration in air, in µg m⁻³. The labels mean ammonium sulfate (AS), ammonium nitrate (AN) and organic carbon (OC). Subtract the elemental carbon (EC) and the dust from the weighed mass, and fit one **slope** $b$ for each of the other three components.

<a id="theory-10.3.2-eq1"></a>
[Equation 10.3.2.1](#theory-10.3.2-eq1)

$$
c_\text{weighed}-c_\text{EC}-c_\text{dust}
\approx b_\text{AS}\,c_\text{AS}+b_\text{AN}\,c_\text{AN}+b_\text{OC}\,c_\text{OC} .
$$

<a id="theory-10.3.2-p23"></a>
A slope is the mass on the weighed filter per mass that the chemical analysis found [[8]](#simon-2011 "Simon et al. (2011) · §2.2, pp. 2936–2937 · Meaning and bounds of the coefficients."). It compares two filters and is not a property of the compound. Our invented season has 120 days with the average composition of our day. We give it true slopes of 1.29 for sulfate, because liquid sulfate holds 0.29 g of water per gram, 0.75 for nitrate, because a quarter evaporates, and 1.80 for carbon. We add a random error of 1 µg m⁻³. This is twice the $\sigma_r$ of our day, 12 µg in 24.0 m³ or 0.5 µg m⁻³, because real days also differ in other ways.

<a id="theory-10.3.2-p24"></a>
The program fits three seasons. In the first, the components change independently. In the second, OC follows the sulfate. In the third, it follows the sulfate and its analysis has a random error of 15%. As a check, each fit then predicts a smoke day, with the average composition but twice the OC.

```python
import numpy as np

rng = np.random.default_rng(103)
days = 120
# Weighed mass per mass found: water kept, nitrate lost, OC to organic matter
truth = np.array([1.29, 0.75, 1.80])
mean = np.array([5.0, 3.8, 3.1])  # sulfate salt, nitrate salt, OC, µg/m³
smoke = mean * [1, 1, 2]  # a day with twice the OC


def fit(together, carbon_error):
    """Regress invented weighed masses on three components."""
    weather = rng.standard_normal((days, 3))
    if together:  # OC follows the sulfate salt almost exactly
        weather[:, 2] = 0.99 * weather[:, 0] + 0.141 * weather[:, 2]
    air = mean * np.exp(0.5 * weather - 0.125)  # lognormal days, µg/m³
    # EC and dust are already subtracted. The rest is random error.
    weighed = air @ truth + rng.normal(0, 1.0, days)
    found = air * (1 + rng.normal(0, [0, 0, carbon_error], (days, 3)))
    slope, squares, *_ = np.linalg.lstsq(found, weighed, rcond=None)
    variance = squares[0] / (days - 3)
    error = np.sqrt(variance * np.diag(np.linalg.inv(found.T @ found)))
    print(f"together {together}, OC error {carbon_error:.0%}: ", end="")
    print(*(f"{a:.2f}±{b:.2f}" for a, b in zip(slope, error, strict=True)))
    print(f"  scatter {variance**0.5:.2f}, smoke day {smoke @ slope:.1f} µg/m³")


print(f"truth {truth}, smoke day {smoke @ truth:.1f} µg/m³")
for case in ((False, 0.0), (True, 0.0), (True, 0.15)):
    fit(*case)
```

It prints:

```text
truth [1.29 0.75 1.8 ], smoke day 20.5 µg/m³
together False, OC error 0%: 1.29±0.03 0.74±0.04 1.80±0.05
  scatter 1.01, smoke day 20.4 µg/m³
together True, OC error 0%: 0.89±0.30 0.77±0.04 2.43±0.49
  scatter 1.02, smoke day 22.4 µg/m³
together True, OC error 15%: 2.02±0.15 0.70±0.04 0.65±0.23
  scatter 1.10, smoke day 16.8 µg/m³
```

<a id="theory-10.3.2-fig2"></a>
<img src="../../images/mass-closure/days.svg" width="510" alt="Slope of OC against slope of sulfate salt. Case a, vary apart: a small cloud on the true slopes, 1.29 and 1.80. Case b, vary together: a long thin line of points through the truth, from about 0.6 and 2.8 to about 2.1 and 0.4, where case c covers it. Case c, vary together with an OC error of 15%: a cloud on the same line but far from the truth, around 2.2 and 0.3. The scatter of the fits is 1.0, 1.0 and 1.1 µg/m³." />

**Figure 10.3.2.2.** Components that rise and fall together cannot be told apart. Each point is the fit to one invented season of 120 days, with 500 seasons for each case. The scatter is what a fit leaves of the weighed mass.

<a id="theory-10.3.2-p25"></a>
**Independent components work.** All slopes and the smoke day are right.

<a id="theory-10.3.2-p26"></a>
**Components that vary together do not.** In the second season, sulfate gets 0.89 ± 0.30 and OC 2.43 ± 0.49. The scatter is as small as before, but the fit no longer shows whether the sulfate holds water. The wide errors warn us.

<a id="theory-10.3.2-p27"></a>
Let $q$ be the OC per ammonium sulfate, here 3.1/5.0 = 0.62. If it is the same every day, then $c_\text{OC}=q\,c_\text{AS}$, and two terms of the fit become one.

<a id="theory-10.3.2-eq2"></a>
[Equation 10.3.2.2](#theory-10.3.2-eq2)

$$
b_\text{AS}\,c_\text{AS}+b_\text{OC}\,c_\text{OC}
=(b_\text{AS}+q\,b_\text{OC})\,c_\text{AS} .
$$

<a id="theory-10.3.2-p28"></a>
Only the bracket is measured. Its true value is 1.29 + 0.62 × 1.80 = 2.41. The second fit gives 0.89 + 0.62 × 2.43 = 2.40, and the third 2.02 + 0.62 × 0.65 = 2.42. All three are right about the bracket, and two are wrong about its parts. No number of similar days can change this if $q$ is constant.

<details class="theory-proof">
<summary>Show full derivation · How fast the errors grow</summary>

<a id="theory-10.3.2-p29"></a>
Take two components with concentrations $c_1$ and $c_2$ and no others. The concentrations are exact, and each weighed mass has an independent random error with standard deviation $\sigma$. Sum over all days. Let $\rho$ measure how closely the two follow each other: it is 1 if their ratio is constant.

<a id="theory-10.3.2-eq3" tabindex="-1"></a>
[Equation 10.3.2.3](#theory-10.3.2-eq3) · Standard uncertainty of one slope

$$
\begin{aligned}
\rho&=\frac{\sum c_1c_2}{\sqrt{\sum c_1^2\,\sum c_2^2}},\\
\begin{pmatrix}\sigma_1^2&\sigma_{12}\\ \sigma_{12}&\sigma_2^2\end{pmatrix}
&=\sigma^2\begin{pmatrix}\sum c_1^2&\sum c_1c_2\\ \sum c_1c_2&\sum c_2^2\end{pmatrix}^{-1},\\
\sigma_1^2&=\frac{\sigma^2\sum c_2^2}{\sum c_1^2\sum c_2^2-\left(\sum c_1c_2\right)^2}
=\frac{\sigma^2}{\sum c_1^2}\,\frac{1}{1-\rho^2}.
\end{aligned}
$$

<a id="theory-10.3.2-p30"></a>
Here $\sigma_1$ and $\sigma_2$ are the standard uncertainties of the two slopes, $\sigma_{12}$ is their covariance, and the second line is the standard result of least squares. But $\rho$ is not the usual correlation, which first subtracts the averages. Concentrations are never negative, so $\rho$ is not zero even for independent components. It is about 0.78 in our first season and 0.9975 in the second, so the uncertainty should grow about ninefold. In our 500 seasons it grows eightfold, with nitrate as a third component. The third season is not covered, because its OC is not exact.

</details>

<a id="theory-10.3.2-p31"></a>
**The third season is the dangerous one.** Sulfate gets 2.02 ± 0.15 and OC 0.65 ± 0.23. The errors look small, and both slopes are wrong by about five of them. Over 500 seasons, the averages are 2.20 and 0.33. When OC is measured badly, the sulfate tells the fit more about the true OC than the OC analysis does. So the fit moves mass from the noisy component to its cleaner partner. The error from the fit does not know this, and more days do not repair it. Telling the fit about the 15% does not settle it. Effective variance, which gives uncertain days less weight, still gave 2.2 for the sulfate as the middle value. Total least squares, which also allows errors in the components, gave 1.2, and two thirds of the seasons lay between about 0 and 1.8. Subtracting the expected error of the OC gave 1.6, and two thirds lay between about 0 and 3.5.

<a id="theory-10.3.2-p32"></a>
The smoke day reveals the failure. Its true mass is 20.5 µg m⁻³, and the three fits predict 20.4, 22.4 and 16.8. So the best help for a fit is a day that breaks the pattern. If you have none, report the bracket and use tests A to E.

### Are fits to real data safer?

<a id="theory-10.3.2-p33"></a>
Slopes of real data can also be uncertain although the fit is good. For 708 samples from Fresno, in California, one data set was fitted with three methods. The slope of ammonium sulfate was 1.61 when the fit ignored the measurement errors, and 0.90 or 0.93 when it used them [[9]](#chow-2015 "Chow et al. (2015) · Table 2 and regression section · Three regression methods for Fresno, 2004–2010."). All three fits explained 98 to 99% of the variation. So a good fit does not confirm its slopes.

<a id="theory-10.3.2-p34"></a>
Components that vary together are common. In the IMPROVE data, the correlation of EC with OC was above 0.85 at 20% of the sites [[8]](#simon-2011 "Simon et al. (2011) · Abstract, and pp. 2938–2940 and 2946 · Correlation of EC and OC, and fixed EC."). The authors kept EC out of the fit, as we did, and left out fits in which any two components correlated above 0.85. This limit guards against wide errors, but not against a noisy component. With the 15% error in OC and a measured correlation of only 0.83, our model still gives average slopes of 1.59 and 1.28 instead of 1.29 and 1.80.

### How do we test a mass budget?

<a id="theory-10.3.2-p35"></a>
The work ends in one of three results: *closed within a limit*, *cause supported* or *open*. When you have a result, go to step 14. The brackets show our day.

1. Correct the flow of every sampler with one reference meter, and give all masses for the same volume of outside air. [24.0 m³, errors of 0.5% are left]
2. Use the same hours for every channel. If a channel missed more than 10% of the filter's hours, our choice, leave out the day. [All ran for 24 h]
3. Choose one channel for each component. Write down $R$, $P$ and their uncertainties. If you can, choose a channel with $P$ = 1. [Three filters, $P$ = 1]
4. Check whether a blank, the mass found on an unused filter, was subtracted from each result. It often was for the analyses and [not for the weighed mass](filter-gravimetry.md#theory-10.12.2-p25), which raises $r$ by [7 to 12 µg](filter-gravimetry.md#theory-10.12.2-p26) in 24 m³. Subtract it on both sides. [Subtracted on both sides]
5. Calculate $m_\text{sum}$ and $r$ with [Equation 10.3.1.2](#theory-10.3.1-eq2). [392 µg and +35 µg]
6. Calculate the random error $\sigma_r$ with [Equation 10.3.1.3](#theory-10.3.1-eq3), and the shared error from the uncertainties of all factors. [12 and 16 µg]
7. Compare the shared error with 2$\sigma_r$. If it is smaller, go on. If it is larger, change the channel or measure the least certain factor, and return to step 3. If you can do neither, compare the shared error with $r$. Go on if the size of $r$ is more than twice this error. Otherwise the result is *open*. Tests A, C and E need no factor, so you can still do them and report their amounts. [16 is below 24, go on. The spectrometer had about 60, so we changed it]
8. Compare $r$ with 2$\sigma_r$. If its size is larger, go to step 9. If it is smaller, the result is *closed within a limit*. The limit is the size of $r$ plus twice both errors together. Do the tests anyway if you expect causes that cancel, as with a damp room and a warm sampler. If they find nothing, the result stays *closed*. [35 is above 24, go on]
9. List the causes, and write down the most that each can supply. A positive $r$ can come from water, a low multiplier or a missing component. A negative $r$ can come from nitrate or organic matter lost from the weighed filter, from vapour on the quartz filter or from a high multiplier. A wrong size cut can give either sign. List both signs, because one cause can hide another. [Water at most 35, multiplier at most 60, ammonium nitrate loss from −92 to 0 µg. For sea salt and the size cut we know no limit]
10. Do tests A, C and D, and then E, which destroys the deposit. Dry twice in test A. If the second drying removes more than twice its uncertainty, leave the water amount open. Even a quiet second drying cannot identify the first loss. [A: 33 ± 7 µg, then 0 ± 7 µg. C: 0 ± 2.5 µg. D: 3 ± 11 µg. E: 0 ± 5 µg of nitrate ion]
11. Subtract from $r$ each established contribution once. Keep a separate balance for the dry weighing. Lost mass and a high multiplier are negative amounts. Calculate the random error of the rest [as above](#theory-10.3.2-p16). [After drying, the residual is 2 ± 12 µg]
12. Decide. Compare each signed amount with the range its proposed cause can supply. If it lies outside by more than twice its uncertainty, report *open* and go to step 14. Ammonium nitrate loss here can contribute [−92, 0] µg. A salt difference of −120 ± 6 µg falls 28 µg below the lower limit, more than twice 6 µg. A difference of −46 ± 6 µg fits the range, but test E alone still cannot say when the salt left. If only the dry balance closes and the drying loss is unresolved, report the cause as *open* and go to step 14. Otherwise compare the rest with twice its random error. If its magnitude is larger, go to step 13. If it is smaller and a contribution to the original residual was established, the result is *cause supported*, for these amounts. [Open. The sulfate can hold 35 µg of water, but the first loss need not all be water]
13. Do test B on at least four days, or about 16 if only half of the sulfate passes. Take the average residual behind the old inlets on these days. Multiply it by the share of the sulfate that passes, new inlets over old. This is what fine mass would leave behind the new inlets. Is the new residual closer to zero than this, by more than twice the uncertainty of the difference? If yes, the result is *cause supported*: “missing mass is coarse”, with any amounts found. If no, it is *open*. [Not needed]
14. Report the weighed mass and its RH, the sum, the residual with both errors, the size cut, the multiplier, the tests with their uncertainties and the result. Name every cause that you did not test, or whose test cannot see the amount it could supply.

<a id="theory-10.3.2-p36"></a>
Here is a report for each way to end.

- *Closed within a limit.* “Behind a PM₂.₅ inlet and at 35% RH, the channels explain 405 of 420 µg. The residual is +15 ± 12 µg, and the factors add a shared error of 16 µg, so up to about 15 + 40 = 55 µg could be missing. The multiplier is 1.8. Causes that cancel were not excluded.”
- *Dry balance closed, cause open.* “Behind a PM₂.₅ inlet and at 40% RH, the filter weighed 427 µg and the dry components 392 µg. The residual is +35 ± 12 µg, and the factors add a shared error of 16 µg. The multiplier is 1.8. Drying removed 33 ± 7 µg, and a second drying 0 ± 7 µg. The other tests found no amount. The dry residual is +2 ± 12 µg. Water fits, but the first loss could include volatile material. With both errors, a second cause of up to about 40 µg is not excluded.”
- *Negative residual, timing open.* The same inlet, humidity, multiplier and shared error, and then: “The filter weighed 347 µg and the dry components 392 µg. The residual is −45 ± 12 µg. After drying, PTFE minus nylon is −36 ± 5 µg of nitrate ion, equivalent to about −46 ± 6 µg of ammonium nitrate. The two dryings removed 0 ± 7 µg and 1 ± 7 µg. With the [assumptions of test E](#theory-10.3.2-p42), the central values put the loss before weighing between about 45 and 46 µg. For example, 45 µg lost before weighing and 1 µg of salt lost during the second drying would fit the rounded masses. With independent tests, $L-D$ is about 45 ± 10 µg. Using unrounded inputs, the estimate minus two standard uncertainties is still about 26 µg. This supports some early loss, but we cannot assign the whole deficit to it. We report the original residual unchanged.”
- *Cause supported, coarse.* The same first three sentences as for +35 µg, and then: “No test found an amount. On four new days, the residual was 36 ± 6 µg behind the old inlets and 4 ± 6 µg behind PM₁ inlets, which passed 0.90 of the sulfate. So the missing mass is coarse. A wrong size cut and an unknown coarse component both fit.”
- *Open after tests.* The same first three sentences, any amount that was found, and then: “We dried the filter and analysed sodium and chloride. This does not explain the residual. The multiplier and the inlets were not tested. The cause is not known.”
- *Open without tests.* “The residual is +35 µg, but the factors of the spectrometer add a shared error of about 60 µg. We cannot say whether mass is missing.”

<a id="theory-10.3.2-p37"></a>
Do not name an open residual. In particular, do not call it organic matter and do not adjust the multiplier or the [collection efficiency](aerosol-mass-spectrometry.md#theory-10.15.3) until the sum is right. A weighed mass that was used to set a factor [cannot confirm it](field-closure.md#theory-10.5.3) any more.

<a id="theory-10.3.2-p38"></a>
For online data, the [ARM aerosol guide](../../guide/data-model/arm-aerosol.md) shows how to load masses from a chemical monitor, and the [EBAS guide](../../guide/data-sources/ebas.md) how to match the reference air volume. The loaders do not correct for a lens or add soot and dust.

### Check your understanding

1. A deposit holds 60 µg of ammonium sulfate and is weighed at 40% RH. The residual is +18 ± 4 µg. The filter is dried below 30% RH and brought back to 40%, and the residual is +17 ± 4 µg. Could water on the sulfate explain it?
2. A spectrometer reports 180 µg of material that can evaporate. Its lens passes 0.80 of what the weighed filter receives. Other channels give 10 µg of elemental carbon and 20 µg of dust on that filter. The dry filter weighs 255 µg. What is the residual without and with the size ratio?
3. A colleague fits the second season with other weights and finds slopes of 1.00 for sulfate and 2.27 for OC. The scatter is the same. Does this show that the sulfate was dry?

<details>
<summary>Show the answers</summary>

1. The size fits: 60 × 0.29 = 17 µg. But drying should have removed it, and the residual hardly changed. So pure ammonium sulfate was not holding the water. Either the cause is something else, or the sulfate is acidic or mixed and did not crystallize.
2. Without it, 255 − (180 + 10 + 20) = 45 µg. With it, 180/0.80 = 225 µg, the sum is 255 µg and the residual is zero. The answer is only as good as the 0.80.
3. No. The bracket is 1.00 + 0.62 × 2.27 = 2.41, the same as for 1.29 and 1.80. Drying one filter can tell.

</details>

### So what portion can the channels explain?

> On our invented day, 65% as read, and 92% once dust is added and the size cut matched. Drying then removed 33 ± 7 µg, leaving a dry residual within its random error. How much of that loss was water remains open. In Pittsburgh it was 83% in summer and 103% in winter, and neither number alone shows what is missing. So do not aim for 100%. Match the size cut, the hours and the air volume. If the shared error is larger than twice the random error, change the channel. If the residual is smaller than that, report a limit. Otherwise make tests on which the possible causes disagree. A good fit over many days is no such test if the components vary together. A prediction that could have failed is better evidence than a percentage near 100.

<a id="theory-10.3.2-p39"></a>
This also answers the question of the whole chapter. A [scale](filter-gravimetry.md) weighs everything on the filter, with its water, and names nothing. A [continuous monitor](continuous-mass-monitors.md) shows when the mass came. [Filter analyses](filter-chemistry.md) and [spectrometers](aerosol-mass-spectrometry.md) give names, but each sees only a part, and some of the mass is assigned by factors. [Single-particle spectra](single-particle-mass-spectra.md#theory-10.16-p1) show which compounds share a particle. [Mass classifiers](particle-mass-classifiers.md) and the [glow of soot](incandescence.md#theory-10.18-p1) weigh one particle or its core. Each can support a mass budget. None can close it alone. Water complicates the weighing. What would we see if we [followed the size of a particle as humidity changed](hygroscopic-growth.md#theory-10.19-p1) instead? Return to the [Part III reading routes](../parts/part-ii/index.md) or the [Part III index](../parts/part-ii/subject-index.md).

## Sources

<a id="robinson-2005"></a>
[1] A. L. Robinson, S. L. Rees, A. Khlystov, C. O. Stanier and S. N. Pandis (2005). *Mass balance closure and the Federal Reference Method for PM2.5 in Pittsburgh*. Slides, American Association for Aerosol Research specialty conference, Atlanta. [Slides](https://netl.doe.gov/sites/default/files/event-proceedings/2005/AAAR%20International%20Specialty%20Conference/robinson-frm-mass-balance-aaar-ss-talk.pdf). Read in full. The later journal article was not available to us. Return to [the summer](#theory-10.3-p1) or [the winter](#theory-10.3-p2).

<a id="poulain-2020"></a>
[2] L. Poulain and colleagues (2020). *Multi-year ACSM measurements at the central European research station Melpitz (Germany) – Part 1: Instrument robustness, quality assurance, and impact of upper size cutoff diameter*. Atmospheric Measurement Techniques 13, 4973–4994. [DOI 10.5194/amt-13-4973-2020](https://doi.org/10.5194/amt-13-4973-2020). Read in part: abstract and pp. 4976–4988. Return to [the two slopes](#theory-10.3.1-p14).

<a id="zhang-2017"></a>
[3] Y. Zhang and colleagues (2017). *Field characterization of the PM2.5 Aerosol Chemical Speciation Monitor: insights into the composition, sources, and processes of fine particles in eastern China*. Atmospheric Chemistry and Physics 17, 14501–14517. [DOI 10.5194/acp-17-14501-2017](https://doi.org/10.5194/acp-17-14501-2017). Read in part: abstract and pp. 14505–14508. Return to [the two lenses](#theory-10.3.1-p15).

<a id="hand-2024"></a>
[4] J. L. Hand and colleagues (2024). *Spatial and seasonal variability of remote and urban speciated fine particulate matter in the United States*. Journal of Geophysical Research: Atmospheres 129 (23). [DOI 10.1029/2024JD042579](https://doi.org/10.1029/2024JD042579). Read in part: pp. 5–8. Return to [the two networks](#theory-10.3.1-p16).

<a id="white-2016"></a>
[5] W. H. White (2016). *Increased variation of humidity in the weighing laboratory*. IMPROVE Data Advisory da0035. [Advisory](https://vista.cira.colostate.edu/improve/Data/QA_QC/Advisory/da0035/da0035_IncreasedRH.pdf). Read in full. Return to [the move of the scales](#theory-10.3.2-p4).

<a id="liu-2014"></a>
[6] Chun-Nan Liu and colleagues (2014). *Sampling and conditioning artifacts of PM2.5 in filter-based samplers*. Atmospheric Environment 85, 48–53. [DOI 10.1016/j.atmosenv.2013.11.075](https://doi.org/10.1016/j.atmosenv.2013.11.075). Read in part: abstract and pp. 50–52. Return to [the evaporated ions](#theory-10.3.2-p20).

<a id="sciare-2005"></a>
[7] J. Sciare and colleagues (2005). *Aerosol mass closure and reconstruction of the light scattering coefficient over the Eastern Mediterranean Sea during the MINOS campaign*. Atmospheric Chemistry and Physics 5, 2253–2265. [DOI 10.5194/acp-5-2253-2005](https://doi.org/10.5194/acp-5-2253-2005). Read in part: pp. 2255–2260. Return to [the change on 12 August](#theory-10.3.2-p21).

<a id="simon-2011"></a>
[8] H. Simon and colleagues (2011). *Determining the spatial and seasonal variability in OM/OC ratios across the US using multiple regression*. Atmospheric Chemistry and Physics 11, 2933–2949. [DOI 10.5194/acp-11-2933-2011](https://doi.org/10.5194/acp-11-2933-2011). Read in part: abstract and pp. 2936–2943 and 2946. Return to [the meaning of a slope](#theory-10.3.2-p23) or [correlated components](#theory-10.3.2-p34).

<a id="chow-2015"></a>
[9] Judith C. Chow and colleagues (2015). *Mass reconstruction methods for PM2.5: a review*. Air Quality, Atmosphere & Health 8, 243–263. [DOI 10.1007/s11869-015-0338-3](https://doi.org/10.1007/s11869-015-0338-3). Read in part: the regression section and Table 2. Return to [the three methods](#theory-10.3.2-p33).
