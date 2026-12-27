---
theorySection: true
theorySymbols:
  b: local-incoming-aerosol@theory-13.3.1-p17
  s: local-share-of-near-air@theory-13.3.1-p4
  M: local-organic-aerosol-mass@theory-13.3.1-p4
  G: local-carbon-monoxide@theory-13.3.1-p4
  R: local-excess-ratio@theory-13.3.1-p7
  δ: local-net-change@theory-13.3.1-p16
  f: local-surviving-tracer-fraction@theory-13.3.1-p18
  g: local-organic-mass-gained-per-tracer@theory-13.3.2-p2
  l: local-organic-mass-lost-per-tracer@theory-13.3.2-p2
  A: local-ambient-absorber@theory-13.3.2-p5
  F: local-condensed-fraction@theory-13.3.2-p4
  C: local-effective-saturation-concentration@theory-13.3.2-p4
  N: local-number-per-excess-co@theory-13.3.2-p14
  d: local-mass-mean-diameter@theory-13.3.2-p14
description: Predict how much organic aerosol dilution alone would leave in aging smoke, then see what a net change per carbon monoxide can and cannot tell you.
---

# 13.3 Smoke aging and secondary material

<a id="theory-13.3"></a>
<a id="theory-13.3-fig1"></a>
![In this sketch, smoke leaves a wildfire as a narrow, dark plume and fades as it widens downwind. Two dashed circles of equal size mark equal samples of air. The one near the fire holds many particles and the one downwind holds two. Downwind, some particles wear a dark coat that vapor is adding to, while others stay bare.](../../images/smoke-aging/toc.svg)

<a id="theory-13.3-p1"></a>
Does a falling concentration mean that smoke is losing organic particle mass? On 26 August 2018 an aircraft crossed the plume of the South Sugarloaf Fire. Near the source, organic particle mass peaked at 1700 µg per standard cubic meter of air, a volume measured at a fixed reference temperature and pressure. At 150 km the aircraft measured 270, about a sixth as much [[1]](#garofalo "Garofalo et al. (2019) · p. 1240 (PDF 4), §3.1 · Maximum organic aerosol of 1700 µg per standard cubic meter near the source and 270 at 150 km. Older smoke affected the background to the north."). Outside air mixed into the plume along the way. Even that air carried older smoke on one side of the plume. How much of the drop could mixing explain?

## Knowledge graph

<a id="theory-13.3-fig2"></a>
<img src="../../images/smoke-aging/graph.svg" width="324" alt="In this invented example, both boxes use the same dry-air reference volume. Each square stands for 2 µg/m³ of organic aerosol and each diamond for 20 ppb of carbon monoxide (CO). Filled marks are smoke and hollow marks are background air. Near the fire the box holds 20 filled squares and 20 filled diamonds. Later it holds 6 and 5. Both boxes hold the same 2 hollow squares and 5 hollow diamonds. Organic aerosol concentration falls from 44 to 16 micrograms per cubic meter, while mixing alone would give 14. Subtract the hollow marks from both boxes. Compare excess mass per excess CO. Assume both samples started with the same smoke mass per CO and that CO is conserved. Dilution alone leaves 5 squares for 5 diamonds, the same one to one as near the fire, so there is no net change. The 5 filled squares plus 2 hollow squares give 14 micrograms per cubic meter in total. The later box has 6 filled squares for 5 filled diamonds, a 20% higher ratio, which disappears if the sixth filled square was really background. No net change can hide two histories. In one, nothing is exchanged. In the other, 2 squares evaporate and 2 new ones form. Both end with 5 squares for 5 diamonds. Mass is also not particle count. Five particles merge into two while keeping the same 5 squares. Thinner smoke alone cannot show lost mass. To infer a net gain from the higher ratio, we need matching emissions, known backgrounds, conserved CO and a common dry-air reference volume." />

<a id="theory-13.3-p2"></a>
Start with the two boxes of invented smoke. Each holds the same volume of dry air at the same reference temperature and pressure. Filled squares are organic mass from the smoke and filled diamonds are carbon monoxide (CO) from the same smoke. Hollow marks came with the background air. Near the fire there is one filled square for each filled diamond. Later there are six squares for five diamonds. The smoke is more dilute, yet there is more organic mass for the same amount of CO above background. For this comparison, start with smoke of the same composition at the fire. Subtract the background from both boxes and assume that only mixing changes how much CO from the fire remains in each box.

Now imagine a different outcome. Cover the sixth square. Five for five means no *net* change, and the two histories below it both end there. In one, nothing was exchanged. In the other, two squares evaporated and two new ones formed. Even a net gain can hide evaporation if still more vapor condenses. At the bottom of the map, five particles merge into two without losing any mass.

<a id="theory-13.3-p3"></a>
§13.3.1 finds the net change. §13.3.2 asks what the net change hides.

<a id="theory-13.3.1"></a>
## 13.3.1 Dilution-normalized observations

### What would mixing alone leave?

<a id="theory-13.3.1-p1"></a>
[The last section](plume-rise.md#theory-13.2.2-p29) asked how much of a fall in concentration dilution alone can explain. We can answer that with a second substance from the same fire, one that mixes with the air but hardly reacts on the way. Such a substance is a *tracer*. Carbon monoxide [lasts one to three months](air-mass-histories.md#theory-7.4.3-p3), so it often works over a few hours. We also need the same mixture of emissions at both crossings and a reliable estimate of the background.

<a id="theory-13.3.1-p2"></a>
Here are two crossings of one invented plume. *Organic aerosol* (OA) is the organic part of the particle mass, counted here for dry particles smaller than about 1 µm. We compare equal volumes of dry air at the same reference temperature and pressure. CO is in parts per billion (ppb) by mole.

| | Near | Far | Background |
| --- | ---: | ---: | ---: |
| Organic aerosol (µg/m³) | 44 | 16 | 4 |
| CO (ppb) | 500 | 200 | 100 |

**Recover the map’s 14 µg/m³.** How much comes from each kind of air?

<a id="theory-13.3.1-p3"></a>
Let CO tell you the mixing. Above background it falls from 400 to 100 ppb, to one quarter. So the far air is one part near air and three parts background air. The one part brings a quarter of 44, or 11 µg/m³. The background air brings its own aerosol, three quarters of 4, or 3. Dilution alone would leave **14 µg/m³**. An answer of 11 leaves out the particles in the added air.

The far crossing reads 16. The concentration fell by 64%, and still there are 2 µg/m³ *more* than dilution would leave.

<a id="theory-13.3.1-p4"></a>
Write $M$ for the OA concentration, $G$ for the CO mole fraction in dry air, and $s$ for the share of the far air that came from the near crossing. If CO is conserved and the background is the same all along the way,

<a id="theory-13.3.1-eq1"></a>
[Equation 13.3.1.1](#theory-13.3.1-eq1) · Organic aerosol after mixing alone

$$
\begin{aligned}
s&=\frac{G_\text{far}-G_\text{bg}}{G_\text{near}-G_\text{bg}} ,\\
M_\text{mix}&=sM_\text{near}+(1-s)M_\text{bg} .
\end{aligned}
$$

### One number for each crossing

<a id="theory-13.3.1-p5"></a>
What lies above the background is called the *excess*. The near crossing has 40 µg/m³ of excess OA for 400 ppb of excess CO, and the far one has 12 for 100. Mixing with background air shrinks both by the same factor, so their ratio stays put unless something else happens to the OA or the CO.

<a id="theory-13.3.1-p7"></a>
Call this *excess ratio* $R$. Field papers write it ΔOA/ΔCO, where Δ means plume minus background,

<a id="theory-13.3.1-eq2"></a>
[Equation 13.3.1.2](#theory-13.3.1-eq2) · Excess organic mass per excess CO

$$
R=\frac{M-M_\text{bg}}{G-G_\text{bg}} .
$$

<a id="theory-13.3.1-p8"></a>
It rises from 0.10 to 0.12 µg/m³ per ppb, a **net gain of 20% per CO**. Relative to the 10 µg/m³ of excess that dilution would leave, the extra 2 is the same 20% ([proof](#theory-13.3.1-eq4)). Skip the backgrounds and you get the wrong sign. Total OA over total CO *falls* by 9%, from 44/500 to 16/200, because the thinner smoke is mostly background air.

<a id="theory-13.3.1-fig1"></a>
<img src="../../images/smoke-aging/charts.svg" width="532" alt="Two stacked panels of an invented example, not measurements. Both plot organic aerosol above background, in micrograms per cubic meter, against carbon monoxide above background, in parts per billion. In the upper panel a straight dilution line runs from the origin, which is background air, to the near crossing at 400 parts per billion and 40 micrograms per cubic meter. The far crossing, at 100 and 12, lies just above the line. The lower panel enlarges the region around it. At 100 parts per billion dilution alone gives 10. Subtract the background for the whole far sample from its assumed total of 16. A background of 4 leaves 12, a net gain of 2. A background of 6 leaves 10, on the line, with no net change. A background of 8 leaves 8, a net loss of 2. The near background stays at 4 in all three cases." />

**Figure 13.3.1.1.** The invented example. Top, mixing with background air moves smoke down the line toward the origin. The far crossing has much less OA than the near one, yet it lies above the line. Bottom, the boxed region enlarged. The three symbols are the same far reading, 16 µg/m³, after subtracting 4, 6 or 8 µg/m³ as the background of the whole far sample. The near background stays at 4.

### What could reverse the answer?

<a id="theory-13.3.1-p9"></a>
**The background.** How much OA would the whole far sample contain without the fire? Keep the near background at 4 µg/m³, but try subtracting 6 µg/m³ at the far crossing. The excess is then 10, exactly on the line, and the gain is gone. At 8 it becomes a loss of 20%. A shift of 2 µg/m³ is only 5% of the excess near the fire. Far away it can erase the entire gain.

If 6 µg/m³ describes [only the air that joined along the way](#theory-13.3.1-p17), the answer changes. The near air still contributes a quarter of 44, or 11. The incoming air contributes three quarters of 6, or 4.5. Together they give 15.5 µg/m³, leaving a gain of 0.5.

<a id="theory-13.3.1-p10"></a>
**The tracer.** Return to 4 µg/m³ at both crossings. As a sensitivity test, let CO change independently of mixing. Suppose one sixth of the smoke’s CO was lost on the way, so the 100 ppb we find is what remains of 120. What is the net change in OA? Dilution alone would have left 0.10 × 120 = 12 µg/m³ of excess, and 12 is what we found. The whole 20% came from the missing CO.

<a id="theory-13.3.1-p11"></a>
**The air.** CO in ppb travels with the air as it expands, but mass per cubic meter does not. If the aircraft crosses the near plume at 900 hPa and 295 K and the far one at 700 hPa and 280 K, each kilogram of air fills more space at the far crossing. At these dry air pressures, the far air has only (700/280)/(900/295) ≈ 82% of the near air’s density. Compare ambient volumes and the 20% gain looks like a 2% loss. Convert every OA value, background included, to [one standard volume](../thermodynamics/air-composition.md#theory-1.1.3-p11) first.

<a id="theory-13.3.1-p12"></a>
**The smoke itself.** A plane that outruns the wind finds older smoke that left the fire earlier, when [other fuel or another phase of burning](fire-emissions.md#theory-13.1.1-p1) may have set the ratio. At South Sugarloaf the crew came back to the same place near the source five hours later. The ratio there was 28% lower [[1]](#garofalo "Garofalo et al. (2019) · p. 1240 and p. 1242 (PDF 4 and 6) · A repeat near the source five hours later, with OA/CO 28% lower and refractory black carbon per CO 61% higher."). That change is larger than our 20%, with no difference in distance.

<a id="theory-13.3.1-p13"></a>
**A faint signal.** The test loses precision as the smoke thins. At 100 ppb of excess CO, an error of 1 µg/m³ in the far OA is 10% of what dilution leaves. At 10 ppb it is all of it. Use the ratio only when both CO excesses are clearly positive. At zero excess CO it is undefined. If the far excess exceeds the near one, $s$ is greater than one. Mixing the near air with background air cannot do that.

### Can we tell the sign?

<a id="theory-13.3.1-p33"></a>
The invented readings give a gain of 2 µg/m³. Suppose the standard uncertainties are 5% for OA and 2% for CO. Give the background shared by both crossings uncertainties of 1 µg/m³ for OA and 10 ppb for CO. [Combining these errors](#theory-13.3.1-p19) gives a standard uncertainty of about 1.5 µg/m³ in the gain. Two standard deviations either way span roughly −1 to +5 µg/m³. Under those assumptions, even the sign is unresolved.

<details class="theory-proof">
<summary>Show full derivation · The dilution line and its reversals</summary>

<a id="theory-13.3.1-p15"></a>
Mix a share $s$ of near air with a share $1-s$ of background air, counted in moles of dry air. OA per reference volume and CO as a mole fraction both add in proportion to those shares,

<a id="theory-13.3.1-eq3" tabindex="-1"></a>
[Equation 13.3.1.3](#theory-13.3.1-eq3) · Mixing by moles of dry air

$$
\begin{aligned}
G_\text{far}&=sG_\text{near}+(1-s)G_\text{bg} ,\\
M_\text{mix}&=sM_\text{near}+(1-s)M_\text{bg} .
\end{aligned}
$$

Solve the first line of [Equation 13.3.1.3](#theory-13.3.1-eq3) for $s$ to recover [Equation 13.3.1.1](#theory-13.3.1-eq1). Only the total amount of background air matters, whether it joins at once or bit by bit. The numbers give $s=100/400$ and $M_\text{mix}=11+3=14$ µg/m³.

<a id="theory-13.3.1-p16"></a>
Write $\Delta M$ and $\Delta G$ for the excesses over background at each crossing. Let $\delta$ be the net change, the far OA minus the mixing value. Subtract the second line from $M_\text{far}$, replace $s$ by the ratio of the CO excesses, and use the definition in [Equation 13.3.1.2](#theory-13.3.1-eq2),

<a id="theory-13.3.1-eq4" tabindex="-1"></a>
[Equation 13.3.1.4](#theory-13.3.1-eq4) · Net change and the excess ratio

$$
\begin{aligned}
\delta&=\Delta M_\text{far}-s\,\Delta M_\text{near}\\
&=\Delta G_\text{far}(R_\text{far}-R_\text{near}) .
\end{aligned}
$$

Here $\delta=12-10=100\times0.02=2$ µg/m³. The excess left by dilution is $(G_\text{far}-G_\text{bg})R_\text{near}=10$. Divide by it and $\delta/10=R_\text{far}/R_\text{near}-1=0.20$. This $\delta$ is what remains at the far crossing. Material added early has itself been diluted since, so $\delta$ is not the amount formed on the way.

<a id="theory-13.3.1-p17" tabindex="-1"></a>
*Which air changed?* Call the OA concentration in the incoming air $b$. The background in the whole far sample is then $sM_\text{bg,near}+(1-s)b$, or one quarter of 4 plus three quarters of $b$. With $b=6$ this gives 1 + 4.5 = 5.5 µg/m³. To make the whole background 6, the incoming air must carry $(6-1)\times4/3$, about 6.67 µg/m³. At $b=8$ the mixed background is 7. Subtract 7 from 16 and only 9 remain, a loss of 1 relative to the expected 10.

<a id="theory-13.3.1-p18"></a>
*A tracer that is lost.* Let a fraction $f$ of the diluted CO excess survive. Keep $s$ for the apparent fraction calculated from CO in Equation 13.3.1.1. The true fraction of near air is $s/f$, so this model requires $0<s\le f$. With the same background everywhere,

<a id="theory-13.3.1-eq5" tabindex="-1"></a>
[Equation 13.3.1.5](#theory-13.3.1-eq5) · Net change when some CO is lost

$$
\delta=\Delta M_\text{far}-\frac{s}{f}\,\Delta M_\text{near} .
$$

It is zero at $f=R_\text{near}/R_\text{far}$, here 5/6. Below that the apparent gain hides a loss. If CO forms on the way, $f>1$ and the true gain is larger than it looks. If the incoming air also carries a different OA background, use the true share $s/f$ for the near air and its complement $1-s/f$ for the incoming air.

<a id="theory-13.3.1-p19" tabindex="-1"></a>
*How precise is the gain?* Suppose each OA reading has a standard uncertainty of 5% and each CO reading 2%. Give the common OA and CO backgrounds standard uncertainties of 1 µg/m³ and 10 ppb. Treat the six inputs as independent. To first order the far and near OA readings contribute 0.80 and 0.55 µg/m³ to the uncertainty in $\delta$. The CO readings contribute 0.40 and 0.25 after multiplication by the near ratio and, for the near reading, by $s$. Each shared background contributes 0.75 because its effect at the two crossings partly cancels, leaving the factor $1-s$. Adding the six squared contributions gives 2.29 (µg/m³)². The square root is about 1.5 µg/m³. Nearly half the variance comes from the two backgrounds. If older smoke makes both background estimates err high together, their effects partly cancel. Subtracting too much OA lowers the inferred gain, while subtracting too much CO raises it. With roughly normal errors, a two-standard-deviation interval around the gain of 2 includes zero.

</details>

<a id="theory-13.3.1-p20"></a>
To isolate one source of uncertainty, hold the readings fixed and vary only the background you subtract from the whole far sample. The code compares the far excess with the excess that dilution leaves. Each line gives the far background, the far excess and the net change, all in µg/m³, and then the change in percent.

```python
near = 44 - 4  # µg/m³
bg_near = 100  # CO, ppb
bg_far = 100
co_near = 500 - bg_near
co_far = 200 - bg_far
if not 0 < co_far <= co_near:
    raise ValueError("Check CO")
if near <= 0:
    raise ValueError("Check OA")
s = co_far / co_near
line = near * s

# Whole far sample
for bg in (4, 6, 8):
    far = 16 - bg
    net = far - line
    pct = 100 * net / line
    print(bg, far, round(net, 2),
          f"{pct:+.0f}%")
```

```text
4 12 2.0 +20%
6 10 0.0 +0%
8 8 -2.0 -20%
```

<a id="theory-13.3.1-p34"></a>
If only the incoming air carries 6 µg/m³, replace the middle value in `(4, 6, 8)` with `4 * s + (1 - s) * 6`. One quarter of 4 plus three quarters of 6 gives 5.5 for the whole sample. The middle line now shows a gain of 5%.

<a id="theory-13.3.1-p21"></a>
Restore the original example. What happens to the first line if only the far sample has a CO background of 80 ppb? Set `bg_far = 80` and leave `bg_near` alone. The share is now 120/400. Dilution leaves 12 µg/m³ above background and the gain vanishes. Change both backgrounds to 80 instead, as in the shared-background equation, and the share is 120/420. The gain is then about 0.57 µg/m³.

### Does organic mass per CO rise as smoke ages?

<a id="theory-13.3.1-p22"></a>
In the summer of 2013 the Biomass Burning Observation Project (BBOP) flew through wildfire plumes in the Pacific Northwest. Hodshire and others used five flights with seven sets of crossings, from about 15 minutes to 2–4 hours downwind, all by day. They treated CO as inert and took the background from nearby air with the lowest 10% of CO at similar altitudes on each flight [[2]](#hodshire "Hodshire et al. (2021) · pp. 6841–6842 and 6848 (PDF 3–4 and 10) · Five flights, seven pseudo-Lagrangian transect sets, sampled ages, the background from the lowest 10% of CO, and CO treated as inert.").

The table pools the edges and cores of these plumes. Do older samples tend to rank higher or lower for each quantity? Spearman’s rank correlation runs from −1 for perfectly reversed ranks to +1 for matching ranks. A value near zero can hide changes that go first one way and then the other.

| Quantity | Correlation with age |
| --- | ---: |
| Excess OA per excess CO | +0.03 |
| Oxygen-to-carbon ratio of the excess OA | +0.56 |
| Excess count per excess CO, 40–262 nm | −0.27 |
| Mean diameter, 40–262 nm | +0.53 |

<a id="theory-13.3.1-p23"></a>
Excess organic mass per excess CO shows little consistent tendency to rise or fall with age. Meanwhile the organic matter tends to grow richer in oxygen, mean particle size tends to rise and the count per excess CO shows a weak tendency to fall [[2]](#hodshire "Hodshire et al. (2021) · p. 6845 (PDF 7), Fig. 2 · Spearman coefficients with physical age, pooled over flights and over the edge and core of the plumes."). The correlations tell us about direction and consistency. They do not give the size of a change, and +0.03 does not prove that nothing changed.

<a id="theory-13.3.1-p24"></a>
How reliable is that comparison? The age is distance divided by mean wind, from a fire position estimated by satellite. The mass spectrometer is assumed to catch the same fraction of the particles at every age. A falling collection efficiency could hide a rising ratio. The first crossings also miss roughly the first 15 minutes [[2]](#hodshire "Hodshire et al. (2021) · pp. 6841–6844 and 6848 (PDF 3–6 and 10) · Age from distance and mean wind, constant collection efficiency and what a decline with age would imply, and first samples about 15 minutes after emission."). We could not verify the air volume used for OA. If the volumes were ambient, changes in air density could affect the ranks.

<a id="theory-13.3.1-p35"></a>
Think back to the weak association between mass per CO and age (+0.03). Could new material replace what evaporated without moving the ratio?

<a id="theory-13.3.2"></a>
## 13.3.2 Evaporation, oxidation and cloud processing

### The same total with different material

<a id="theory-13.3.2-p1"></a>
Cover the sixth square on the map again. Dilution leaves 10 µg/m³ of excess OA. If nothing else happens, subtracting the background gives 10. If 4 µg/m³ of the original material evaporates and 4 µg/m³ of new material condenses, you also get 10 above background, and 40% of that excess is new. What the fire emitted as particles is *primary*. If that material evaporates and returns unchanged, it is still primary. Vapors that react in the air can make new compounds that condense as *secondary* organic aerosol.

<a id="theory-13.3.2-p2"></a>
Return to matched emissions, known backgrounds, conserved CO and a common dry-air volume basis. If mixing with smoke changes the background particles, that change also enters the balance. Let $g$ be the OA gained and $l$ the OA lost between the crossings, each per unit of excess CO. The excess ratio sees only their difference,

<a id="theory-13.3.2-eq1"></a>
[Equation 13.3.2.1](#theory-13.3.2-eq1) · A net change

$$
R_\text{far}-R_\text{near}=g-l .
$$

<a id="theory-13.3.2-p3"></a>
One equation cannot fix two unknowns. Uncover the square. Our gain of 0.02 µg/m³ per ppb fits 0.02 gained and nothing lost, or 0.06 gained and 0.04 lost. Nor does it give a [chemical yield](../chemistry/oxidation-precursors.md#theory-2.4.2), the product formed per amount of vapor reacted, because neither crossing tells us how much vapor reacted.

### Dilution can drive evaporation

<a id="theory-13.3.2-p4"></a>
Why should anything evaporate? Mixing thins the vapors as well as the particles, and [each compound settles into a new balance](../thermodynamics/organic-partitioning.md#theory-4.3-p1) between them. Take one trace compound from the smoke, with *effective saturation concentration* $C^*$ in µg/m³, a measure of how readily it evaporates. At equilibrium the fraction in the particles is [[3]](#sp "Seinfeld & Pandis (2016) · p. 590 (PDF 618), Eqs. 14.42–14.43 · Fraction of a compound in the particle phase for absorptive partitioning at equilibrium."),

<a id="theory-13.3.2-eq2"></a>
[Equation 13.3.2.2](#theory-13.3.2-eq2) · Fraction in the particles

$$
F=\frac{A}{A+C^*} .
$$

<a id="theory-13.3.2-p5"></a>
For mixing we put both samples on a common volume basis. For partitioning we need the air as it is. Here $A$ is the *total* concentration of absorbing organic matter at the local temperature and pressure, background included. [Section 4.3](../thermodynamics/organic-partitioning.md#theory-4.3.2-eq2) calls this quantity $M$. The compound dissolves in all of it and cannot tell which part came from the fire.

<a id="theory-13.3.2-p33"></a>
Suppose that all the OA absorbs, that the air is at the reference temperature and pressure, and that $C^*=16$ µg/m³ at both crossings. Near the fire $F=44/60$, or 73%. Far away $F=16/32$, or 50%. Using the excesses, 40 and 12, would give 71% and 43% by leaving out the background absorber.

<a id="theory-13.3.2-p34"></a>
Assume this trace compound comes only from the fire and survives in gas and particles together. Follow 100 of its molecules. Near the fire 73 were in the particles, and far away 50 still are. Per CO, about a third of its particle mass has evaporated, even as excess OA per excess CO *rose* by 20%.

<a id="theory-13.3.2-p6"></a>
This is one compound at equilibrium. Smoke holds many, and evaporation takes time. Expansion alone lowers $A$ and favors evaporation. Cooling lowers $C^*$ and favors condensation.

<a id="theory-13.3.2-p7"></a>
To split gain from loss we need a third measurement. In WE-CAN, the 2018 campaign that sampled South Sugarloaf, Palm and others also followed the loss of phenolic vapors, which react quickly in sunlight. They compared each crossing with the densest crossing of that fire. At similar dilution, they fitted the change in OA per CO against the loss of phenolic vapors. They read the deficit at zero vapor loss as evaporation and the rise with vapor loss as new particle material. For dilution factors of 6 to 13 they inferred that 70 ± 9 µg/m³ per ppm of CO had evaporated and 75 ± 16 had formed, or 0.070 and 0.075 per ppb (±1 standard deviation, standard volume) [[4]](#palm "Palm et al. (2020) · p. 29471 (PDF 3), Fig. 1B and text · Regression across many transects diluted 6–13-fold beyond the densest one. The intercept is read as evaporation and the rise with phenolic loss as formation."). The two nearly cancel. The fit pools many plumes. Neither term is a flux measured in one parcel.

<a id="theory-13.3.2-p31"></a>
Could the same compounds simply move between vapor and particles? In a different campaign, FIREX-AQ, OA per CO rose over the first three hours. The older smoke was cooler. Using measured volatility, Pagonis and others found that redistribution between vapor and particles as smoke cooled and diluted could explain much of the rise [[5]](#pagonis "Pagonis et al. (2023) · pp. E–F (PDF 5–6), Fig. 5B · An equilibrium model with measured volatility accounts for most of the campaign trend in OA/CO."). BBOP measured no volatility, so there the balance remains the authors’ interpretation [[2]](#hodshire "Hodshire et al. (2021) · p. 6848 (PDF 10) · No volatility measurements. Evaporation balanced by condensation is an interpretation.").

### What does a rising oxygen-to-carbon ratio tell us?

<a id="theory-13.3.2-p8"></a>
At the Williams Flats Fire on 3 August 2019, two measurements moved in opposite directions. On one pass, the reported organic mass per CO fell by about a third between roughly 0.8 and 6.8 hours of age. Over the same crossings the oxygen-to-carbon ratio rose [[6]](#june "June et al. (2022) · Supplement Figs. S11 and S12 (PDF 15–16), 3 August, pass P1 · We read the first and last points as 0.47 and 0.32 µg/m³ per ppb, a drop of about 32%. The rounded fit across all crossings gives a larger drop, about 40%.").

<a id="theory-13.3.2-p9"></a>
Could the mixture gain oxygen relative to carbon even if it lost mass? Adding oxygen can make a molecule less volatile. But oxidation can also split molecules apart. Small fragments can escape as vapor even as the material left behind becomes more oxygenated [[3]](#sp "Seinfeld & Pandis (2016) · p. 604 (PDF 632), §14.5.2.1 · Functionalization lowers volatility. Fragmentation breaks carbon–carbon bonds and generally reduces the ability to form organic aerosol."). Or no oxygen is added at all. If the volatile, oxygen-poor compounds evaporate first, what stays behind is richer in oxygen [[7]](#assessment "Alvarado et al. (2022) · p. 173 (PDF 182) · Oxidation markers can rise through chemistry or through preferential loss of volatile, less oxidized compounds."). So the oxygen-to-carbon ratio describes the mixture, and mass per CO describes the amount.

<a id="theory-13.3.2-p10"></a>
Does that fall establish a loss? Only if the ratios use a common dry-air volume basis or we can rule out enough expansion to explain the drop. We could not verify the volume basis. The last point is about 68% of the first. If the volumes were ambient and dry air density also fell to 68% of its starting value, the ratio on a common basis would be unchanged. This is a sensitivity test, not a reconstruction of the flight.

<a id="theory-13.3.2-p35"></a>
Even with a common volume basis, did the smoke change on the way? The aircraft moved two to four times faster than the wind, so the older smoke had left the fire earlier. The authors chose the crossings that best followed the same smoke, but a change at the fire remains possible [[6]](#june "June et al. (2022) · pp. 12806 and 12814 (PDF 4 and 12) · Transects of pass P1 limited to the most Lagrangian ones, aircraft speed relative to the wind, and the cautious attribution to evaporation.").

### Fewer particles, same mass

<a id="theory-13.3.2-p13"></a>
If mass per CO barely changes, why might the count fall? At the bottom of the [map](#theory-13.3-fig2) five particles merge into two. The five units of mass are all still there. This is *coagulation*, and [it lowers number while conserving mass](coagulation-statistics.md#theory-5.2.4-p2).

<a id="theory-13.3.2-p14"></a>
Use the same reference volume of dry air, subtract both backgrounds and assume conserved CO. Let $N_\text{CO}$ be the excess number of smoke particles over all sizes per unit of excess CO (particles per cm³ per ppb), and $d$ the diameter of a sphere with their mean mass. At fixed density and fixed total mass of those particles per excess CO, $N_\text{CO} d^3$ stays constant, so half as many particles means a diameter [26% larger](#theory-13.3.2-eq3).

<a id="theory-13.3.2-p32"></a>
On a different day at Williams Flats, 7 August, organic mass per CO showed no significant trend while the fitted number per CO over 50–2000 nm fell by about half. The median diameter grew by 20 nm per hour [[6]](#june "June et al. (2022) · pp. 12808, 12814 and 12816 (PDF 6, 12 and 14) and Supplement Figs. S10 and S11 (PDF 14–15), 7 August, pass P2 · We read the number ratio as about 32 falling to 16 per cm³ per ppb. The fit to OA/CO is not significant. Median diameter growth is reported on p. 12816. Their model attributes most of the growth to coagulation.").

<a id="theory-13.3.2-p15"></a>
The fitted median diameter and the diameter of a particle of mean mass answer different questions. A halving of that fitted count alone cannot establish the 26% prediction. Organic mass is only part of the particle mass.

<a id="theory-13.3.2-p36"></a>
In BBOP the count tended to fall as mean diameter rose. The authors favor coagulation. But they counted only particles from 40 to 262 nm. A particle that grows past 262 nm leaves the count without leaving the air [[2]](#hodshire "Hodshire et al. (2021) · pp. 6842 and 6848 (PDF 4 and 10) · Number and mean diameter in the 40–262 nm window, larger particles outside it, and coagulation as the likely main cause of growth.").

<details class="theory-proof">
<summary>Show full derivation · Exchange, evaporation and merging per CO</summary>

<a id="theory-13.3.2-p16"></a>
*Equal net, different exchange.* Set the far excess ratio equal to the near one, 0.10 µg/m³ per ppb. By [Equation 13.3.2.1](#theory-13.3.2-eq1), $g=l$. With $g=l=0$ all of the far excess is original. With 0.04 lost and 0.04 formed, 0.06 of the original remains, or 60%. This assumes that only original material is lost. If some of the new material evaporates again, more than 0.04 must form to leave the same 40% new.

<a id="theory-13.3.2-p17"></a>
*One compound per CO.* The compound is conserved in gas and particles together, comes only from the smoke, and is too scarce to change $A$. Its total per excess CO is then constant. Its particle part per CO is that constant times $F$ from [Equation 13.3.2.2](#theory-13.3.2-eq2). Between the crossings it changes by $(16/32)/(44/60)=0.68$, a loss of 32%. In the limit $A\gg C^*$ nearly all of the compound stays in the particles and dilution hardly matters. For $A\ll C^*$ the condensed part per CO falls in proportion to $A$.

<a id="theory-13.3.2-p18"></a>
*Merging.* When two particles merge, their masses add. Summed over every size, the mass is unchanged at each collision. The mean mass per particle is the mass per CO divided by $N_\text{CO}$, and for spheres of one density it is proportional to $d^3$,

<a id="theory-13.3.2-eq3" tabindex="-1"></a>
[Equation 13.3.2.3](#theory-13.3.2-eq3) · Diameter when number falls at constant mass

$$
\begin{aligned}
N_{\text{CO,near}}\,d_\text{near}^{\,3}&=N_{\text{CO,far}}\,d_\text{far}^{\,3} ,\\
\frac{d_\text{far}}{d_\text{near}}&=\left(\frac{N_{\text{CO,near}}}{N_{\text{CO,far}}}\right)^{1/3} .
\end{aligned}
$$

For $N_{\text{CO,near}}/N_{\text{CO,far}}=2$ this is $2^{1/3}=1.26$. This diameter represents the mean mass over all sizes. It generally differs from the arithmetic mean of the diameters. The mean diameter in a fixed size window can change by another amount, because particles enter and leave the window.

</details>

### After a cloud

<a id="theory-13.3.2-p19"></a>
Growing past an instrument’s limit leaves the particle in the air. What could take it out altogether? In a cloud, water droplets can form around smoke particles. If those drops [evaporate](../clouds/cloud-processing-wet-deposition.md#theory-6.4.2-p1), [the particles come back](air-mass-histories.md#theory-7.4.3-p2). They may even bring material that [formed in the drops](../chemistry/aqueous-chemistry.md#theory-2.5.3). If the drops rain out, the particles go with them while CO, which hardly dissolves, stays in the air. Then the excess ratio falls, and dilution cannot explain it.

<a id="theory-13.3.2-p20"></a>
Che and others looked for this in smoke from southern Africa over the southeast Atlantic. It was already about 40 hours old when first sampled, a very different setting from our young wildfire plumes. They linked 23 pairs of upwind and downwind samples. Without cloud on the path, OA per total CO stayed about the same or rose. With cloud, some cases lost up to 70% [[8]](#che "Che et al. (2022) · pp. 2–3, Fig. 1, and p. 7 · Change in OA/CO between linked samples with and without cloud, the age at the first sample, the 23 linked cases, and the one removed for precipitation."). The authors attribute the loss to wet removal, with a possible contribution from warming. They set aside one case with rain on its path. In the remaining cases, wet removal was an interpretation of the loss. The aircraft did not measure how much organic matter rain carried away.

<a id="theory-13.3.2-p21"></a>
Read that number with §13.3.1 in mind. Their published formula uses *total* CO, and the main text describes no background subtraction. In our example the same shortcut turned a gain of 20% into a fall of 9%. Cloud contact was also inferred from satellite data and calculated air paths, and some cloudy cases lost little [[8]](#che "Che et al. (2022) · p. 3, Fig. 1, and p. 7, Eq. 1 · Ratio formed with total CO, cloud contact assigned from satellite liquid water along trajectories. That some low-water cases lie near zero is our reading of Fig. 1."). So this is evidence that cloudy paths can go with lower OA per CO. It does not tell us how much of the drop to blame on rain, and it says nothing about how much organic matter formed in the drops.

### Back to the first plume

<a id="theory-13.3.2-p22"></a>
Did the South Sugarloaf smoke lose organic particle mass between 1700 and 270? Those two concentrations cannot say. Garofalo and colleagues also measured CO and estimated the backgrounds. They summed the excess of each substance across the plume before dividing. That gives more weight to parts of the plume with more excess CO. The resulting ratios scattered widely but showed no clear trend with age. The authors attributed the fall in concentration to dilution. Across 12 fires they found no common trend in the ratio between half an hour and as much as eight hours of age [[1]](#garofalo "Garofalo et al. (2019) · abstract, p. 1237 (PDF 1), pp. 1240–1241 (PDF 4–5), Fig. 3 · Background-corrected ratios integrated across each plume, including South Sugarloaf. The plotted points scatter widely."). So smoke can thin many times over without a clear loss per CO. How much evaporated and how much formed in this plume stays open.

> Ask three questions in order. How much would mixing alone leave? Is the difference larger than the doubt about background, tracer and smoke? What else must you measure before you name a process? A falling concentration alone answers none of them.

<a id="theory-13.3.2-p23"></a>
Particula’s study of the [Williams Flats smoke](../../studies/literature/williams-flats-smoke/index.md) carries this further. It compares excess ratios, particle sizes and heated samples from flights on two successive days with model fits.

<a id="theory-13.3.2-p24"></a>
We have counted what the smoke holds. Someone standing under it notices something else, a dim sun and hills that fade from view. Particles that have merged or gained a coat need not dim sunlight as they did before, even at the same mass per CO. And if less sunlight reaches the ground, could the smoke [weaken the very mixing that dilutes it](smoke-visibility.md#theory-13.4.2)?

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="garofalo"></a>
[1] L. A. Garofalo, M. A. Pothier, E. J. T. Levin and others (2019). Emission and evolution of submicron organic aerosol in smoke from wildfires in the western United States. *ACS Earth and Space Chemistry* 3, 1237–1247. [doi:10.1021/acsearthspacechem.9b00125](https://doi.org/10.1021/acsearthspacechem.9b00125). [Open copy](https://par.nsf.gov/servlets/purl/10136085). Pp. 1237, 1240–1242 and 1244. Return to [the opening](#theory-13.3-p1), [the repeat near the source](#theory-13.3.1-p12) or [the first plume again](#theory-13.3.2-p22).

<a id="hodshire"></a>
[2] A. L. Hodshire, E. Ramnarine, A. Akherati and others (2021). Dilution impacts on smoke aging: evidence in Biomass Burning Observation Project (BBOP) data. *Atmospheric Chemistry and Physics* 21, 6839–6855. [doi:10.5194/acp-21-6839-2021](https://doi.org/10.5194/acp-21-6839-2021), CC BY 4.0. Pp. 6841–6844; p. 6845, Fig. 2; p. 6848. We found no statement of the air volume used for the ratios. Return to [the flights](#theory-13.3.1-p22), [the trends](#theory-13.3.1-p23), [the assumptions](#theory-13.3.1-p24), [the missing volatility](#theory-13.3.2-p31) or [the size window](#theory-13.3.2-p36).

<a id="sp"></a>
[3] J. H. Seinfeld and S. N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. Wiley, ISBN 9781118947401. P. 590, Eqs. 14.42–14.43; p. 604, §14.5.2.1. Return to [the fraction in the particles](#theory-13.3.2-p4) or [the two paths of oxidation](#theory-13.3.2-p9).

<a id="palm"></a>
[4] B. B. Palm, Q. Peng, C. D. Fredrickson and others (2020). Quantification of organic aerosol and brown carbon evolution in fresh wildfire plumes. *Proceedings of the National Academy of Sciences* 117, 29469–29477. [doi:10.1073/pnas.2012218117](https://doi.org/10.1073/pnas.2012218117). [Open copy](https://par.nsf.gov/servlets/purl/10218540). P. 29471, Fig. 1B. Return to [gain and loss](#theory-13.3.2-p7).

<a id="pagonis"></a>
[5] D. Pagonis, V. Selimovic, P. Campuzano-Jost and others (2023). Impact of biomass burning organic aerosol volatility on smoke concentrations downwind of fires. *Environmental Science & Technology* 57, 17011–17021. [doi:10.1021/acs.est.3c05017](https://doi.org/10.1021/acs.est.3c05017). [Open copy](https://par.nsf.gov/servlets/purl/10484209), with pages lettered A–K. Pp. E–F, Fig. 5B. Return to [the other explanation](#theory-13.3.2-p31).

<a id="june"></a>
[6] N. A. June, A. L. Hodshire, E. B. Wiggins and others (2022). Aerosol size distribution changes in FIREX-AQ biomass burning plumes: the impact of plume concentration on coagulation and OA condensation/evaporation. *Atmospheric Chemistry and Physics* 22, 12803–12825. [doi:10.5194/acp-22-12803-2022](https://doi.org/10.5194/acp-22-12803-2022). Pp. 12806, 12808 (50–2000 nm fit), 12814 and 12816. [Supplement](https://acp.copernicus.org/articles/22/12803/2022/acp-22-12803-2022-supplement.pdf), Figs. S10–S12. Return to [the falling ratio](#theory-13.3.2-p8), [its limits](#theory-13.3.2-p35) or [the falling number](#theory-13.3.2-p32).

<a id="assessment"></a>
[7] M. J. Alvarado, K. C. Barsanti, S. H. Chung, D. A. Jaffe and C. T. Moore (2022). Smoke chemistry. In D. L. Peterson, S. M. McCaffrey and T. Patel-Weynand, eds., *Wildland Fire Smoke in the United States: A Scientific Assessment*. Springer. [doi:10.1007/978-3-030-87045-4](https://doi.org/10.1007/978-3-030-87045-4). Chapter 6, p. 173. Return to [what oxygen content can show](#theory-13.3.2-p9).

<a id="che"></a>
[8] H. Che, M. Segal-Rozenhaimer, L. Zhang and others (2022). Cloud processing and weeklong ageing affect biomass burning aerosol properties over the south-eastern Atlantic. *Communications Earth & Environment* 3, 182. [doi:10.1038/s43247-022-00517-3](https://doi.org/10.1038/s43247-022-00517-3). Pp. 2–3, Fig. 1; p. 7, Eq. 1. Return to [smoke that met cloud](#theory-13.3.2-p20) or [the limits](#theory-13.3.2-p21).
