---
theorySection: true
theorySymbols:
  p: local-penetration@theory-18.4.1-p2
  w: local-inlet-mass-share@theory-18.4.1-p4
  i: local-size-class@theory-18.4.1-p4
  c: local-dust-concentration@theory-18.4.1-p13
  Q: local-dry-gas-flow@theory-18.4.1-p13
  n: local-inlet-count-rate@theory-18.4.1-p17
  m: local-grain-mass@theory-18.4.1-p17
  q: local-second-device-penetration@theory-18.4.1-p18
  R: local-released-dust@theory-18.4.2-p5
  E: local-stack-mass-rate@theory-18.4.2-p5
  L: local-uncaptured-dust@theory-18.4.2-p5
  S: local-collector-storage-gain@theory-18.4.2-p5
  H: local-withdrawn-catch@theory-18.4.2-p5
  X: local-exported-catch@theory-18.4.2-p30
  A: local-emptying-loss@theory-18.4.2-p30
  h: local-hood-capture@theory-18.4.2-p6
  b: local-dust-bypass@theory-18.4.2-p6
  u: local-emptying-loss-share@theory-18.4.2-p6
description: Follow 100 units of dust through a hood, a collector and its emptying to see how a device that catches 94.5% can sit in a system that loses 29.6%, and which measurements would reveal it.
---

# 18.4 Industrial collectors and emissions accounting

<a id="theory-18.4"></a>
<a id="theory-18.4-fig1"></a>
![Twelve equal dust dots become airborne above limestone. Six miss the hood and escape into the surrounding air. The filter catches all six that enter, leaving none in the stack.](../../images/industrial-collectors-and-emissions-accounting/toc.svg)

<a id="theory-18.4-p1"></a>
Twelve equal dots of dust rise from a heap of limestone. Six miss the *hood*, the inlet that draws dusty air into the duct. The other six reach the filter, which catches every one. The *stack*, the pipe that vents the cleaned gas, carries no dust. The filter is perfect, yet half the dust [is still in the air](mining-and-mineral-processing.md#theory-18.3.2-p20). **Why can high collector efficiency coexist with substantial escape?**

<a id="theory-18.4-p2"></a>
When a maker says that a collector catches some percentage, ask two things. *Percent of what dust?* The number covers only what entered the device, and dust can miss the hood, go around the device or get loose when the catch is emptied. *Counted or weighed?* One large grain can outweigh a thousand small ones, so a device can catch nearly all the mass while half the grains pass. We will follow one invented example in which a device catches 94.5% of the mass reaching it while 29.6% of all the dust released escapes.

<a id="theory-18.4-p3"></a>
Here *escape* means dust that ends up in any air, whether it leaves by the stack or enters the room. Dust in the room has not necessarily gone outdoors.

## Knowledge graph

<a id="theory-18.4-fig2"></a>
<img src="../../images/industrial-collectors-and-emissions-accounting/graph.svg" width="360" alt="A map titled “Catches 94.5%. Loses 29.6%.” contrasts two percentages from one invented example. A device catches 94.5% of the dust mass reaching it. Only 70.4% of all dust released is exported. Bars on a shared scale show that 76% of the release reaches the device. A broken link says the first percentage does not tell you the second. The lower bar is divided into exported dust, a thin strip lost at emptying, stack dust and dust that missed the hood. A tick splits the stack dust into what slipped through the device, on the left, and what went around it, on the right. Below, unit squares sort the losses, and a minus sign on each arrow shows that both are taken from the release. To the room: 20% missed the hood and 1.4% was lost at emptying, 21.4% together, which a stack test misses. Up the stack: 4% went around the device and 4.1% slipped through, 8.1% together, and a stack test sees only the sum. Above, the size mix helps set the device figure. Bars give the large grains’ fraction of each incoming mixture. Beside them are the percentages caught, 50.5% by count, 94.5% by mass and 58.2% by mass in stage 2, a second device. A dashed arrow shows that stage 2 receives only the dust that slipped through the first device, with no bypass. A dust cake on some fabric filters can trap fines but adds flow resistance. A dashed arrow from the cake to the room says that if airflow falls, the hood may miss more.">

<a id="theory-18.4-p4"></a>
Start with the two large numbers. Their bars share one scale, and the upper one stops short because only 76% of the released dust reaches the device. So 94.5% is a share of that shorter bar. The 70.4% is a share of everything released. It is the *exported* dust, which leaves in a closed container. The other 29.6% escapes. The red link is broken because the first number alone cannot give the second.

<a id="theory-18.4-p5"></a>
Now look down. The two lower boxes divide that 29.6% between the room and the stack. In the lower bar, the thin hatched strip is the emptying loss. The tick cuts the blue stack dust in two, with what slipped through the device on its left and what went around on its right. A stack test sees only the sum.

<a id="theory-18.4-p6"></a>
The boxes above can change the device’s own number. One is the mix of sizes it receives. Each purple bar shows how much of the incoming dust is large grains, almost none by count, beside the percentage caught. *Stage 2* is a second device fed only by what slipped through the first. The other box is the *cake*, the layer of dust on some fabric filters. It resists the flow, and if the airflow falls the hood may miss more, as the dashed line on the left warns. The cake is not in the numbers here. We begin with the size mix.

<a id="theory-18.4.1"></a>
## 18.4.1 Gas cleaning and collection stages

### Count the grains, then weigh them

<a id="theory-18.4.1-p1"></a>
Send two sizes of solid sphere into a device, all of one density. Each second brings to its inlet, on average, 1,000 small grains and 10 large ones with ten times the diameter. A large grain then has $10^3=1{,}000$ times the mass of a small one. Take the mass of one small grain as the unit. The small grains bring 1,000 units each second and the large ones bring 10,000.

<a id="theory-18.4.1-p2"></a>
The fraction of the entering dust that leaves in the cleaned gas is the *penetration*, $p$. What stays behind, $1-p$, is the *efficiency* [[1]](#flagan "Flagan & Seinfeld (1988) · printed pp. 393–394, PDF pp. 406–407, Eqs. 7.1–7.6 · Efficiency at one size, overall by number and overall by mass, then penetration."). Suppose that half of the small grains and 1% of the large ones pass.

| Each second, on average | Small | Large | Total | Caught |
| --- | ---: | ---: | ---: | ---: |
| Grains in | 1,000 | 10 | 1,010 | |
| Grains out | 500 | 0.1 | 500.1 | **50.5%** |
| Mass in | 1,000 | 10,000 | 11,000 | |
| Mass out | 500 | 100 | 600 | **94.5%** |

<a id="theory-18.4.1-p3"></a>
The 0.1 is an average, one large grain every ten seconds. Both percentages are correct, and they describe the same device over the same interval. The count is ruled by the small grains and the mass by the large ones.

<a id="theory-18.4.1-p4"></a>
The rule behind the table is a weighted average. Let $p_i$ be the penetration of size $i$, and $w_i$ the share of the *entering* mass carried by that size. The penetration by mass is then

<a id="theory-18.4.1-eq1"></a>
[Equation 18.4.1.1](#theory-18.4.1-eq1)

$$
p_\text{mass}=\sum_i w_i\,p_i.
$$

<a id="theory-18.4.1-p5"></a>
Here the small grains carry 1/11 of the mass and the large ones 10/11, so $p_\text{mass}=(0.50+0.10)/11$, or about 5.45%. The weights belong to the dust and the $p_i$ to the device. Changing either can change the overall percentage.

### Put a second device behind the first

<a id="theory-18.4.1-p6"></a>
If one device passes 5.45% of the mass, will two in a row pass 5.45% of 5.45%, or 0.30%? Follow the grains instead. Assume that each keeps its size on the way and that the second device passes the same half and 1%. Of the 1,000 units of small grains, 500 leave the first device and 250 leave the second. Of the 10,000 units of large grains, 100 leave the first and 1 leaves the second. So 251 of 11,000 units get through, or **2.28%**. That is almost eight times the guess.

<a id="theory-18.4.1-p7"></a>
The second device is no worse than the first. It received different dust. The first device removed most of the large grains, so the small ones went from 1/11 of the mass to 5/6. On that finer mixture the same device catches only 58.2% of the mass. Penetrations multiply at each size. Overall values multiply reliably only if the second one is rated on the mixture that actually reaches it.

<a id="theory-18.4.1-p8"></a>
The guess can also be too high. It multiplies two ratings that were both taken on the *original* dust. If the second device is good at the sizes the first one misses, the pair passes less than that. The derivation works out one such case.

<details class="theory-proof">
<summary>Show full derivation · From grains to overall percentages, for one device and two</summary>

<a id="theory-18.4.1-p17"></a>
Let $n_i$ be the number of grains of size $i$ entering per second and $m_i$ the mass of one. Grains leave at the rate $n_ip_i$ and carry mass at the rate $n_im_ip_i$. Add over the sizes and divide by what entered.

<a id="theory-18.4.1-eq2" tabindex="-1"></a>
[Equation 18.4.1.2](#theory-18.4.1-eq2) · One device, counted and weighed

$$
\begin{aligned}
p_\text{number}&=\frac{\sum_i n_ip_i}{\sum_i n_i}=\frac{500.1}{1{,}010},\\[5pt]
w_i&=\frac{n_im_i}{\sum_i n_im_i},\\[5pt]
p_\text{mass}&=\frac{\sum_i n_im_ip_i}{\sum_i n_im_i}=\sum_i w_ip_i.
\end{aligned}
$$

<a id="theory-18.4.1-p18"></a>
Both are averages of the same $p_i$, so both lie between 0.01 and 0.50. They agree if every size has the same penetration, or if only one size is present. Now let the second device have penetration $q_i$. Of the mass that entered the first, a share $w_ip_i$ of size $i$ reaches the second, and $w_ip_iq_i$ leaves it.

<a id="theory-18.4.1-eq3" tabindex="-1"></a>
[Equation 18.4.1.3](#theory-18.4.1-eq3) · Two devices in a row

$$
\begin{aligned}
p_\text{pair}&=\sum_i w_ip_iq_i\\
&=\left(\sum_i w_ip_i\right)\frac{\sum_i w_ip_iq_i}{\sum_i w_ip_i}.
\end{aligned}
$$

<a id="theory-18.4.1-p19"></a>
If nothing passes the first device, the pair passes nothing and the last fraction is undefined. Otherwise it is the second device’s penetration for the dust it really receives. With $q_i=p_i$ it is $251/600=0.418$, so the device catches 58.2%, and the pair passes $0.0545\times0.418=0.0228$. Now reverse the preference of the second device, so that it passes 1% of the small grains and half of the large ones. Each size passes one device at 50% and the other at 1%, so the pair passes 0.50% of each size. Rated on the original mixture, the second device would pass 5,010 of 11,000 mass units. Multiplying that by the first device’s 600/11,000 gives 2.48%, about five times too much. Rated on the 600 units it really receives, it passes 55, and $(600/11{,}000)\times(55/600)$ is the correct 0.50%.

**Check two limits.** If either device passes every size equally, the product of overall values is exact. If either catches everything, nothing leaves the pair.

</details>

### How does a grain leave the gas?

<a id="theory-18.4.1-p9"></a>
Why should two sizes fare so differently? A grain is caught only if something carries it out of the gas and onto a surface that holds it. Collectors do this in different ways.

- <a id="theory-18.4.1-p20"></a>**Electrical.** An electrostatic precipitator charges the grains, and an electric field [makes them drift](../properties/electrical-mobility.md#theory-3.6-p1) to a plate. The layer on the plate is then knocked loose by *rapping*, or it is washed off with water [[2]](#esp "EPA, Electrostatic Precipitators · Description, paragraphs 1–3 · Charging, attraction to plates, and dry or wet removal."). A grain that drifts too slowly leaves with the gas.
- <a id="theory-18.4.1-p21"></a>**Fabric.** Dusty gas is pushed through cloth bags. On some fabrics much of the work is done by the dust already on them, the *cake*, which acts as a bed for the next grains to strike [[1]](#flagan "Flagan & Seinfeld (1988) · printed pp. 433 and 452–453, PDF pp. 446 and 465–466 · The accumulated layer does the collecting, so fabric efficiency must be found by experiment."). So a formula for a clean fibrous mat should not be applied to a loaded bag.
- <a id="theory-18.4.1-p22"></a>**Wet.** A scrubber brings the gas into contact with a liquid, often as drops. Large grains hit a drop because they cannot turn with the air, and very small ones wander into it, [as they do in rain](../clouds/cloud-processing-wet-deposition.md#theory-6.4.3-p3). In between, a grain can follow the air around a drop and never touch it. Only dust carried by drops that are separated from the gas leaves with the collected liquid [[3]](#scrubber "EPA, Wet Scrubber for Particulate Matter · Description, paragraph 1 · Particles are removed from the gas by transferring them to a liquid."). Dust inside an escaping drop has escaped, and the water is not part of the catch.

<a id="theory-18.4.1-p10"></a>
So penetration depends on size, and it need not fall steadily as grains get larger. Our 50% and 1% are invented and belong to none of these machines.

### Match the dust to the gas that carries it

<a id="theory-18.4.1-p11"></a>
In a duct we can rarely weigh all the dust, so we sample a concentration. Is the drop in concentration across the device its efficiency?

<a id="theory-18.4.1-p12"></a>
Take an invented device that removes 90% of the dust. Then let *clean* air leak in behind it and double the outlet flow. The remaining dust is spread through twice the gas, its concentration is 5% of the inlet value, and the device seems to remove 95%. Nothing more was caught.

<a id="theory-18.4.1-p13"></a>
The cure is the product [from the stack test](mining-and-mineral-processing.md#theory-18.3.1-p5). At each *sampling port*, the place where a probe goes in, multiply the dust concentration $c$ by the gas flow $Q$. Put both on one *dry standard* basis, which counts the volume the gas would fill without its water vapor at one agreed temperature and pressure. The ratio of the two dust rates is the penetration between the ports,

<a id="theory-18.4.1-eq4"></a>
[Equation 18.4.1.4](#theory-18.4.1-eq4)

$$
p_\text{ports}=\frac{c_\text{out}\,Q_\text{out}}{c_\text{in}\,Q_\text{in}}.
$$

<a id="theory-18.4.1-p14"></a>
With the added clean air, $0.05\times2=0.10$, and the 90% returns. Concentrations alone are enough only when the two dry flows match. If the flows vary, average the product $cQ$ at each port over the same interval. Some dust must enter, or the ratio is undefined.

<a id="theory-18.4.1-p23"></a>
The ports are not the device. Their ratio stands for the device’s own $p_\text{mass}$ of [Equation 18.4.1.1](#theory-18.4.1-eq1) only if no dusty gas goes around the device between them, no other dust gets in, and no dust caught before the test comes loose during it. The samples must also represent the operation, including any cleaning. Otherwise it is an *apparent* penetration.

<a id="theory-18.4.1-p15"></a>
Do the two flows match in practice? In July 1980 a contractor sampled both sides of a fabric filter serving a gypsum plant in Richmond, California. In the first pair of runs, the shorter outlet test fell within the inlet test. Comparing them assumes the operation was steady enough for both samples to represent it [[4]](#goldbond "EPA (1980), EMB 80-GYP-5 · PDF p. 13, printed p. 7, Table 5 · Inlet test 2, 09:13–10:57, and outlet test 1, 09:26–10:44. Efficiency is marked as based on concentration.").

In this table a *grain* is a unit of mass, 1/7,000 of a pound.

| First pair of runs | Inlet | Outlet |
| --- | ---: | ---: |
| Dust (grains per dry standard ft³) | 21.19546 | 0.00914 |
| Dry standard flow (ft³ min⁻¹) | 1,414 | 1,522 |
| Dust rate (lb h⁻¹) | 256.86 | 0.12 |

<a id="theory-18.4.1-p16"></a>
These are the reported values. The outlet flow was 7.6% larger than the inlet flow, and the table does not say why. The report works out 99.96% from the concentrations. Multiplying each concentration by its flow, we get 99.95%. The correction multiplies the penetration between the ports by 1.076, from 0.0431% to 0.0464%.

<details class="theory-proof">
<summary>Show full derivation · The gypsum dust rates from the printed columns</summary>

<a id="theory-18.4.1-p24"></a>
Use the concentration and flow rows, with 60 minutes in an hour and 7,000 grains in a pound. Do not round until the end.

<a id="theory-18.4.1-eq5" tabindex="-1"></a>
[Equation 18.4.1.5](#theory-18.4.1-eq5) · From grains per minute to pounds per hour

$$
\begin{aligned}
c_\text{in}Q_\text{in}&=21.19546\times1{,}414\times\frac{60}{7{,}000}\\
&=256.889\ \text{lb h}^{-1},\\[5pt]
c_\text{out}Q_\text{out}&=0.00914\times1{,}522\times\frac{60}{7{,}000}\\
&=0.11924\ \text{lb h}^{-1},\\[5pt]
\frac{c_\text{out}Q_\text{out}}{c_\text{in}Q_\text{in}}&=0.0464\%.
\end{aligned}
$$

<a id="theory-18.4.1-p25"></a>
The efficiency is 99.9536%. The concentrations alone give a penetration of $0.00914/21.19546=0.0431\%$, and the ratio of the two penetrations is the flow ratio, $1{,}522/1{,}414=1.076$. The report prints rates of 256.86 and 0.12. Both differences fit within the rounding of the printed concentrations and flows, and 0.12 has too few digits to recover the 7.6%.

</details>

<a id="theory-18.4.1-p26"></a>
The ratio of dust rates at two ports tells us only about the dust that arrived at the inlet duct. For dust that never got there, we must step outside the device.

<a id="theory-18.4.2"></a>
## 18.4.2 Leakage, re-entrainment and loading

### Follow 100 units of dust

<a id="theory-18.4.2-p1"></a>
Put our device into a complete system and release dry dust over one interval, in the same mixture as before. Take 1% of the released mass as one unit. The whole release is now 100 units. Large grains again bring 10/11 of the mass. From here on the balance follows mass only, because emptying can break up clumps and change a count of grains.

<a id="theory-18.4.2-p2"></a>
Assume no change in storage over the interval and no recapture of escaped dust. All four fractions below are invented. The first two apply equally to both sizes, so the device receives the same mixture as before.

1. The hood captures 80%. It **misses 20 units**, which stay in the room.
2. Of the 80 captured, 5% go *around* the device through a gap and rejoin the stack. This *bypass* is **4 units**, and 76 reach the device.
3. The device passes 5.45% of those 76. So **4.1 units** go through it to the stack, and 71.9 are caught.
4. The catch is emptied, and 2% of what is withdrawn escapes into the room. That is **1.4 units**. The other **70.4 are exported**, carried away in a closed container.

<a id="theory-18.4.2-p3"></a>
The stack discharges 4 and 4.1 units, or 8.1. The room receives 20 and 1.4, or 21.4. The total escape is **29.6 units out of 100**. Each number is rounded on its own, so the parts can miss a sum by 0.1. With more digits, $8.145+21.437\approx29.58$. Most of the loss happened before the dust reached the device, which still catches 94.5% of what it receives.

<a id="theory-18.4.2-p4"></a>
It is tempting to add the percentages instead, as 20 + 5 + 5.45 + 2 = 32.45. That is wrong, because each is a share of a different amount. Turn every share into a mass before adding, or multiply what is *kept* at each step, $0.80\times0.95\times0.9455\times0.98\approx0.704$. The rest, 0.296, escapes.

### Write the balance once

<a id="theory-18.4.2-p5"></a>
Section 18.3 gave us [a balance for the airborne dust](mining-and-mineral-processing.md#theory-18.3.2-p2), and we can reuse its letters. Every term is a dry mass rate averaged over one stated interval. Dust is released at rate $R$. Some leaves by the stack at $E$, and some misses the hood at $L$. The rest goes into the collector. There it is withdrawn at $H$ from the *hopper*, the bin under the collector, or it stays. $S$ is the rate at which the mass held inside grows, on the bags and in the hopper together. It is negative when the store shrinks.

<a id="theory-18.4.2-p30"></a>
Now follow the catch out of the hopper. In Section 18.3 some of $H$ could go back into the powder. Here none does. Assume that nothing stays in the chute or spills onto the floor. A part $X$ is exported, and a part $A$ becomes airborne during emptying. The dust in $A$ is not a new release. It was counted in $R$ when it first became airborne, perhaps in an earlier interval.

<a id="theory-18.4.2-eq1"></a>
[Equation 18.4.2.1](#theory-18.4.2-eq1)

$$
\begin{aligned}
R&=H+E+L+S,\\
H&=X+A.
\end{aligned}
$$

<a id="theory-18.4.2-p7"></a>
The total escape is $E+L+A$. To rebuild the release $R$, it matters where the catch is weighed. Divide each dry mass by the same interval to get a rate. Weighing at the hopper mouth gives $H$, which already includes $A$. Weighing the container that leaves gives only $X$, so there you must add $A$.

<details class="theory-proof">
<summary>Show full derivation · From four fractions to the total escape</summary>

<a id="theory-18.4.2-p6"></a>
Let the hood capture a fraction $h$ of the released dust. Let a fraction $b$ of that captured dust bypass the device, and let the device pass a fraction $p$ of the mass that reaches it. Here $p$ is the device’s own $p_\text{mass}$ from [Equation 18.4.1.1](#theory-18.4.1-eq1), not a ratio between ports. A fraction $u$ of the *withdrawn* dust becomes airborne. Suppose that $h$ and $b$ are the same for both sizes, that nothing returns to the hood, and that the stored mass does not change, so $S=0$.

<a id="theory-18.4.2-eq2" tabindex="-1"></a>
[Equation 18.4.2.2](#theory-18.4.2-eq2) · One share at a time

$$
\begin{aligned}
L&=(1-h)R,\\
E&=h\,[\,b+(1-b)p\,]\,R,\\
H&=h(1-b)(1-p)R,\\
A&=uH,\qquad X=(1-u)H.
\end{aligned}
$$

<a id="theory-18.4.2-p8"></a>
The first three lines add to $R$ for any fractions, because $b+(1-b)p+(1-b)(1-p)=1$. Everything not exported has escaped.

<a id="theory-18.4.2-eq3" tabindex="-1"></a>
[Equation 18.4.2.3](#theory-18.4.2-eq3) · Escape is what was not kept

$$
\begin{aligned}
\frac{E+L+A}{R}&=1-\frac{X}{R}\\
&=1-h(1-b)(1-p)(1-u).
\end{aligned}
$$

<a id="theory-18.4.2-p9"></a>
With $h=0.80$, $b=0.05$, $p=0.05455$ and $u=0.02$ this gives $1-0.7042=0.2958$. **Check three limits.** With $h=0$ or $b=1$ everything escapes. With $h=1$ and $b=p=u=0$ nothing does. With $h=0.5$ and $b=p=u=0$ we recover the opening picture, where half escapes.

<a id="theory-18.4.2-p33"></a>
**What if the hood prefers one size?** Then $p$ is no longer the value for the released mixture. Let the hood capture 95% of the small grains and 70% of the large ones. It captures 72.3% of the mass, but the dust reaching the device is finer, and the same device now catches 93.1% instead of 94.5%. Following each size gives a total escape of 37.3%. Putting $h=0.723$ and the old $p$ into the formula gives 36.4%, which is too low. Work out $p$ for the mixture that arrives, or follow the sizes separately as the program below does.

</details>

### Run it

<a id="theory-18.4.2-p10"></a>
The program tracks mass by original grain size. The 1,000 and 10 are now grains *released* each second, not grains entering the device. The hood and the gap treat both sizes alike, so the proportions at the device do not change. Grains are counted only there. The program works in small-grain masses per second, checks the balance and prints each share of the release.

```python
import numpy as np

number_rate = np.array([1000.0, 10.0])  # small and large grains per second
grain_mass = np.array([1.0, 1000.0])  # in small-grain masses
penetration = np.array([0.50, 0.01])  # fraction passing the device
hood_capture, bypass, emptying_loss = 0.80, 0.05, 0.02

released = number_rate * grain_mass
captured = hood_capture * released
device_inlet = (1 - bypass) * captured
passed = penetration * device_inlet
withdrawn = device_inlet - passed  # no change in stored mass

paths = {
    "Missed the hood": released - captured,
    "Around the device": bypass * captured,
    "Through the device": passed,
    "Airborne at emptying": emptying_loss * withdrawn,
    "Exported": (1 - emptying_loss) * withdrawn,
}
assert np.allclose(sum(paths.values()), released)

for name, mass_rate in paths.items():
    print(f"{name:21s}{mass_rate.sum() / released.sum():7.2%}")
escaped = released - paths["Exported"]
print(f"{'Total escape':21s}{escaped.sum() / released.sum():7.2%}")

if device_inlet.sum() == 0:
    print("No dust reached the device, so its efficiency is undefined.")
else:
    inlet_count = device_inlet / grain_mass
    count_caught = 1 - (penetration @ inlet_count) / inlet_count.sum()
    mass_caught = 1 - passed.sum() / device_inlet.sum()
    print(f"Device catches {count_caught:.1%} by count, {mass_caught:.1%} by mass")
if passed.sum() > 0:
    second_caught = 1 - (penetration @ passed) / passed.sum()
    print(f"An identical second device catches {second_caught:.1%} by mass")
```

```text
Missed the hood       20.00%
Around the device      4.00%
Through the device     4.15%
Airborne at emptying   1.44%
Exported              70.42%
Total escape          29.58%
Device catches 50.5% by count, 94.5% by mass
An identical second device catches 58.2% by mass
```

<a id="theory-18.4.2-p11"></a>
**Try it.** Give this system a perfect device by setting both penetrations to zero, and predict the escape before you run it. The device now keeps the 4.15% of the release that used to pass, but 2% of that gets loose at emptying. The escape falls from 29.58% only to 25.52%. The dust that missed the hood or went around the device does not notice the improvement. The program skips the second device, because nothing reaches it.

### A better hood and a dirtier stack

<a id="theory-18.4.2-p12"></a>
Put the original 50% and 1% back. Now improve the hood and hold every other fraction fixed. In the figure, read upward at 80% to find our example, and then move right.

<a id="theory-18.4.2-fig1"></a>
<img src="../../images/industrial-collectors-and-emissions-accounting/paths.svg" width="360" alt="Line plot for a hypothetical example. As hood capture rises from 0 to 100% of released particle mass, total escape falls in a straight solid line from 100% to 12.0%, while the share leaving through the stack rises in a dashed line from 0 to 10.2%. At the marked 80% baseline, total escape is 29.6% and the stack share is 8.1%.">

**Figure 18.4.2.1.** Calculated for the invented example, as percentages of the released mass. The solid line is the total escape, which includes the stack share shown by the dashed line. Open circles mark the 80% example. The release and its size mix stay fixed, and so do the 5% bypass, the two penetrations, the 2% emptying loss and the stored mass.

<a id="theory-18.4.2-p13"></a>
With a hood that misses nothing, the stack share rises from 8.1% to 10.2% while the total escape falls from 29.6% to 12.0%. Someone watching only the stack would report that things got worse. We met the same reversal when [an enclosure was closed](mining-and-mineral-processing.md#theory-18.3.2-p13). A real change of airflow could also alter the bypass, the penetration or the release, so these lines are not a forecast for a plant.

### Around the device or through it?

<a id="theory-18.4.2-p14"></a>
Leaks like our bypass are real. After tests at another gypsum plant, in Fort Dodge, Iowa, staff found the clamps on two filter bags loose enough for some gas to pass through untreated [[5]](#usg "EPA (1981), EMB-80-GYP-6 · PDF p. 42, printed p. 34 · Findings when plant staff inspected the baghouse after the tests."). The report does not say how much. Could a stack test have told them?

<a id="theory-18.4.2-p15"></a>
Not by itself. Return to the original example, with its 80% hood and 5% gap. Now suppose there were no gap, and the device passed 52.5% of the small grains and 5.95% of the large ones. It would catch only 89.8% of the mass reaching it, not 94.5%. Yet the stack and the catch would match our example *even size by size*. With the same emptying loss, the total mass exported would also match. One history calls for a new seal and the other for a look at the filter, and these readings cannot say which.

<a id="theory-18.4.2-p16"></a>
One more sample can, if the bypass has its own duct. Measure dust and gas flow just after the device, *before* the bypass rejoins. In our example, 4.1 units pass there and 8.1 pass in the stack. With no gap the two agree at 8.1. A tracer gas can tell us the [share of air that goes around the filter](../clouds/particle-capture-filtration.md#theory-6.7.3-p6). If 5% of the *gas* goes around, 5% of the *dust* goes with it only when both branches carry the same dust concentration. A leak at a loose clamp may mix with the cleaned gas inside the housing, leaving nowhere to sample between them. At Fort Dodge an inspection found it.

<details class="theory-proof">
<summary>Show full derivation · Two histories with the same readings</summary>

<a id="theory-18.4.2-p17"></a>
At size $i$, the share of captured dust that reaches the stack combines the bypass $b$ with what passes the device. Ask which penetration $p_i^\ast$ would give the same share with no bypass.

<a id="theory-18.4.2-eq4" tabindex="-1"></a>
[Equation 18.4.2.4](#theory-18.4.2-eq4) · Bypass hidden inside a penetration

$$
p_i^\ast=b+(1-b)p_i=1-(1-b)(1-p_i).
$$

<a id="theory-18.4.2-p18"></a>
For the small grains $0.05+0.95\times0.50=0.525$, and for the large ones $0.05+0.95\times0.01=0.0595$. The caught share, $1-p_i^\ast=(1-b)(1-p_i)$, agrees too, so the hopper cannot tell the cases apart. Neither can the export if the emptying loss is the same. Weighted by mass, $p^\ast=0.05+0.95\times0.0545=0.102$, so the device with no gap catches 89.8%.

<a id="theory-18.4.2-p34"></a>
The result does set a limit. Of the *captured* dust of size $i$, a fraction $p_i^\ast$ reaches the stack. Since $p_i^\ast\ge b$, the bypass can be no larger than the smallest of these fractions, here 5.95% of the large grains captured. That limit assumes that every size bypasses in the same proportion. If fine dust prefers the gap, each size has only its own limit.

</details>

### When the collector fills

<a id="theory-18.4.2-p19"></a>
Even if a fabric filter ends each cycle holding as much dust as it did at the start, a cake can build up on its bags in between. On fabrics that depend on the cake, the filter tends to catch more and the air finds it harder to pass, until the cake has to be removed [[6]](#niosh "NIOSH (2019) · printed p. 73, PDF p. 116 · Efficiency improves as the cake forms, the pressure differential rises and the cake must then be removed."). If the fan cannot make up for that resistance, less air is drawn through the hood.

<a id="theory-18.4.2-p20"></a>
Take one change at a time, over whole cycles that leave the stored mass unchanged, and hold the emptying loss at 2% of what is withdrawn. First let a thicker cake lower the penetrations to 10% and 0.1%, so that the device catches 99.0% of the mass that reaches it. This *filter only* case lowers the total escape from 29.6% to 26.3%. The next two cases both start from it. Let the airflow drop, so that the hood captures 60% instead of 80%. The stack share is only 3.6%, but the total escape rises to **44.7%**. These numbers are invented too, and if the fan holds the flow steady, the hood need not lose capture.

<a id="theory-18.4.2-p31"></a>
Does a cleaner stack at least tell us which way things went? Go back to the filter-only case with its 80% hood, and close part of the gap, so that the bypass falls from 5% to about 3.5% of captured dust. The stack share is again 3.6%. This time the total escape *falls*, to **25.1%**. The table gives units per 100 released.

| Case | Stack | Missed | Emptying | Total |
| --- | ---: | ---: | ---: | ---: |
| Original | 8.1 | 20 | 1.4 | **29.6** |
| Filter only | 4.8 | 20 | 1.5 | **26.3** |
| Weaker hood | 3.6 | 40 | 1.1 | **44.7** |
| Smaller gap | 3.6 | 20 | 1.5 | **25.1** |

<a id="theory-18.4.2-p32"></a>
The smaller gap by itself saves only 1.2 units, from 26.3 to 25.1. The last two rows share a device efficiency and a stack reading, yet the escape went opposite ways. For the same known release, one more stream separates them. Measure what the hood misses, or what is withdrawn over whole cycles, which is 56.4 units with the weaker hood and 76.4 with the smaller gap.

<a id="theory-18.4.2-p39"></a>
The withdrawal settles the direction only because we held the emptying loss at 2%. Raise that loss to 10% in the smaller-gap case. The stack, the hood and the 76.4 withdrawn all read the same, but the escape becomes **31.2%**, worse than the original. If the handling can change, measure the exported dust or the airborne loss as well.

<details class="theory-proof">
<summary>Show full derivation · One stack share, two directions of escape</summary>

<a id="theory-18.4.2-p35"></a>
Dust is released at rate $R$. The hood captures a fraction $h$ of it and misses the rest, $L$. Of the captured dust, a fraction $b$ goes around the device. Of the mass that reaches the device, a fraction $p$ passes through. The stack carries both, at rate $E$. With no change in storage, the rest of the captured dust is withdrawn at rate $H$, so $H/R=h-E/R$. A fraction $u$ of $H$ becomes airborne, at rate $A$. The remainder is exported, and everything else has escaped. Take $h$ and $b$ to be the same for every size.

<a id="theory-18.4.2-eq5" tabindex="-1"></a>
[Equation 18.4.2.5](#theory-18.4.2-eq5) · Escape at a given stack share

$$
\begin{aligned}
\frac{E}{R}&=h\,[\,b+(1-b)p\,],\\[5pt]
\frac{E+L+A}{R}&=1-(1-u)\left(h-\frac{E}{R}\right).
\end{aligned}
$$

<a id="theory-18.4.2-p38"></a>
At a fixed stack share, the escape still depends on $h$ and $u$. In each 11,000 units reaching the caked filter, 1,000 are small grains passing at 10% and 10,000 are large ones passing at 0.1%, so $p=110/11{,}000=0.01$. Take $u=0.02$. With $h=0.60$ and $b=0.05$ the stack share is 3.57%, and the escape is $1-0.98\times0.5643=0.447$. With $h=0.80$ the same stack share needs $b\approx0.03497$, and the escape is $1-0.98\times0.7643=0.251$. Raising $u$ to 0.10 there gives $1-0.90\times0.7643=0.312$.

**Where is the turning point?** Keep $b=0.05$, $p=0.01$ and $u=0.02$. The exported share is $h(0.95)(0.99)(0.98)$. It equals the original system’s 0.7042 at $h=0.764$. Above that, the better filter wins. Below it, the weaker hood does.

</details>

### When the store changes

<a id="theory-18.4.2-p21"></a>
In the cases above, the stored mass was unchanged over a cycle. Now let it change. Return to the original fractions and release 100 units each hour. Let an empty collector fill for one hour, then clear out both hours’ catch during the next. Take the 2% loss from the mass *withdrawn*, since dust that has not been moved cannot be spilled.

| Mass in each hour | Hour 1 | Hour 2 | Mean |
| --- | ---: | ---: | ---: |
| Stack plus missed hood | 28.1 | 28.1 | 28.1 |
| Airborne at emptying | 0 | 2.9 | 1.4 |
| Exported | 0 | 140.8 | 70.4 |
| Gain in store | +71.9 | −71.9 | 0 |
| **Total escape** | **28.1** | **31.0** | **29.6** |

<a id="theory-18.4.2-p22"></a>
Before rounding, each hour balances at 100 once the change in store is included. Hour 1 looks clean because the emptying has not happened yet. Hour 2 also empties the first hour’s catch, so half of its 2.9 units of emptying loss is dust first released in hour 1. A balance can close for either hour and still not match the escape to its own release.

<a id="theory-18.4.2-p40"></a>
The two hours together do match, because the store starts and ends empty. An unchanged store is not enough. Suppose a cycle withdraws 10 old units and keeps 10 new ones. The stored mass is the same, yet none of the new dust has been emptied. To follow one release, clear the store before and after, or trace its dust.

### Two ways to become airborne again

<a id="theory-18.4.2-p23"></a>
*Re-entrainment* means that caught dust gets back into the air, and it matters where. When a plate is rapped or a bag is cleaned, some dust can return to the gas *inside* the collector. If it leaves, it leaves through the outlet, and an outlet sample that covers whole cleaning cycles has already counted it. Dust that gets loose at the *emptying* point enters the room. That loss needs its own term, $A$.

<a id="theory-18.4.2-p24"></a>
A NIOSH handbook shows what emptying can do near one kind of collector, on a drill rig that dumps its catch on the ground. *Respirable* dust, [fine enough that it can reach deep into the lungs](../properties/equivalent-diameters.md#theory-3.4.3-p5), was measured near the dump point, with and without a cloth shroud around the falling dust. Only two of the four test days have both conditions. With the shroud the value was 0.19 instead of 0.53 mg m⁻³ on day 3, and 0.16 instead of 1.34 on day 4 [[6]](#niosh "NIOSH (2019) · printed pp. 137–138, PDF pp. 180–181, Fig. 4.16 · Printed bar labels. Some bars are drawn at heights that differ from their labels.").

<a id="theory-18.4.2-p25"></a>
The handbook warns that the reduction depends strongly on wind direction and speed. Concentrations at one place, with no matching flow, cannot support our 2%. They do show why emptying deserves a measurement of its own.

### What would settle it?

<a id="theory-18.4.2-p26"></a>
Suppose you are handed one number, a device efficiency of 94.5% by mass. How much escaped, and where did it get out? The two questions need different measurements.

<a id="theory-18.4.2-p36"></a>
**How much escaped?** Take either route over the same whole cycles. Both give the total for that period.

- **Add the losses.** Measure the stack, the dust that misses the hood and the dust lost at emptying, and add $E+L+A$. Each must be a mass rate, so a concentration in the room is not enough.
- **Subtract what was kept.** If the release is known independently, the escape is $R-X-S$. In our example that is $100-70.4-0$, or 29.6. This does not say where the dust went.

A percentage needs the release too. If it was not measured, rebuild it by adding $X$ and $S$ to the losses. The stack and hopper alone cannot supply it. Had the hood caught everything from a release of only 80 units, they would read just as they do in our example.

<a id="theory-18.4.2-p37"></a>
**Where did it get out?** Split the total.

- **Past the hood?** Collect the dust that misses it.
- **Around or through?** Sample dust and dry flow after the device and before the bypass rejoins, then again in the stack. If the leak is inside the housing, inspect the seals.
- **Same dust?** Measure particle flows by size at the inlet and outlet of each stage, and weight its penetrations by the mix that enters it.
- **At emptying?** Weigh the dry dust withdrawn and the dry dust exported over the same transfers. Before calling the difference airborne, subtract what stayed behind or spilled without rising. If 72 units are withdrawn, 70 are exported and 1 remains in an initially empty chute, at most 1 went into the air. The chute now holds part of the stored mass, so include its gain if you balance the whole system.

These locate a loss. Finding its cause takes an inspection or a further test.

<a id="theory-18.4.2-p27"></a>
We found no single plant test that reports everything needed to answer both questions, which is why the full balance here is invented. It shows what is possible, not how often it happens.

<a id="theory-18.4.2-p28"></a>
> A collector’s efficiency describes the dust that went in, weighted by count or by mass. In our example the device caught 94.5% of the mass it received, yet 29.6% of the released mass escaped, and a perfect device would still have left 25.5%. A cleaner stack does not show which way the total moved. To find what escaped, follow all the dust that was released, on one dry mass basis and over whole cycles, to the stack, the room, the store and the container that leaves.

<a id="theory-18.4.2-p29"></a>
Some of the dust in the air will settle, and in some rooms the surface is what matters. Can a low count in the air guarantee a clean surface? That question belongs to [§18.5 on cleanrooms and surface contamination](cleanrooms-and-surface-contamination.md#theory-18.5-p1).

[Part VI opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="flagan"></a>
[1] Richard C. Flagan and John H. Seinfeld (1988). *Fundamentals of Air Pollution Engineering*. Prentice-Hall. ISBN 0133325377. [Caltech record](https://authors.library.caltech.edu/records/ct9b4-4jj24). §7.1, pp. 393–394, Eqs. 7.1–7.6, §7.5, p. 433, and §7.5.8, pp. 452–453. The book defines efficiency from concentrations. The form with gas flows, the two-size example and the two-device calculation are ours.
Return to [efficiency and penetration](#theory-18.4.1-p2) or [the fabric filter](#theory-18.4.1-p21).

<a id="esp"></a>
[2] U.S. Environmental Protection Agency. *Monitoring by Control Technique: Electrostatic Precipitators*. [Web page](https://www.epa.gov/air-emissions-monitoring-knowledge-base/monitoring-control-technique-electrostatic-precipitators), Description, read 27 December 2026 (UTC).
Return to [the electrical collector](#theory-18.4.1-p20).

<a id="scrubber"></a>
[3] U.S. Environmental Protection Agency. *Monitoring by Control Technique: Wet Scrubber for Particulate Matter*. [Web page](https://www.epa.gov/air-emissions-monitoring-knowledge-base/monitoring-control-technique-wet-scrubber-particulate-0), Description, read 27 December 2026 (UTC).
Return to [the wet collector](#theory-18.4.1-p22).

<a id="goldbond"></a>
[4] U.S. Environmental Protection Agency (December 1980). *Source Emission Tests, Gold Bond Building Products*, Richmond, California. EMB Report 80-GYP-5. Reference 6 for AP-42 §11.16, [EPA scan](https://gaftp.epa.gov/ap42/ch11/s16/reference/ref06_c11s16_1995.pdf). [Table 5, PDF p. 13](https://gaftp.epa.gov/ap42/ch11/s16/reference/ref06_c11s16_1995.pdf#page=13). The efficiency from concentration times flow is our own calculation, from the unrounded products of the printed columns.
Return to [the paired runs](#theory-18.4.1-p15).

<a id="usg"></a>
[5] U.S. Environmental Protection Agency (1981). *Process Emission Tests at the U.S. Gypsum Company Gypsum Wallboard Plant*, Fort Dodge, Iowa. EMB-80-GYP-6. Reference 5 for AP-42 §11.16, [EPA scan](https://gaftp.epa.gov/ap42/ch11/s16/reference/ref05_c11s16_1995.pdf). [Baghouse inspection, PDF p. 42](https://gaftp.epa.gov/ap42/ch11/s16/reference/ref05_c11s16_1995.pdf#page=42).
Return to [the loose clamps](#theory-18.4.2-p14).

<a id="niosh"></a>
[6] National Institute for Occupational Safety and Health (2019). *Dust Control Handbook for Industrial Minerals Mining and Processing*, 2nd ed. By A. B. Cecala et al. DHHS (NIOSH) Publication No. 2019–124, RI 9701. [doi:10.26616/NIOSHPUB2019124](https://doi.org/10.26616/NIOSHPUB2019124). Printed pp. 73 and 137–138, PDF pp. 116 and 180–181. The handbook credits the shroud tests to Reed et al. (2004), whose [original chart](https://stacks.cdc.gov/view/cdc/220897) on p. 21 gives the same labels.
Return to [the dust cake](#theory-18.4.2-p19) or [the dump point](#theory-18.4.2-p24).
