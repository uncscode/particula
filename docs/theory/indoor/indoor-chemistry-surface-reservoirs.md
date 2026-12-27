---
theorySection: true
theorySymbols:
  V: local-room-volume@theory-19.2.1-p1
  Q: local-outdoor-flow@theory-19.2.1-p1
  λ: local-air-exchange-rate@theory-19.2.1-p1
  t: local-time-after-flush@theory-19.2.1-p1
  C: local-vapor-concentration@theory-19.2.1-p2
  B: local-material-inventory@theory-19.2.1-p2
  X: local-cumulative-exhaust@theory-19.2.1-p2
  a: local-uptake-rate@theory-19.2.1-p3
  b: local-return-rate@theory-19.2.1-p3
  k: local-rate-sum@theory-19.2.1-p10
  r: local-slow-decay-rate@theory-19.2.1-p10
  f: local-fast-decay-rate@theory-19.2.1-p10
  u: local-slow-amplitude@theory-19.2.1-p11
  w: local-fast-amplitude@theory-19.2.1-p11
  j: local-primary-supply@theory-19.2.1-p15
  H: local-irreversible-inventory@theory-19.2.1-p15
  A: local-accessible-area@theory-19.2.1-p22
  v: local-uptake-velocity@theory-19.2.1-p22
  M: local-absorbing-organic-mass@theory-19.2.2-p2
  "C^*": local-effective-saturation-concentration@theory-19.2.2-p2
description: Test whether a rise after airing a room requires a fresh emission. Compare two identical vapor records and the opposite changes they predict in stored mass.
---

# 19.2 Indoor chemistry and surface reservoirs

<a id="theory-19.2"></a>
<a id="theory-19.2-fig1"></a>
![In this model, a surface loses stored compound after a brief airing. Net vapor return initially exceeds exhaust loss, so room air gains vapor. Air measurements alone cannot identify the source.](../../images/indoor-chemistry-surface-reservoirs/toc.svg)

<a id="theory-19.2-p1"></a>
After you air out a room, the vapor concentration begins to climb again. **Does a rebound require a fresh emission?**

<a id="theory-19.2-p2"></a>
No. In our model, fabrics and films release vapor they retained through a brief flush. As ordinary ventilation resumes, the concentration rises from 1 to 1.69 µg/m³ even as exhaust carries the compound away. The air gains mass while the combined stock in air and materials shrinks. A fresh primary source would add mass to those stocks. Could we tell the difference by sampling the air more often?

## Knowledge graph

<a id="theory-19.2-fig2"></a>
<img src="../../images/indoor-chemistry-surface-reservoirs/graph.svg" width="440" alt="Surface return depletes stored mass. Fresh input matching gross release before uptake gives the same vapor rebound with one-way capture and growing stored mass, given equal initial air concentration and loss rates. Track stored mass and emission rates. Sample intake vapor and particles with measured airflow. Disturbed dust or growth can raise a dry size interval’s count. Growth must bring more particles in at the lower edge than leave at the upper. Track tagged grains, size spectra, the precursor, the oxidant and reaction products in gas and particles.">

<a id="theory-19.2-p3"></a>
Follow the upper arrows from vapor return and fresh input. Start with the same vapor concentration. Match the gross supply to air before uptake at every instant, with the same uptake and exhaust coefficients in both cases. Even a continuous air record cannot distinguish the two cases. During the rise, the material loses mass with return and gains mass with fresh input and one-way uptake. A source log tells us when to look. To test the match we also need an independent emission rate.

<a id="theory-19.2-p4"></a>
Start at [the grains that settled in §19.1](entry-air-exchange.md#theory-19.1.2-p20). Follow the lower arrows upward for two ways a dry size interval can gain particles without any new particles forming. A grain of the right size can lift off the floor. Reaction products can coat particles already in the air, raising the count if more grow across the lower edge than leave across the upper edge. New particle formation requires a separate test. For both vapor and particles, sampling incoming air and measuring flow help bound the outdoor supply. For now, switch from particle counts to the vapor mass of one compound per cubic metre of air. How much did the flush leave in the material?

<a id="theory-19.2.1"></a>
## 19.2.1 Surface storage and resuspension

<a id="theory-19.2.1-p1"></a>
A brief airing can clear a semivolatile compound from the air faster than it leaves fabrics and surface films [[1]](#indoor-chemistry "National Academies (2022) · Ch. 3, pp. 63–65 · Replenishment after ventilation and permeable materials."). Measure time $t$ in hours from the end of airing. With the [balanced flow of §19.1](entry-air-exchange.md#theory-19.1.1-p2), outdoor air free of this compound enters at $Q=50$ m³/h while well-mixed air leaves at the same rate. At fixed volume $V=100$ m³, outdoor exchange is $\lambda=Q/V=0.5$ h⁻¹.

<a id="theory-19.2.1-p2"></a>
Suppose the air holds 100 µg of the compound and the materials hold 1,200 µg. Dividing both masses by room volume gives a starting vapor concentration $C_0=1$ µg/m³ and a stored mass per room volume $B_0=12$ µg/m³. The store $B$ includes all participating material, even the accessible pores. Let $X$ track the mass that leaves through exhaust after the flush, also per unit room volume. It starts at zero.

<a id="theory-19.2.1-p3"></a>
Use the [chamber exchange law](../climate/chamber-budgets.md#theory-9.6.2-eq4) with an initially loaded surface [[2]](#chamber-transfer "Alfarra et al. (2023) · §2.4, p. 91, Eq. 2.4.2 · Reversible gas and wall exchange."). Per unit room volume, the material takes up vapor at rate $aC$ and releases it at rate $bB$. For this illustration assume linear uptake without saturation and constant coefficients $a=1$ h⁻¹ and $b=0.25$ h⁻¹. Exclude reactions, fresh input and any loss beyond uptake and exhaust. Uptake already removes vapor from air, so leave it out of the [other losses in §19.1](entry-air-exchange.md#theory-19.1.1-p3). Primes denote derivatives with respect to time.

<a id="theory-19.2.1-eq1"></a>
[Equation 19.2.1.1](#theory-19.2.1-eq1) · Air, material and exhaust

$$
\begin{aligned}
C' &= bB-(\lambda+a)C,\\
B' &= aC-bB,\\
X' &= \lambda C.
\end{aligned}
$$

<a id="theory-19.2.1-p4"></a>
Initially the material releases 300 µg/h and takes up 100 µg/h. The upward arrow in the opening sketch shows the net return of 200 µg/h. Of that, 50 µg/h leaves through the exhaust and 150 µg/h accumulates in air. As air gains vapor, uptake and exhaust both increase. As the store shrinks, return slows. Count the exhaust alongside the air and material, and the total stays constant throughout the rise and fall.

<a id="theory-19.2.1-eq2"></a>
[Equation 19.2.1.2](#theory-19.2.1-eq2)

$$
V(C+B+X)=1{,}300\ \text{µg}.
$$

<details class="theory-proof">
<summary>Show full derivation · Follow each transfer across the room boundary</summary>

<a id="theory-19.2.1-p5"></a>
Multiply the air and wall fractions in [§9.6](../climate/chamber-budgets.md#theory-9.6.2-eq4) by the initial total mass per volume, here 13 µg/m³. The starting fractions are $1/13$ and $12/13$. The chamber uptake and release coefficients become $a$ and $b$. At fixed volume, multiplying a concentration derivative by $V$ gives a mass rate. Each internal transfer enters once with each sign.

<a id="theory-19.2.1-eq3" tabindex="-1"></a>
[Equation 19.2.1.3](#theory-19.2.1-eq3) · Sum of the room budgets

$$
\begin{aligned}
V(C'+B') &= V(bB-aC)\\
&\quad +V(aC-bB)-QC\\
&= -QC=-VX'.
\end{aligned}
$$

<a id="theory-19.2.1-p6"></a>
Integrate from zero to $t$ and add the initial 100 and 1,200 µg to recover [Equation 19.2.1.2](#theory-19.2.1-eq2). If either store empties, [Equation 19.2.1.1](#theory-19.2.1-eq1) gives it a nonnegative derivative. Both stocks therefore stay nonnegative. A molecule that returns to the air can be captured and released again, so cumulative release can exceed the initial material stock.

</details>

### How much must remain for air to rebound?

<a id="theory-19.2.1-p7"></a>
The initial return must exceed the sum of uptake and exhaust. For positive constant rates and positive starting vapor concentration, a rise occurs exactly when

<a id="theory-19.2.1-eq4"></a>
[Equation 19.2.1.4](#theory-19.2.1-eq4)

$$
bB_0>(\lambda+a)C_0.
$$

<a id="theory-19.2.1-p8"></a>
At 50 m³/h, the store must exceed 6 µg/m³, or 600 µg in the room. With 590 µg stored, the initial slope is −0.025 µg m⁻³ h⁻¹. At exactly 600 µg the concentration starts level and then falls. Would samples at zero and one hour reveal a rise with 610 µg stored? They would show a decline from 1 to 0.9742 µg/m³, missing a peak of 1.0020 µg/m³ after 10.28 minutes. Even frequent samples can miss that rise unless the measurement resolves a change of about 0.002 µg/m³.

<a id="theory-19.2.1-p30"></a>
Now restore the original 1,200 µg and vary only the flow after the flush. At 200 m³/h ($\lambda=2$ h⁻¹) the vapor concentration starts with zero slope and then falls. At higher flows it falls immediately. After an hour at 100, 200 and 300 m³/h, the concentrations are 1.317, 0.895 and 0.660 µg/m³, respectively. Return continues at all three flows. Changing the flush itself could also change the starting inventories.

<a id="theory-19.2.1-p9"></a>
At the original 50 m³/h, the vapor concentration peaks at **1.694 µg/m³ after 1.51 h**. By then the material has lost 183.64 µg. The air holds an extra 69.39 µg and the exhaust has carried away 114.25 µg. At the peak, net return from the material exactly balances exhaust. Why can the concentration turn only once? Whenever it levels off in this ventilated room, the material is still losing what the exhaust carries away. Return weakens while uptake and exhaust are momentarily steady. The air concentration must turn downward.

<details class="theory-proof">
<summary>Show full derivation · Find the peak and rule out a delayed rise</summary>

<a id="theory-19.2.1-p10"></a>
For this two-store calculation, the air loses vapor at $(\lambda+a)C$. Here we use $k$ for the sum of all three rate coefficients, $k=\lambda+a+b$ in h⁻¹. Differentiate the first line of [Equation 19.2.1.1](#theory-19.2.1-eq1). Insert $B'=aC-bB$ and replace $bB$ by $C'+(\lambda+a)C$. For a decaying exponential, the two possible decay rates are $r$ (slow) and $f$ (fast), both in h⁻¹.

<a id="theory-19.2.1-eq5" tabindex="-1"></a>
[Equation 19.2.1.5](#theory-19.2.1-eq5) · Curvature and decay rates

$$
\begin{aligned}
C'' &= b(aC-bB)-(\lambda+a)C'\\
&= -kC'-\lambda b C,\\
f &= (k+\sqrt{k^2-4\lambda b})/2,\\
r &= \lambda b/f.
\end{aligned}
$$

<a id="theory-19.2.1-p11"></a>
At any stationary point $C''=-\lambda bC<0$, so the concentration cannot turn upward after a decline. The discriminant is $(\lambda+a-b)^2+4ab>0$. Both rates are positive, so a rise must end as the solution decays to zero. Let $u$ and $w$ be the slow and fast amplitudes in µg/m³. Match $u+w=C_0$ and $-ru-fw=C'_0$.

<a id="theory-19.2.1-eq6" tabindex="-1"></a>
[Equation 19.2.1.6](#theory-19.2.1-eq6) · Solve for the two contributions

$$
\begin{aligned}
u &= (C'_0+fC_0)/(f-r),\\
w &= C_0-u,\\
C(t) &= u e^{-rt}+w e^{-ft}.
\end{aligned}
$$

<a id="theory-19.2.1-p12"></a>
Here $C'_0=1.5$ µg m⁻³ h⁻¹. The rates are 0.07461 and 1.67539 h⁻¹ and the amplitudes are 1.98365 and −0.98365 µg/m³. A peak occurs after the flush only when $C'_0>0$ as in [Equation 19.2.1.4](#theory-19.2.1-eq4). At equality the maximum occurs at $t=0$. A negative $w$ alone does not guarantee a rise. Set $C'=0$ to get $e^{(f-r)t_*}=-fw/(ru)$ at the peak time $t_*$. Integrate the exhaust rate term by term.

<a id="theory-19.2.1-eq7" tabindex="-1"></a>
[Equation 19.2.1.7](#theory-19.2.1-eq7) · Peak time and cumulative export

$$
\begin{aligned}
t_* &= \frac{\ln[-fw/(ru)]}{f-r},\\
X(t) &= \lambda u\frac{1-e^{-rt}}{r}\\
&\quad +\lambda w\frac{1-e^{-ft}}{f}.
\end{aligned}
$$

<a id="theory-19.2.1-p13"></a>
At 1.505584 h, $X=1.14246$ µg/m³. Subtract $X$ and $C$ from 13 µg/m³ to get $B=10.16360$ µg/m³. Check the peak by dividing the stored mass by the airborne mass. Their ratio is $(\lambda+a)/b=6$. Zero net exchange with the material would require only $a/b=4$. With no ventilation, the conserved 13 µg/m³ would instead split at that ratio, leaving 2.6 µg/m³ in air at equilibrium.

</details>

<a id="theory-19.2.1-p14"></a>
Which changes erase the peak? The table varies one condition at a time over eight hours. At 50 m³/h, “Empty” removes the starting stock and “No return” blocks release. Both retain uptake, so both start with a slope of −1.5 µg m⁻³ h⁻¹. Then the curves separate as the initially empty material releases some of what it captures, slowing the decline. With return blocked and no fresh input, $C=C_0e^{-(\lambda+a)t}$. The last column repeats the original run with only outdoor exchange changed. All runs start at the same vapor concentration and have no fresh input. Read concentrations in µg/m³.

| h | Original | Empty | No return | λ = 2 h⁻¹ |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 1.4854 | 0.4909 | 0.4724 | 0.9614 |
| 1 | 1.6569 | 0.2684 | 0.2231 | 0.8951 |
| 2 | 1.6742 | 0.1256 | 0.0498 | 0.7633 |
| 4 | 1.4706 | 0.0824 | 0.0025 | 0.5522 |
| 8 | 1.0921 | 0.0603 | 0.000006 | 0.2890 |

### Could a fresh input match every air sample?

<a id="theory-19.2.1-p15"></a>
First calculate the reversible stock $B(t)$ from [Equation 19.2.1.1](#theory-19.2.1-eq1). In a second run keep the same starting stocks, ventilation and uptake, but let the material trap everything it captures. Call this trapped mass per room volume $H$. Program an emitter in advance to supply $j(t)=bB(t)$ per room volume in µg m⁻³ h⁻¹. Its schedule depends only on the original run. Because uptake continues in both runs, the emitter must replace the **gross release** of 300 µg/h initially. Using the sketch’s net 200 µg/h would subtract uptake twice.

<a id="theory-19.2.1-eq8"></a>
[Equation 19.2.1.8](#theory-19.2.1-eq8) · Fresh input and one-way uptake

$$
\begin{aligned}
j(t) &= bB(t),\\
C_{\mathrm{fresh}}' &= j(t)-(\lambda+a)C_{\mathrm{fresh}},\\
H' &= aC_{\mathrm{fresh}},\qquad H_0=B_0.
\end{aligned}
$$

<a id="theory-19.2.1-p16"></a>
For the whole room, multiply $B(t)$ by $Vb$. The [Python example](#theory-19.2.1-p20) computes $B(t)$ as `store` at any chosen hour, so the emitter schedule in µg/h is `100 * release * store`. Initially $100\times0.25\times12=300$ µg/h. One hour later the original store holds 10.626 µg/m³, so the emitter supplies $100\times0.25\times10.626=265.65$ µg/h. The air curves coincide because the starting concentrations agree, $C_{\mathrm{fresh}}(0)=C_0$, and supply and losses match throughout. Follow the two lower curves to see where the extra mass goes.

<a id="theory-19.2.1-fig1"></a>
<img src="../../images/indoor-chemistry-surface-reservoirs/charts.svg" width="350" alt="Both models give the same vapor concentration, rising from 1 to 1.694 µg/m³ at 1.51 h and falling to 1.09 at 8 h. Surface mass per room volume starts at 12 µg/m³ and falls to 6.23 with surface return (52% remains) or rises to 23.36 with fresh input and one-way uptake.">

**Figure 19.2.1.1.** The upper curve shows both vapor predictions because fresh input matches gross release at every instant. Below, both stocks start at 12 µg/m³. After eight hours the trapped stock $H$ reaches 23.36 µg/m³ (dashed) and the reversible stock $B$ falls to 6.23 µg/m³ (solid), about 52% of its starting value. Both panels show modeled mass per room volume. The upper scale starts at 0.8 µg/m³ and the lower at zero.

<a id="theory-19.2.1-p17"></a>
**Sample the material at the end of the flush and again one hour later.** Both models give 1.657 µg/m³ in air after an hour. Starting from 1,200 µg, the material stock falls to 1,062.6 µg with return and rises to 1,343.4 µg with fresh input. The predictions differ by 280.8 µg, exactly the mass the emitter supplies in that hour. Inferring the stock from air and exhaust would already require knowing that input.

<a id="theory-19.2.1-p31"></a>
The predicted changes are **−137.4 µg and +143.4 µg**. Telling the two predictions apart takes slightly less precision than establishing a loss. To resolve the loss against zero, the error bound on the change must be less than 137.4 µg, about 11% of the starting stock. The two exact predictions have separate measurement ranges if twice that bound is less than the 280.8 µg gap. If each inventory can err by 70 µg, their difference can err by 140 µg. At that bound the loss model allows readings up to +2.6 µg and the gain model starts at +3.4 µg. Only the first range includes zero.

<a id="theory-19.2.1-p29"></a>
What if the emitter stays at 300 µg/h? In this room that gives $j=3$ µg m⁻³ h⁻¹. With one-way uptake and fixed loss coefficients, the concentration rises to 1.777 µg/m³ in an hour and keeps rising toward $j/(\lambda+a)=2$ µg/m³. The fall after the peak in [Figure 19.2.1.1](#theory-19.2.1-fig1) rules out this constant source only under those assumptions. Measuring airflow throughout recovery tests whether ventilation stayed steady.

<details class="theory-proof">
<summary>Show full derivation · Why the air curves agree and the stocks separate</summary>

<a id="theory-19.2.1-p18"></a>
Alternatively, differentiate the [two exponential terms](#theory-19.2.1-eq6) and add the losses back to obtain $j(t)=C'+(\lambda+a)C$. Subtract the original air equation from [Equation 19.2.1.8](#theory-19.2.1-eq8). The prescribed supply cancels the return. With $\Delta C=C_{\mathrm{fresh}}-C$ and equal starting concentrations,

<a id="theory-19.2.1-eq9" tabindex="-1"></a>
[Equation 19.2.1.9](#theory-19.2.1-eq9)

$$
\begin{aligned}
(\Delta C)' &= -(\lambda+a)\Delta C,\\
\Delta C(t) &= \Delta C(0)e^{-(\lambda+a)t}=0.
\end{aligned}
$$

<a id="theory-19.2.1-p19"></a>
Exhaust therefore agrees too. Since $H'-B'=bB=j$, the stock difference equals the accumulated fresh input. At eight hours each run has exhausted 5.68151 µg/m³ and taken up 11.36302 µg/m³. Because molecules can cycle through the material repeatedly, gross release reaches 17.13659 µg/m³. Its remaining stock in µg/m³ is $12+11.36302-17.13659=6.22643$. Only 5.77357 µg/m³ has been lost from the store on balance. The trapped stock retains all the uptake, giving $H-B=23.36302-6.22643=17.13659$ µg/m³.

</details>

### Check the two inventories in Python

<a id="theory-19.2.1-p20"></a>
Use [Particula’s dilution coefficient](../../guide/processes/dilution.md) for outdoor exchange. Enter flow in m³/s and convert the result from s⁻¹ to h⁻¹. SciPy’s matrix exponential advances air, material and exhaust together in [Equation 19.2.1.1](#theory-19.2.1-eq1). Use the shared air curve to integrate irreversible capture in the second run. Each unit exhausted corresponds to $a/\lambda$ units captured because both rates scale with the same $C$. This shortcut needs constant rates and positive exchange.

```python
import numpy as np
from scipy.linalg import expm
from particula.dynamics.dilution import get_volume_dilution_coefficient

exchange = 3600 * get_volume_dilution_coefficient(
    volume=100, input_flow_rate=50 / 3600
)
uptake = 1.0
release = 0.25
initial_stock = 12.0
rates = np.array([
    [-(exchange + uptake), release, 0],
    [uptake, -release, 0],
    [exchange, 0, 0],
])
print("hours    air   store   exhaust   trapped")
for hours in (0.5, 1, 2, 4, 8):
    air, store, exhaust = expm(rates * hours) @ [1, initial_stock, 0]
    trapped = initial_stock + uptake * exhaust / exchange
    print(f"{hours:5.1f} {air:6.3f} {store:7.3f} {exhaust:9.3f} {trapped:9.3f}")
```

<a id="theory-19.2.1-p21"></a>
Read the four mass columns in µg/m³. Air, reversible store and exhaust sum to 13 before rounding. Compare the store and trapped columns at one hour. The trapped stock replaces the reversible store in the run with fresh input. By eight hours the gap between them reaches 17.137 µg/m³. It equals the cumulative gross release, which can exceed the initial 12 µg/m³ because the material can recapture and release the same molecules several times.

```text
hours    air   store   exhaust   trapped
  0.5  1.485  11.194     0.320    12.640
  1.0  1.657  10.626     0.717    13.434
  2.0  1.674   9.766     1.559    15.119
  4.0  1.471   8.393     3.137    18.274
  8.0  1.092   6.226     5.682    23.363
```

### Can we use a chamber rate in a room?

<a id="theory-19.2.1-p22"></a>
Suppose the chamber has four times as much accessible area per unit volume as the room. Let $A$ be the participating area in m² and $v$ the effective uptake velocity in m/h. For uniform exposure to mixed air, the capture flux is $vC$ in µg m⁻² h⁻¹. Chamber measurements express deposition velocity on this basis [[2]](#chamber-transfer "Alfarra et al. (2023) · §2.4, p. 92, Fig. 2.8 · Area normalization and variation in gas deposition velocities."). Equating total capture $vAC$ to $VaC$ gives

<a id="theory-19.2.1-eq10"></a>
[Equation 19.2.1.10](#theory-19.2.1-eq10)

$$
a=vA/V.
$$

<a id="theory-19.2.1-p23"></a>
At the same uptake velocity, four times the area per volume gives a chamber uptake coefficient of 4 h⁻¹. Copy that value into the room while holding the starting stocks, return coefficient and flow fixed. The initial slope flips from +1.5 to −1.5 µg m⁻³ h⁻¹. After an hour the prediction is 0.671 µg/m³. Check the compound, material, conditioning, mixing, humidity and temperature before assuming equal velocities. Even a known equilibrium stock ratio fixes only $a/b$, leaving the recovery time open [[1]](#indoor-chemistry "National Academies (2022) · Ch. 3, pp. 60–63 · Equilibrium capacity and limits on exchange times."). We can test a simpler prediction without borrowing a chamber rate. If stored vapor alone feeds the rise, the material as a whole must lose mass.

### The modeled store lost mass. Did a measured surface do the same?

<a id="theory-19.2.1-p24"></a>
In the CASA test house, **the sampled surface gained mass during recovery**. Li and colleagues had added pine smoke to the house. On April 7, 2022, after morning cleaning, they opened windows and doors for about 4.5 hours and closed them at 16:30. During airing they report an 81.6% drop in gas-phase water-soluble organic carbon and a loss of 0.336 µg/cm² from a coated sensor. After closure both signals rose. The activity record shows no new smoke pulse at closure, though other emissions remain possible [[3]](#casa "Li et al. (2023) · p. 6, Fig. 3A and window-opening discussion, p. 8 · Activities and paired responses."). If closing the windows reduced air exchange, a source that kept emitting at the same rate before and after closure could rebuild the gas concentration. The rise alone cannot rule that out.

<a id="theory-19.2.1-p25"></a>
Could the coated sensor stand for the entire store in our first calculation? No. The modeled store must lose mass during the rise in vapor concentration, yet the sensor gained mass. The coated sensor measures shifts in the vibration frequency of its quartz crystal. It reports net mass change per unit area from a patch of just 0.4 cm² and cannot distinguish water from organic material [[3]](#casa "Li et al. (2023) · Supplement S1, item 4, p. 4 · Coated quartz crystal and active area."). The gas measurement gives carbon mass per cubic metre of air across a mixture of compounds. We cannot subtract one signal from the other or assign the sensor’s response to the walls and furnishings. One material can take up molecules while another releases them.

<a id="theory-19.2.1-p26"></a>
We used the archived figure data to compare the final 45 minutes of airing with 17:45–18:30 local time the same day. Between those windows, mean gas-phase water-soluble organic carbon rose from 30.93 to 111.13 µg C/m³. Mean sensor mass change relative to its own reference rose from 0.1271 to 0.4303 µg/cm² [[4]](#casa-data "Li (2023) · Figure data, files 04 and 14, April 7 · Gas carbon, sensor loading and first-floor temperature."). Li and colleagues reported both the 81.6% gas decrease and the sensor loss for the airing period. The house also warmed between our two windows, with first-floor temperatures averaging 16.54 and 21.95 °C, so the exchange rates could have changed. We averaged each signal on its own clock, with four distinct sampling times for the gas and over 300 for the sensor in each window. The gas readings are too sparse to tell which signal turned first.

### What would show that dust returned?

<a id="theory-19.2.1-p27"></a>
For dust we can label what leaves a surface and look for it in the air. Instead of measuring vapor mass, count individual grains in the [dry geometric diameter interval in §19.1](entry-air-exchange.md#theory-19.1.1-p1), including the lower edge and excluding the upper. Count marked grains per square metre on the floor and per cubic metre in air. Multiply a measured lift-off rate in grains m⁻² h⁻¹ by disturbed area and divide by room volume to obtain the airborne supply in grains m⁻³ h⁻¹. The [air and floor balances](../dynamics/surface-reservoirs.md#theory-5.4.3-eq1) also allow grains to settle back. At matched flow, compare airborne counts of marked grains during a walk and a quiet period. Sample disturbed and untouched patches before and after the walk. The marker matters because clothing can shed fresh particles with each step.

<a id="theory-19.2.1-p28"></a>
A walking experiment measured a different quantity, an optical estimate of PM₁₀ mass per air volume. Cho and colleagues let test dust settle for 24 hours in a simulated classroom without applied ventilation. After a five-minute wait, a walker crossed once at 2 m/s. Indoor relative humidity was 37%, 52%, 67% or 73% across the four settings. At the three lower settings, PM₁₀ typically peaked about a minute later. At 37% and 73%, the reported increments above the pre-walk level were $22.3\pm8.3$ and $4.6\pm1.6$ µg/m³, respectively, with standard deviations across trials. The researchers weighed filters to track settling before the walk, and optical monitors estimated airborne mass [[5]](#classroom "Cho et al. (2021) · §§3.1, 3.3.1–3.3.3 and 4.1, Tables 5–6, Figs. 4–6 · Optical instruments, walking protocol, humidity and PM increments."). Humidity can also affect the optical response. Neither measurement identified which airborne grains came from the floor or counted them in our dry interval.

<a id="theory-19.2.2"></a>
## 19.2.2 Indoor precursors and partitioning

<a id="theory-19.2.2-p1"></a>
A footstep can lift a whole grain. Suppose the person crossing our room also wipes a surface and we detect a vapor. Did the material release a molecule it already held, or did a reaction form the molecule we detect? Ozone can react with unsaturated residues on the surface and release oxygenated products [[1]](#indoor-chemistry "National Academies (2022) · Ch. 4, p. 83, text before Box 4-1 and the box · Ozone reactions with surface residues."). A newly formed product needs a production term in its own budget. Once formed, it can move from gas into airborne particles. That transfer redistributes the product mass between phases.

### Can particles gain mass without increasing their number?

<a id="theory-19.2.2-p2"></a>
Follow one product at fixed temperature. In the [absorbing mixture of §4.3](../thermodynamics/organic-partitioning.md#theory-4.3.2-eq2), let $M$ be the final absorbing organic mass per air volume and $C^*$ the product’s effective saturation concentration, both in µg/m³. At equilibrium with comparable molar masses and fixed activity effects, the particle fraction is $M/(M+C^*)$ [[6]](#partition "Seinfeld and Pandis (2016) · §14.4.1, pp. 590–591, Eqs. 14.39–43 · Equilibrium particle fraction."). At $C^*=1$ µg/m³, raising $M$ from 1 to 10 µg/m³ raises this fraction from one half to $10/11$. The fraction tells us how the product mass divides between phases. It gives neither the time to reach equilibrium nor a particle count.

<a id="theory-19.2.2-p3"></a>
During a simulated Thanksgiving at HOMEChem, Masoud and colleagues compared eight sampling intervals spanning organic aerosol concentrations of 0.4–134 µg/m³. Several abundant compounds without nitrogen generally showed larger particle fractions at higher loadings. The investigators compared gas signals with material collected on filters over 20–60 minutes and then heated for analysis [[7]](#cooking "Masoud et al. (2022) · §2.2, §2.3 Eq. 3 and §3.2.1 Fig. 5 · Gas and filter signals during cooking."). Activities and mixture composition changed too. These averages cannot tell us how much was emitted directly in particles or whether equilibrium held during a short event.

<a id="theory-19.2.2-p4"></a>
To see how that mass could affect a count, imagine ten airborne particles just below the lower edge of our dry diameter interval. All ten acquire a coating that persists on drying and grow into the interval. If none leave, the interval gains ten while the total number stays fixed [[6]](#partition "Seinfeld and Pandis (2016) · §13.2, p. 543, Eq. 13.28 · Growth alone conserves total particle number."). Now let twelve other particles grow to the excluded upper edge while the ten enter at the included lower edge. The interval loses two particles even as the coating adds mass and total particle number stays fixed. Particles that stay inside add mass without changing the count. What evidence would make us suspect that new particles formed?

### When does a new size mode appear?

<a id="theory-19.2.2-p5"></a>
In two office cleaning events lasting about 12–14 minutes each, Rosales and colleagues observed monoterpene peaks of 280 and 380 ppb. Ozone fell from about 5 and 10 ppb, respectively, to below 1 ppb. Radicals and oxidation products rose before a burst of very small particles. Peak counts between 1.2 and 3 nm reached $0.91\times10^5$ and $5.76\times10^5$ cm⁻³. The peak in the size distribution moved toward 30 nm within about ten minutes of cleaning onset [[8]](#cleaning "Rosales et al. (2022) · pp. 2–6, Figs. 2–3 and pp. 11–12 · Chemical sequence, particle sizes and cleaning protocol.").

<a id="theory-19.2.2-p6"></a>
The chemical sequence and the shift in the size distribution together support particle formation and growth more strongly than a rise in PM mass alone. The cleaner supplied fresh precursors. The smallest interval spans an instrument change at 2.5 nm, and the reported background covers the wider 1.2–10 nm range [[8]](#cleaning "Rosales et al. (2022) · Fig. 2, nonmopping background and aerosol instruments, pp. 11–12 · Size coverage and instrument join."). A direct peak-to-background ratio would mix different intervals. Check detection limits, incoming particles and growth from below the measured range. Repeat the movement with water alone and vary the oxidant separately while tracking precursor, products and particle sizes.

### Which measurement would change the answer?

<a id="theory-19.2.2-p7"></a>
For dust we can follow marked grains, and for chemistry we can track precursors, products and particle sizes together. What would rule out storage alone in the original room with clean inflow and no reactions? Label the compound in the material and stop dosing before the flush. Before, during and after airing, sample the label in representative materials, incoming air, room air and exhaust. To check whether ventilation changed at closure, measure [outdoor exchange independently](entry-air-exchange.md#theory-19.1.2-p18) with an inert tracer. Samples at several locations test mixing, and a blank tests for delayed release from sampling lines. Put independent measurements of source output on the same clock as window openings, activities, temperature and humidity.

<a id="theory-19.2.2-p8"></a>
Scale the material samples by the areas and depths they represent. In the first hour the store must lose **137.4 µg on balance** to supply the 65.7 µg gain in air and 71.7 µg lost through exhaust. Allow for uncertainty in the available stock and in the mass required. Storage alone fails if the upper bound on available mass falls below the minimum needed to cover the air gain and exhaust. A wipe that misses porous material leaves the question open.

<a id="theory-19.2.2-p11"></a>
Could a 300 µg store explain that first hour? It holds enough mass, but at the assumed rates it releases only 75 µg/h initially. Uptake and exhaust together remove 150 µg/h. The concentration would fall from the start, as the [600 µg threshold](#theory-19.2.1-p8) predicts. The mass budget needs no exchange coefficients. The threshold does. In a real room, measure the initial release and removal rates to test whether release can outpace removal. Even with enough mass and a fast enough release, check for actual depletion and measure fresh input independently.

<a id="theory-19.2.2-p9"></a>
> A rebound tells us that supply to air exceeded removal during the rise. Even an exact vapor record can hide opposite changes in stored mass. For dust, trace the grains. For a reaction product, follow its chemistry and size distribution before attributing a count increase to new particles.

<a id="theory-19.2.2-p10"></a>
We treated the room as the only indoor volume. What if the flush cleared this room while [another stayed loaded with dust](recirculation-connected-rooms.md#theory-19.3-p1)? Could [a shared return duct](recirculation-connected-rooms.md#theory-19.3.1-p6) deliver the same delayed supply?

[Part IV opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="indoor-chemistry"></a>
[1] National Academies of Sciences, Engineering, and Medicine (2022). [Why Indoor Chemistry Matters](https://doi.org/10.17226/26228). National Academies Press, prepublication pagination, ch. 3, pp. 60–65 and ch. 4, p. 83, text before Box 4-1 and the box.
[Return to the flush](#theory-19.2.1-p1), [capacity](#theory-19.2.1-p23) and [surface chemistry](#theory-19.2.2-p1).

<a id="chamber-transfer"></a>
[2] Rami Alfarra et al. (2023). [Physical and Chemical Characterization of the Chamber](https://doi.org/10.1007/978-3-031-22277-1_2). In Doussin et al., eds., *A Practical Guide to Atmospheric Simulation Chambers*, Springer, §2.4, pp. 91–92, Eq. 2.4.2 and Fig. 2.8.
[Return to reversible exchange](#theory-19.2.1-p3) and [area scaling](#theory-19.2.1-p22).

<a id="casa"></a>
[3] Jienan Li et al. (2023). [The persistence of smoke VOCs indoors: Partitioning, surface cleaning, and air cleaning in a smoke-contaminated house](https://doi.org/10.1126/sciadv.adh8263). *Science Advances* 9, eadh8263. [Fig. 3A and discussion, p. 6](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=936387#page=6), methods p. 8 and [supplement S1, item 4, p. 4](https://pmc-oa-opendata.s3.amazonaws.com/PMC10575580.1/sciadv.adh8263_sm.pdf#page=4).
[Return to the intervention](#theory-19.2.1-p24) and [sensor response](#theory-19.2.1-p25).

<a id="casa-data"></a>
[4] Jienan Li (2023). [The persistence of smoke VOCs indoors: partitioning, surface cleaning, and air cleaning in a smoke-contaminated house](https://doi.org/10.17605/OSF.IO/HYMEK). OSF, data and code. [Data_folder.zip](https://osf.io/uvzby/), readme item 04 and `Data_folder/04_Figure_3A.csv`. For first-floor temperature use the final `Time` and `F1_Temps_avg` pair in file 14 (45 readings per window). For April 7, 2022, convert each signal’s seconds from January 1, 1904, local midnight. Average finite values within each occupied second, then average those seconds from 15:45 to 16:30 and 17:45 to 18:30, excluding each end time.
[Return to the window comparison](#theory-19.2.1-p26).

<a id="classroom"></a>
[5] Sunghee Cho et al. (2021). [Study on Characteristics of Particulate Matter Resuspension in School Classroom through Experiments Using a Simulation Chamber: Influence of Humidity](https://doi.org/10.3390/ijerph18062856). *International Journal of Environmental Research and Public Health* 18, 2856, [§§3.1, 3.3.1–3.3.3 and 4.1, Tables 5–6 and Figs. 4–6](https://www.mdpi.com/1660-4601/18/6/2856).
[Return to the walk](#theory-19.2.1-p28).

<a id="partition"></a>
[6] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed., Wiley, [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §14.4.1, pp. 590–591, Eqs. 14.39–43 and Fig. 14.11, and §13.2, p. 543, Eq. 13.28.
[Return to the particle fraction](#theory-19.2.2-p2) and [growth across a size edge](#theory-19.2.2-p4).

<a id="cooking"></a>
[7] Catherine G. Masoud et al. (2022). [Molecular composition and gas-particle partitioning of indoor cooking aerosol: Insights from a FIGAERO-CIMS and kinetic aerosol modeling](https://doi.org/10.1080/02786826.2022.2133593). *Aerosol Science and Technology* 56, 1156–1173, §2.2 and §2.3, Eq. 3, pp. 1158–1159 and §3.2.1, Fig. 5, pp. 1163–1166.
[Return to the cooking intervals](#theory-19.2.2-p3).

<a id="cleaning"></a>
[8] Colleen Marciel F. Rosales et al. (2022). [Chemistry and human exposure implications of secondary organic aerosol production from indoor terpene ozonolysis](https://doi.org/10.1126/sciadv.abj9156). *Science Advances* 8, eabj9156, [Figs. 2–3 and background, pp. 2–6, protocol and instruments, pp. 11–12](https://pmc-oa-opendata.s3.amazonaws.com/PMC8880786.1/PMC8880786.1.pdf).
[Return to the cleaning events](#theory-19.2.2-p5) and [size coverage](#theory-19.2.2-p6).
