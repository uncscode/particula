---
theorySection: true
theorySymbols:
  N: local-molecular-number-density@theory-2.3.1-p6
  k: local-rate-coefficient@theory-2.3.1-p6
  J: local-branch-photolysis-frequency@theory-2.3.1-p6
  x: local-amount-fraction@theory-2.3.2-p4
  a: local-ozone-oxidation-frequency@theory-2.3.2-p4
  b: local-peroxy-oxidation-frequency@theory-2.3.2-p4
  S: local-prescribed-ozone-sink@theory-2.3.2-p23
  t: local-elapsed-time@theory-2.3.1-p6
description: Follow the ozone that NO consumes, count whether each reaction cycle returns, destroys or adds ozone, and find why the same nitrogen oxides can give opposite answers.
---

# 2.3 Tropospheric and stratospheric ozone chemistry

<a id="theory-2.3"></a>
<a id="theory-2.3-fig1"></a>
![NO takes an oxygen atom from ozone and becomes NO₂. Two arrows lead away from the NO₂. On the left, a free oxygen atom reacts with NO₂ and only a dashed ozone outline remains, marked as lost. On the right, sunlight splits NO₂ and a solid ozone molecule returns.](../../images/ozone-chemistry/toc.svg)

<a id="theory-2.3-p1"></a>
When sunlight splits nitrogen dioxide (NO₂), it leaves nitric oxide (NO) and an oxygen atom, as we saw in [§2.2](actinic-flux.md#theory-2.2.3-p17). The atom usually joins O₂ to make ozone (O₃). But did NO just use up an ozone molecule to make that NO₂? If so, we have only replaced what we lost. High in the atmosphere even that can fail, because a loose oxygen atom sometimes reaches the NO₂ before light does. Now take two model parcels near the ground with the same background amounts of ozone and of hydroperoxyl (HO₂), a gas that can also turn NO into NO₂. Other reactions remove ozone equally fast in both. Each parcel has 60 parts per trillion (ppt) of NO and NO₂ combined, yet sunlight splits NO₂ twice as fast in one. Once NO and NO₂ have settled into balance, ozone is changing at **+36.0 ppt per hour** in brighter light and **−21.6 ppt per hour** in dimmer light. To explain the signs, follow the NO₂ both backward and forward.

## Knowledge graph

<a id="theory-2.3-fig2"></a>
![The upper panel counts changes in ozone plus free oxygen atoms. NO₂ made from ozone and NO gives minus two if an oxygen atom takes it, as in the upper stratosphere, and zero if sunlight splits it, as also happens in the troposphere. NO₂ made from HO₂ and NO gives minus one or plus one before counting any ozone used to make HO₂. In the lower panel, cold polar surfaces release Cl₂ without consuming ozone. The sunlit ClO dimer cycle then removes two ozone molecules per turn without free oxygen atoms. Cooling slows overall loss aloft but adds polar surfaces. Sunlight forms ozone from NO₂ but drives polar loss. NO₂ can store ClO as ClONO₂.](../../images/ozone-chemistry/graph.svg)

<a id="theory-2.3-p2"></a>
The map spans two layers of air. We live in the *troposphere*, the layer next to the ground. The *stratosphere* lies above it. The boundary between them, the *tropopause*, averages about 8 km up over the poles and 16 km over the equator, as we saw in [§1.5](../thermodynamics/atmospheric-structure.md#theory-1.5.1-p15). In the upper box, count one for each ozone molecule and one for each free oxygen atom. Open symbols show what disappears and filled symbols show what forms. Read across the first row, where NO used one ozone to make NO₂. If an oxygen atom reacts with that NO₂, we lose both the ozone and the atom (−2). If sunlight splits it, the ozone returns (0).

<a id="theory-2.3-p3"></a>
In the second row the hydroperoxyl radical supplies the oxygen that NO needs. A radical has an unpaired electron. The same two paths now cost one atom (−1) or add one ozone (+1). The map asks where the HO₂ came from because making it may already have cost us an ozone.

<a id="theory-2.3-p4"></a>
Solid arrows show what helps air keep or gain ozone. Two point up to the NO₂ paths. Cooling slows overall gas-phase loss high in the stratosphere, and sunlight forms ozone. Two dashed arrows point down to polar chlorine, where cooling adds surfaces and sunlight drives ozone loss. The solid arrow down the center shows how NO₂ already in the polar air can slow that loss by storing chlorine monoxide (ClO) as chlorine nitrate (ClONO₂). [§2.3.3](#theory-2.3.3) introduces the chlorine species and explains that link. Before we count any loss, where does the first ozone come from?

<a id="theory-2.3.1"></a>
## 2.3.1 Stratospheric production and loss cycles

<a id="theory-2.3.1-p1"></a>
High in the stratosphere, ultraviolet light at wavelengths shorter than 242 nm can split O₂. Each atom then joins another O₂, with a third molecule M carrying away the excess energy [[1]](#sp "Seinfeld & Pandis (2016) · §5.1, p. 122 · Photolysis of O₂ below 242 nm and formation of ozone with a third body.").

<a id="theory-2.3.1-eq1"></a>
[Equation 2.3.1.1](#theory-2.3.1-eq1) · New ozone from O₂

$$
\begin{aligned}
\text{O}_2+\text{light}&\rightarrow2\,\text{O},\\
\text{O}+\text{O}_2+\text{M}&\rightarrow\text{O}_3+\text{M}.
\end{aligned}
$$

<a id="theory-2.3.1-p2"></a>
Sunlight splits ozone too, but the atom it frees usually meets O₂ and makes ozone again. Counting each split as a lasting loss would miss that return. We met this problem in [§2.1.2](reaction-kinetics.md#theory-2.1.2-p2) and solved it by following a family. Here the family is **odd oxygen**, the sum of O and O₃. Exchange between the two leaves the sum alone. A reaction such as O + O₃ → 2 O₂ lowers it by two [[1]](#sp "Seinfeld & Pandis (2016) · §5.1, pp. 122–125, Eq. 5.9 · Ozone photolysis conserves odd oxygen, and O + O₃ removes two.").

### Does NO destroy ozone?

<a id="theory-2.3.1-p3"></a>
Now add one NO molecule and follow it. It takes an oxygen atom from ozone and becomes NO₂. In daylight that NO₂ may split, as it did at the end of §2.2 [[1]](#sp "Seinfeld & Pandis (2016) · §5.2.2, pp. 131–132 · NO₂ photolysis returns the ozone consumed by NO.").

<a id="theory-2.3.1-eq2"></a>
[Equation 2.3.1.2](#theory-2.3.1-eq2) · The ozone comes back

$$
\begin{aligned}
\text{NO}+\text{O}_3&\rightarrow\text{NO}_2+\text{O}_2,\\
\text{NO}_2+\text{light}&\rightarrow\text{NO}+\text{O},\\
\text{O}+\text{O}_2+\text{M}&\rightarrow\text{O}_3+\text{M}.
\end{aligned}
$$

<a id="theory-2.3.1-p4"></a>
Add the three lines and every molecule cancels. One ozone was borrowed and one was returned. This is a *null cycle*. In the upper stratosphere, though, free oxygen atoms are common enough that one sometimes reaches the NO₂ before a photon does [[1]](#sp "Seinfeld & Pandis (2016) · §5.2.2, pp. 131 and 133 · NOx cycle 1, its net reaction and why it works best in the upper stratosphere.").

<a id="theory-2.3.1-eq3"></a>
[Equation 2.3.1.3](#theory-2.3.1-eq3) · The ozone is lost

$$
\begin{aligned}
\text{NO}+\text{O}_3&\rightarrow\text{NO}_2+\text{O}_2,\\
\text{NO}_2+\text{O}&\rightarrow\text{NO}+\text{O}_2,\\
\text{net}\quad\text{O}_3+\text{O}&\rightarrow2\,\text{O}_2.
\end{aligned}
$$

<a id="theory-2.3.1-p5"></a>
Two odd oxygens disappear and our NO is back where it started, ready to go again. A substance that speeds up a reaction and is regenerated by it is a *catalyst*. That is how a trace of NO can remove far more ozone than there is NO. The first step is the same in both cycles, so seeing NO react with ozone cannot tell us which one we are in.

<a id="theory-2.3.1-p6"></a>
Both cycles can run side by side. Suppose NO makes ten trips to NO₂, light splits nine and an oxygen atom takes the tenth. Nine trips change nothing and one removes two odd oxygens. In general, light splits each NO₂ with the frequency $J$ in s⁻¹ from §2.2. Let $N$ be a molecular number density in m⁻³, with the species as a subscript, and let $k$ be the rate coefficient of NO₂ + O in m³ s⁻¹. Oxygen atoms then take each NO₂ with frequency $kN_\text{O}$. Let $t$ be time in seconds. For these two cycles alone, when NO₂ is steady, odd oxygen changes at the rate [[1]](#sp "Seinfeld & Pandis (2016) · §5.2.2, pp. 132–133, Eqs. 5.20–5.22 · Odd oxygen loss is twice the NO₂ + O rate.")

<a id="theory-2.3.1-eq4"></a>
[Equation 2.3.1.4](#theory-2.3.1-eq4)

$$
\frac{d}{dt}(N_\text{O}+N_{\text{O}_3})
=-2kN_\text{O}N_{\text{NO}_2}.
$$

<details class="theory-proof">
<summary>Show full derivation · Why the light cancels (Equation 2.3.1.5)</summary>

<a id="theory-2.3.1-p7"></a>
Consider only the reactions in [Equation 2.3.1.2](#theory-2.3.1-eq2) and [Equation 2.3.1.3](#theory-2.3.1-eq3). Call the rate of NO + O₃ “taken” and the rate of O + O₂ + M “formed”, both in m⁻³ s⁻¹. Write one balance for each species.

<a id="theory-2.3.1-eq5" tabindex="-1"></a>
[Equation 2.3.1.5](#theory-2.3.1-eq5) · Three balances

$$
\begin{aligned}
\frac{dN_{\text{O}_3}}{dt}&=\text{formed}-\text{taken},\\
\frac{dN_\text{O}}{dt}&=JN_{\text{NO}_2}-\text{formed}\\
&\quad-kN_\text{O}N_{\text{NO}_2},\\
\frac{dN_{\text{NO}_2}}{dt}&=\text{taken}-JN_{\text{NO}_2}\\
&\quad-kN_\text{O}N_{\text{NO}_2}.
\end{aligned}
$$

<a id="theory-2.3.1-p8"></a>
Add all three. The taken, formed and light terms cancel, and $-2kN_\text{O}N_{\text{NO}_2}$ remains. That sum includes NO₂ and holds at every instant. If NO₂ is steady its own rate of change is zero, which gives [Equation 2.3.1.4](#theory-2.3.1-eq4). For fixed light and oxygen atom density, the share of NO₂ that reacts with O is $kN_\text{O}/(J+kN_\text{O})$. With $J=9kN_\text{O}$ it is one in ten, as in our example. Without oxygen atoms it is zero.

</details>

<a id="theory-2.3.1-p9"></a>
The photolysis frequency $J$ is absent from [Equation 2.3.1.4](#theory-2.3.1-eq4). Light still matters because it affects the amounts of both NO₂ and atomic oxygen.

<a id="theory-2.3.1-p10"></a>
Other catalysts, including the hydroxyl radical (OH) and chlorine atoms, run similar loops. In one set of estimates for 35°N in September, nitrogen oxides led ozone loss from about 20 to 40 km, with the family of OH and HO₂ ahead above and below that range [[1]](#sp "Seinfeld & Pandis (2016) · Fig. 5.29, pp. 162–164 · Estimated loss by catalytic family against altitude at 35°N in September."). Near the ground, free oxygen atoms are usually too scarce to compete with daylight for NO₂. In the two paths we have followed, that favors the return of ozone. Then how does air near the ground ever gain ozone?

<a id="theory-2.3.2"></a>
## 2.3.2 Tropospheric ozone and nitrogen oxides

<a id="theory-2.3.2-p1"></a>
The air above absorbs nearly all sunlight below about 290 nm, so direct sunlight scarcely splits O₂ in the troposphere [[1]](#sp "Seinfeld & Pandis (2016) · p. 114 · Sunlight below about 290 nm does not reach the troposphere."). One way to gain ozone is to convert NO to NO₂ without spending an ozone. HO₂ can do that. It hands an oxygen atom to NO, and then sunlight and O₂ finish the job as before [[1]](#sp "Seinfeld & Pandis (2016) · §6.3, p. 182, Eq. 6.9, and p. 188 · HO₂ + NO as the source of new ozone, and the net reaction of CO oxidation.").

<a id="theory-2.3.2-eq1"></a>
[Equation 2.3.2.1](#theory-2.3.2-eq1) · One new ozone

$$
\begin{aligned}
&\text{HO}_2+\text{NO}\rightarrow\text{OH}+\text{NO}_2,\\
&\text{NO}_2+\text{light}\rightarrow\text{NO}+\text{O},\\
&\text{O}+\text{O}_2+\text{M}\rightarrow\text{O}_3+\text{M},\\
&\text{CO}+\text{OH}+\text{O}_2\rightarrow\text{CO}_2+\text{HO}_2,\\
&\text{net}\quad\text{CO}+2\,\text{O}_2\rightarrow\text{CO}_2+\text{O}_3.
\end{aligned}
$$

<a id="theory-2.3.2-p2"></a>
The fourth line sums the steps that rebuild HO₂ from OH, carbon monoxide (CO) and O₂. NO, HO₂ and OH all return, while CO is used up. One ozone per CO is an upper limit for this path. Other reactions can interrupt it. Organic gases can supply peroxy radicals, carbon-bearing relatives of HO₂ that can also pass an oxygen atom to NO.

<a id="theory-2.3.2-p25"></a>
Where the HO₂ comes from decides the count. In the lower stratosphere OH mostly turns back into HO₂ by taking an oxygen atom from ozone, while in the upper troposphere it mostly reacts with CO [[1]](#sp "Seinfeld & Pandis (2016) · p. 199 · Main routes from OH to HO₂ on either side of the tropopause."). With ozone in that role, the loop that ends in a new ozone began by spending one, and the total is zero again. That earlier loss would lower both counts in the second row of the map by one.

<a id="theory-2.3.2-p3"></a>
HO₂ can also meet ozone directly, in HO₂ + O₃ → OH + 2 O₂. That destroys one ozone [[1]](#sp "Seinfeld & Pandis (2016) · p. 195 · HO₂ + O₃ as a loss of ozone at low NO."). Another loss begins when light splits ozone into an energetic oxygen atom that reacts with water vapor [[1]](#sp "Seinfeld & Pandis (2016) · p. 177 · Excited oxygen atoms react with water vapor or return to ozone."). Whether a parcel gains ozone depends on whether HO₂ finds enough NO to outrun these losses. How much is enough?

### Put numbers on the two parcels

<a id="theory-2.3.2-p4"></a>
Go back to our synthetic parcels near the ground and hold the air density fixed. Let $x$ be an amount fraction in ppt, the number of molecules of the named gas per trillion air molecules. NOₓ means NO plus NO₂, so $x_{\text{NO}_x}=60$ ppt. Each NO reacts with ozone at frequency $a=0.014$ s⁻¹ and with HO₂ at $b=0.002$ s⁻¹. These frequencies already contain the background amounts of ozone and HO₂, which we set equal in the two parcels. For scale, picture 30,000 ppt of ozone and 10 ppt of HO₂, chosen only for illustration. We ask how fast chemistry would start to change ozone from its background. That rate is the **net ozone tendency**. Like a speedometer reading, its value in ppt per hour describes one instant. It does not predict the ozone an hour later. While NO₂ settles we keep $a$ and $b$ fixed. That assumes ozone changes little compared with its background and that other reactions replace the HO₂ that NO uses.

<a id="theory-2.3.2-p23"></a>
The brighter parcel has $J=0.008$ s⁻¹, close to the noon value that closed §2.2, and the dimmer one has 0.004 s⁻¹. A *sink* is anything that removes ozone. We put every other ozone loss, including any ozone spent making HO₂, into one prescribed sink, $S=108$ ppt per hour, or 0.030 ppt s⁻¹. We keep $S$ the same in both parcels to isolate what light does to NO₂. In real air it would change too.

<a id="theory-2.3.2-p5"></a>
In the stratosphere we counted O and O₃ together. Here each free oxygen atom makes ozone almost immediately, so O holds too little to matter in the sum. NO₂ does matter, because NO and light keep trading ozone for NO₂ and back. To cancel that exchange, follow **O₃ + NO₂**. Once NO₂ is steady it adds nothing to the rate of change, and the two sums give the same answer. Write a balance for each gas and add them.

<a id="theory-2.3.2-eq2"></a>
[Equation 2.3.2.2](#theory-2.3.2-eq2) · Balances for NO₂ and ozone

$$
\begin{aligned}
\frac{dx_{\text{NO}_2}}{dt}&=(a+b)x_\text{NO}\\
&\quad-Jx_{\text{NO}_2},\\
\frac{dx_{\text{O}_3}}{dt}&=Jx_{\text{NO}_2}\\
&\quad-ax_\text{NO}-S.
\end{aligned}
$$

<a id="theory-2.3.2-eq3"></a>
[Equation 2.3.2.3](#theory-2.3.2-eq3) · Only the HO₂ route adds ozone

$$
\frac{d}{dt}(x_{\text{O}_3}+x_{\text{NO}_2})
=bx_\text{NO}-S.
$$

<a id="theory-2.3.2-p6"></a>
The sum treats each NO₂ as an ozone in waiting. That suits the troposphere, where light will usually turn it back. The terms containing $a$ and $J$ cancel when we add the balances. What remains is NO meeting HO₂, minus the sink. The result looks as if light no longer matters, but light decides how much of the NOₓ is NO. Leave each parcel in its own light for several minutes and NO₂ settles. Setting its balance to zero gives $(a+b)x_\text{NO}=J(x_{\text{NO}_x}-x_\text{NO})$. Collect the NO terms to find

<a id="theory-2.3.2-eq4"></a>
[Equation 2.3.2.4](#theory-2.3.2-eq4)

$$
x_\text{NO}=\frac{J}{J+a+b}\,x_{\text{NO}_x}.
$$

<a id="theory-2.3.2-p7"></a>
One third of the NOₓ is NO in the brighter parcel and one fifth in the dimmer. To fill in the budget, multiply each frequency by the gas it acts on. Ozone from NO₂ is $J$ times NO₂. Ozone taken by NO is $a$ times NO, and new ozone is $b$ times NO. Each product is in ppt s⁻¹, so multiply by 3600 s per hour.

| At 60 ppt NOₓ | Brighter | Dimmer |
| --- | ---: | ---: |
| $J$ (s⁻¹) | 0.008 | 0.004 |
| NO (ppt) | 20 | 12 |
| NO₂ (ppt) | 40 | 48 |
| Ozone from NO₂ (ppt/h) | 1152.0 | 691.2 |
| Ozone taken by NO (ppt/h) | 1008.0 | 604.8 |
| New ozone (ppt/h) | 144.0 | 86.4 |
| Prescribed sink (ppt/h) | 108.0 | 108.0 |
| Net ozone tendency (ppt/h) | +36.0 | −21.6 |

<a id="theory-2.3.2-p8"></a>
In both parcels seven of every eight ozone molecules made from NO₂ replace one that NO has just taken. Only the eighth is new. Counting all 1152 ppt per hour as new ozone would overstate production eightfold. With NO₂ steady, ozone alone and the sum change at the same rate, so the last row describes both. Halving $J$ cuts new ozone by 40%, enough to drop it below the sink we fixed. Dimmer light would also weaken losses that begin when light splits ozone. If the sink fell below 86.4 ppt per hour while HO₂ stayed the same, the dimmer parcel would gain ozone too.

### Is 60 ppt enough?

<a id="theory-2.3.2-p9"></a>
Set [Equation 2.3.2.3](#theory-2.3.2-eq3) to zero to find the break-even amount of NO, $S/b$. In matching units that is 0.030 ppt s⁻¹ divided by 0.002 s⁻¹. Then use [Equation 2.3.2.4](#theory-2.3.2-eq4) to convert it to NOₓ.

<a id="theory-2.3.2-eq5"></a>
[Equation 2.3.2.5](#theory-2.3.2-eq5) · Break-even NO and NOₓ

$$
\begin{aligned}
x_\text{NO}&=\frac{S}{b}=15\ \text{ppt},\\
x_{\text{NO}_x}&=\frac{S}{b}\,\frac{J+a+b}{J}.
\end{aligned}
$$

<a id="theory-2.3.2-p10"></a>
Both parcels break even at **15 ppt of NO**. In NOₓ that is **45 ppt** in brighter light and **75 ppt** in dimmer light. Our 60 ppt lies between them, which is why the signs differ. An instrument that reports only NOₓ would call the parcels identical. The code checks the two crossings and the point between them.

```python
ozone_frequency = 0.014  # NO + O3, 1/s
peroxy_frequency = 0.002  # NO + HO2, 1/s
ozone_sink = 108  # ppt/h
oxidation_frequency = ozone_frequency + peroxy_frequency

print("J (1/s)  NOx  NO (ppt)  net (ppt/h)")
for photolysis_frequency in (0.008, 0.004):
    for total_nox in (45, 60, 75):  # ppt
        nitric_oxide_fraction = photolysis_frequency / (
            oxidation_frequency + photolysis_frequency
        )
        nitric_oxide = nitric_oxide_fraction * total_nox
        ozone_production = 3600 * peroxy_frequency * nitric_oxide
        net_tendency = ozone_production - ozone_sink
        print(
            f"{photolysis_frequency:.3f}  {total_nox:5d}"
            f"  {nitric_oxide:8.1f}  {net_tendency:+11.1f}"
        )
```

```text
J (1/s)  NOx  NO (ppt)  net (ppt/h)
0.008     45      15.0         +0.0
0.008     60      20.0        +36.0
0.008     75      25.0        +72.0
0.004     45       9.0        -43.2
0.004     60      12.0        -21.6
0.004     75      15.0         +0.0
```

<a id="theory-2.3.2-fig1"></a>
![Net ozone tendency against total NOₓ from 0 to 120 ppt. Two straight lines start together at minus 108 ppt per hour. The solid line for the brighter parcel crosses zero at 45 ppt and reaches plus 36.0 at 60 ppt. The dashed line for the dimmer parcel is at minus 21.6 at 60 ppt and crosses zero at 75 ppt.](../../images/ozone-chemistry/response.svg)

[**Figure 2.3.2.1.**](#theory-2.3.2-fig1) Net ozone tendency, the rate at which ozone changes at one instant, in the synthetic parcels. NO₂ is steady at each point. The solid line with circles has $J=0.008$ s⁻¹ and the dashed line with squares has 0.004 s⁻¹. Both use the same background ozone and HO₂ and the same sink. Filled markers show 60 ppt of NOₓ, where the signs differ. Open markers show break-even, at 15 ppt of NO on both lines.

<a id="theory-2.3.2-p11"></a>
Each line is straight because $a$, $b$, $J$ and $S$ stay fixed along it. In polluted air, NO₂ also captures OH to make nitric acid, HNO₃, which leaves less HO₂. Adding NOₓ can then *lower* ozone production [[1]](#sp "Seinfeld & Pandis (2016) · p. 184, Eq. 6.20 · Ozone production falls with NO₂ in the high-NOx limit."). So don’t extend these lines to a city street, and don’t carry 45 or 75 ppt into real air. Both numbers depend on the frequencies and sink we chose.

### What happens when a cloud passes?

<a id="theory-2.3.2-p12"></a>
The dimmer parcel had time to settle. Suppose we halve $J$ in the brighter parcel in an instant and change nothing else. For a moment the parcel still has 20 ppt of NO and 40 ppt of NO₂. Ozone alone goes from gaining 36 ppt per hour to losing **540**, a change of 576. NO₂ was steady and now rises at that same 576 ppt per hour, so the sum is still *gaining* 36.

<details class="theory-proof">
<summary>Show full derivation · From one steady state to the other (Equation 2.3.2.6)</summary>

<a id="theory-2.3.2-p13"></a>
Right after the switch, put $J=0.004$ s⁻¹ with the old amounts into [Equation 2.3.2.2](#theory-2.3.2-eq2). Light now makes 0.160 ppt s⁻¹ of ozone from NO₂, while NO takes 0.280 and the sink takes 0.030. The total is −0.150 ppt s⁻¹, or −540 ppt per hour. NO₂ gains 0.320 and loses 0.160 ppt s⁻¹, or +576 ppt per hour. Since NO and NO₂ always add to 60 ppt, the first balance becomes an equation for NO alone. With $t$ counted from the switch, its solution approaches 12 ppt with a response time of $1/(J+a+b)=50$ s.

<a id="theory-2.3.2-eq6" tabindex="-1"></a>
[Equation 2.3.2.6](#theory-2.3.2-eq6) · NO after the switch, in ppt

$$
\begin{aligned}
\frac{dx_\text{NO}}{dt}&=Jx_{\text{NO}_x}\\
&\quad-(J+a+b)x_\text{NO},\\
x_\text{NO}&=12+8\,e^{-t/(50\ \text{s})}.
\end{aligned}
$$

<a id="theory-2.3.2-p14"></a>
At $t=0$ this gives 20 ppt, as it should. The sum of ozone and NO₂ keeps growing until NO falls to 15 ppt. That takes $50\ln(8/3)\approx49$ s. At that crossing ozone alone is still falling at 216 ppt per hour, exactly offset by rising NO₂. As NO approaches 12 ppt, the rates for ozone and for the sum both approach −21.6 ppt per hour.

</details>

<a id="theory-2.3.2-p15"></a>
As NO₂ builds up, NO falls from 20 toward 12 ppt with a response time of $1/(J+a+b)=50$ s. Reaching break-even at 15 ppt covers 5 of those 8 ppt and takes about one response time. The sum therefore starts to fall about 49 s after the light dims. An ozone monitor alone would miss the delay. Measure NO₂ alongside ozone and add their rates of change to test for redistribution. In real air, a passing cloud may also change HO₂ and the sink, and wind can bring in different air.

### Change the air and predict

<a id="theory-2.3.2-p16"></a>
Try two changes at 60 ppt of NOₓ, one at a time, and let NO₂ settle. First, double the HO₂ in the dimmer parcel, so $b=0.004$ s⁻¹. Second, return to the brighter parcel and double its background ozone, so $a=0.028$ s⁻¹. Keep $S$ at 108 ppt per hour. Which way does each net ozone tendency move?

<a id="theory-2.3.2-p17"></a>
Extra HO₂ lifts the dimmer parcel from −21.6 to **+49.1** ppt per hour. NO slips from 12 to 10.9 ppt, but each NO now meets HO₂ twice as often. Doubling $b$ halves the break-even $S/b$ to 7.5 ppt of NO, so 10.9 is enough. Extra ozone takes the brighter parcel from +36.0 to **−17.1**. Here $b$ is unchanged and break-even stays at 15 ppt, but more NO is tied up as NO₂ and only 12.6 ppt remains. Neither change touched the light or the NOₓ. We also held $S$ fixed. In real air, extra HO₂ would destroy more ozone through HO₂ + O₃. If that added 49.1 ppt per hour to the sink, the net ozone tendency would be zero.

<details class="theory-proof">
<summary>Show a worked check · The same budget in Particula (Equation 2.3.2.7)</summary>

<a id="theory-2.3.2-p18"></a>
You can build this budget with Particula’s [custom reaction mechanisms](../../guide/processes/gas-chemistry.md#write-and-bind-a-mechanism). Enter three reactions with constant rates in s⁻¹. The third combines the splitting of NO₂ with the prompt formation of ozone.

<a id="theory-2.3.2-eq7" tabindex="-1"></a>
[Equation 2.3.2.7](#theory-2.3.2-eq7) · Three reactions, with frequencies $a$, $b$ and $J$

$$
\begin{aligned}
\text{NO}+\text{O}_3&\rightarrow\text{NO}_2+\text{O}_2,\\
\text{NO}+\text{HO}_2&\rightarrow\text{NO}_2+\text{OH},\\
\text{NO}_2+\text{O}_2&\rightarrow\text{NO}+\text{O}_3.
\end{aligned}
$$

<a id="theory-2.3.2-p19"></a>
Set the reaction order of O₃, HO₂ and O₂ to zero in the line where each is consumed, since $a$ and $b$ already include the background ozone and HO₂. Multiplying by either gas again would count it twice. The frequency $J$ depends on the light, and we assume enough O₂ to turn every released atom into ozone. Give $J$ as a `constant` rate. Particula reserves its `photolysis` rate type for one [isolated NO₂ box](../../guide/processes/gas-chemistry.md#run-an-isolated-photolysis-box).

<a id="theory-2.3.2-p24"></a>
The mechanism takes amounts in mol m⁻³. Air at 298 K and 101,325 Pa holds about 40.9 mol m⁻³, so multiply each amount in ppt by 10⁻¹² and by that density. Take NO and NO₂ from [Equation 2.3.2.4](#theory-2.3.2-eq4), which gives 20 and 40 ppt in the brighter parcel. Enter 30,000 ppt of O₃, 10 ppt of HO₂, 0.21 × 10¹² ppt of O₂ and no OH. These positive backgrounds are illustrative. At order zero they do not affect the rates, and $a$, $b$ and $J$ were not derived from them. Evaluate the rates once and add the tendencies of O₃ and NO₂, in mol m⁻³ s⁻¹. Divide by the density of air, multiply by 10¹² and by 3600 to get ppt per hour, then subtract the prescribed 108 ppt per hour outside the mechanism.

<a id="theory-2.3.2-p20"></a>
In Particula 0.5.0 on the CPU, this gave +36.0 and −21.6 ppt per hour at 60 ppt. It matched the formula at every whole ppt from 0 to 120 for both parcels, to within 10⁻¹² ppt per hour. That checks our bookkeeping. It says nothing about whether the four inputs suit a real place.

</details>

### Can the amount of ozone reveal its production rate?

<a id="theory-2.3.2-p21"></a>
No. An amount alone cannot tell us how quickly ozone forms and disappears. One group of global models counts production throughout the troposphere much as we did, by adding up the NO converted to NO₂ by HO₂ and organic peroxy radicals. That leaves the NO + O₃ cycle outside the total [[2]](#griffiths "Griffiths et al. (2021) · p. 4200 · Reactions counted as chemical production and loss. Excluding the null cycle is our reading of that list."). For 1995–2004, the four models reporting both rates put production at about 4000 to 5300 teragrams (Tg) of ozone per year and chemical loss at 3600 to 4500 Tg per year [[2]](#griffiths "Griffiths et al. (2021) · p. 4205, Table 1 · Means for 1995–2004 from the four models that report both production and loss."). Satellites measure the amount present. One combined estimate is 336 ± 6 Tg for 2018–2022 [[3]](#hubert "Hubert et al. (2026) · §4, pp. 9–10 · Global tropospheric ozone burden with 68% confidence."). Winds also carry ozone in from the stratosphere, and the ground takes it up. Our parcels follow local chemistry alone.

<a id="theory-2.3.2-p22"></a>
We kept the total of NO and NO₂ fixed. Now return to the lower stratosphere. What happens there when another reaction removes NO₂ from that pair?

<a id="theory-2.3.3"></a>
## 2.3.3 Reservoir species and heterogeneous chemistry

<a id="theory-2.3.3-p1"></a>
In the lower stratosphere a chlorine atom, like NO, can take an oxygen atom from ozone. The product is chlorine monoxide (ClO). When ClO meets NO₂, the two can combine into chlorine nitrate, ClONO₂. That leaves less ClO and NO₂ available to continue their cycles. A molecule that stores reactive species in a less reactive form is a **reservoir**. Hydrogen chloride (HCl) holds chlorine in the same way, and nitric acid (HNO₃) holds nitrogen [[1]](#sp "Seinfeld & Pandis (2016) · §5.5, pp. 144–145 · HNO₃, HCl and ClONO₂ as reservoirs, with ClONO₂ storing both NO₂ and ClO."). Forming ClONO₂ makes and destroys no ozone. It changes what can happen later.

<a id="theory-2.3.3-p2"></a>
Now let the polar winter arrive. The Sun stays down and the air cools. Below roughly 195 K, polar stratospheric clouds can form [[4]](#wmo "WMO (2022) · Box 5-2, p. 282 · Approximate threshold for polar stratospheric clouds, and conversion of chlorine on them."). On the surfaces of their particles, the two chlorine reservoirs react with each other. Chemistry that involves more than one phase, here a gas and a particle, is called *heterogeneous* [[1]](#sp "Seinfeld & Pandis (2016) · §5.6.2, p. 150 · Reaction of ClONO₂ with HCl on polar stratospheric cloud particles.").

<a id="theory-2.3.3-eq1"></a>
[Equation 2.3.3.1](#theory-2.3.3-eq1) · Storage and release

$$
\begin{aligned}
&\text{ClO}+\text{NO}_2+\text{M}\\
&\quad\rightarrow\text{ClONO}_2+\text{M},\\
&\text{ClONO}_2+\text{HCl}\\
&\quad\rightarrow\text{Cl}_2+\text{HNO}_3.
\end{aligned}
$$

<a id="theory-2.3.3-p3"></a>
The first reaction happens in the gas. The second takes place on cold particles, where HCl meets gaseous ClONO₂. Look for ozone in the second and you find none. The chlorine leaves as Cl₂ gas and can build up through the dark, while the HNO₃ tends to stay in the particle. This conversion is called chlorine activation. It consumes no ozone.

### What does the returning Sun do?

<a id="theory-2.3.3-p4"></a>
Light splits Cl₂ into chlorine atoms, and each atom takes an ozone to become ClO. In the upper stratosphere an oxygen atom would complete the loop, as it did for NO₂. Free oxygen atoms are scarce in the polar lower stratosphere. Two ClO molecules can join to make Cl₂O₂, the *ClO dimer* on the map. Light splits it into a chlorine atom and a short-lived fragment, ClOO [[1]](#sp "Seinfeld & Pandis (2016) · pp. 147–149 · Scarce oxygen atoms in the polar lower stratosphere and the ClO dimer cycle.") [[5]](#questions "Salawitch et al. (2023) · Q8 and Fig. Q8-2, p. 25 · ClO + ClO and ClO + BrO cycles in sunlit polar air.").

<a id="theory-2.3.3-eq2"></a>
[Equation 2.3.3.2](#theory-2.3.3-eq2) · Loss without oxygen atoms

$$
\begin{aligned}
&2\,(\text{Cl}+\text{O}_3\rightarrow\text{ClO}+\text{O}_2),\\
&\text{ClO}+\text{ClO}+\text{M}\rightarrow\text{Cl}_2\text{O}_2+\text{M},\\
&\text{Cl}_2\text{O}_2+\text{light}\rightarrow\text{Cl}+\text{ClOO},\\
&\text{ClOO}+\text{M}\rightarrow\text{Cl}+\text{O}_2+\text{M},\\
&\text{net}\quad2\,\text{O}_3\rightarrow3\,\text{O}_2.
\end{aligned}
$$

<a id="theory-2.3.3-p5"></a>
Both chlorine atoms return and two ozone molecules are gone. Compare the job sunlight does here with its job in [Equation 2.3.1.2](#theory-2.3.1-eq2). There it freed an oxygen atom that rebuilt ozone. Here it frees chlorine, and the oxygen leaves as O₂. A second cycle pairs ClO with bromine monoxide (BrO) and has the same net result. When ClO is plentiful, these two cycles can destroy up to 2–3% of the ozone per day [[5]](#questions "Salawitch et al. (2023) · Q8, p. 25 · Peak daily loss when ClO is abundant.").

### Why does it stop?

<a id="theory-2.3.3-p6"></a>
Darkness interrupts the dimer cycle by stopping the photolysis of Cl₂O₂. Loss can resume at sunrise if chlorine is still active. Storing the chlorine again slows the loss in another way. NO₂ can do that by tying up ClO as ClONO₂, so the same NO₂ that helped destroy ozone higher up can protect it here. When little ozone remains in very cold air, chlorine can also return mainly to HCl. Cold particles work against this storage, because they can reactivate the chlorine [[4]](#wmo "WMO (2022) · §4.3.2, pp. 240–241 · Reactivation and competing routes back to chlorine reservoirs."). Large particles can fall out of the air mass, carrying HNO₃ with them. That leaves less nitrogen to make the NO₂ that would store ClO, so ClO stays active longer. Once the air is too warm for the clouds, the reservoirs refill and the rapid loss ends [[5]](#questions "Salawitch et al. (2023) · Q9, p. 28 · Falling particles prolong high ClO. Warming ends rapid loss as ClONO₂ and HCl re-form.").

<a id="theory-2.3.3-p7"></a>
Like sunlight and NO₂, cooling can favor either ozone retention or ozone loss. In the middle and upper stratosphere it generally slows gas-phase loss overall, so ozone tends to increase. Individual reactions can respond differently. In the polar lower stratosphere, cooling below the cloud threshold supplies the surfaces that free chlorine [[4]](#wmo "WMO (2022) · Box 5-2, p. 282 · Opposing effects of cooling on gas-phase loss and polar chlorine activation."). Cold alone is not enough there. Severe, sustained polar loss also needs reactive chlorine and bromine, sunlight and air that stays isolated over the pole [[5]](#questions "Salawitch et al. (2023) · Q9, p. 26 · Conditions required for severe polar ozone loss."). Warming the air later stops new activation, but it does not bring back the ozone already destroyed.

> Ask what made NO₂ and what used it up. In the two paths we followed, sunlight can return the ozone that NO consumed, while an oxygen atom in the upper stratosphere can complete a loss cycle. When HO₂ supplies the oxygen without first spending ozone, sunlight can add ozone. In our tropospheric parcels, with background ozone, HO₂ and the sink held fixed, that gain balances the sink at 15 ppt of NO. The light determines whether that takes 45 or 75 ppt of NOₓ. At 60 ppt, ozone therefore gains 36.0 ppt per hour in the brighter parcel and loses 21.6 in the dimmer one. Over the winter pole, cold particles release chlorine from storage. When sunlight returns, the chlorine cycle can remove two ozone molecules per turn without any free oxygen atoms.

<a id="theory-2.3.3-p8"></a>
The ozone we observe also depends on winds and on how fast gases react on particles. Return to the cycle that made new ozone. There OH attacked CO, leaving CO₂. What happens when OH attacks a larger organic molecule or sulfur dioxide instead? [Section 2.4](oxidation-precursors.md#theory-2.4) follows the products to see which stay in the gas and which can become part of a particle.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). P. 114, §5.1, pp. 122–125, §5.2.2, pp. 131–133, Eqs. 5.20–5.22, §5.5, pp. 144–145, pp. 147–149, §5.6.2, p. 150, pp. 162–164, Fig. 5.29, p. 177, p. 182, Eq. 6.9, p. 184, Eq. 6.20, p. 188, p. 195 and p. 199. Return to [new ozone from O₂](#theory-2.3.1-p1), [odd oxygen](#theory-2.3.1-p2), [the returned ozone](#theory-2.3.1-p3), [the catalytic loss](#theory-2.3.1-p4), [the loss rate](#theory-2.3.1-p6), [loss at each altitude](#theory-2.3.1-p10), [ozone from HO₂](#theory-2.3.2-p1), [the source of HO₂](#theory-2.3.2-p25), [tropospheric losses](#theory-2.3.2-p3), [polluted air](#theory-2.3.2-p11), [reservoirs](#theory-2.3.3-p1), [the surface reaction](#theory-2.3.3-p2) or [the ClO cycle](#theory-2.3.3-p4).

<a id="griffiths"></a>
[2] Paul T. Griffiths et al. (2021). “Tropospheric ozone in CMIP6 simulations.” *Atmospheric Chemistry and Physics* 21, 4187–4218. [doi:10.5194/acp-21-4187-2021](https://doi.org/10.5194/acp-21-4187-2021). P. 4200 and p. 4205, Table 1. Return to [the global budget](#theory-2.3.2-p21).

<a id="hubert"></a>
[3] Daan Hubert et al. (2026). “Tropospheric Ozone Assessment Report II: Past and present tropospheric ozone using satellite observations.” *Philosophical Transactions of the Royal Society A* 384 (2332), 20250274. [doi:10.1098/rsta.2025.0274](https://doi.org/10.1098/rsta.2025.0274). §4, pp. 9–10. Return to [the observed amount](#theory-2.3.2-p21).

<a id="wmo"></a>
[4] World Meteorological Organization (2022). *Scientific Assessment of Ozone Depletion: 2022*. GAW Report No. 278, Geneva. [Full report](https://csl.noaa.gov/assessments/ozone/2022/downloads/2022OzoneAssessment.pdf#page=292). Box 5-2, p. 282 and §4.3.2, pp. 240–241. Return to [the cloud threshold](#theory-2.3.3-p2), [reservoir recovery](#theory-2.3.3-p6) or [the two effects of cooling](#theory-2.3.3-p7).

<a id="questions"></a>
[5] Ross J. Salawitch et al. (2023). *Twenty Questions and Answers About the Ozone Layer: 2022 Update*. World Meteorological Organization. [Full report](https://csl.noaa.gov/assessments/ozone/2022/downloads/twentyquestions.pdf#page=30). Q8, p. 25 and Fig. Q8-2, and Q9, pp. 26 and 28. Return to [the sunlit cycles](#theory-2.3.3-p4), [the daily loss](#theory-2.3.3-p5), [falling particles](#theory-2.3.3-p6) or [the conditions for loss](#theory-2.3.3-p7).
