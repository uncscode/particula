---
theorySection: true
theorySymbols:
  c: local-stack-concentration@theory-18.3.1-p4
  Q: local-dry-stack-flow@theory-18.3.1-p4
  E: local-stack-mass-rate@theory-18.3.1-p5
  m: local-sampled-mass@theory-18.3.1-p8
  v: local-sampled-gas-volume@theory-18.3.1-p8
  t: local-sampling-time@theory-18.3.1-p8
  f: local-sampled-gas-share@theory-18.3.1-p8
  R: local-released-dust@theory-18.3.2-p2
  H: local-weighed-catch@theory-18.3.2-p2
  L: local-uncaptured-dust@theory-18.3.2-p2
  S: local-collector-storage-gain@theory-18.3.2-p2
  M: local-net-fines-made@theory-18.3.2-p25
  P: local-product-fines@theory-18.3.2-p25
  F: local-feed-fines@theory-18.3.2-p25
  I: local-stored-fines@theory-18.3.2-p25
description: Rebuild the dust rate at a limestone silo stack from three test runs, then see which measurements could tell less dust in the air from better filtering, escape or fewer new fines.
---

# 18.3 Mining and mineral processing

<a id="theory-18.3"></a>
<a id="theory-18.3-fig1"></a>
![Two schematic limestone-handling cases have the same two dust dots in the sampled stack. In the upper case six dots become airborne and four are collected. In the lower case twelve become airborne and ten are collected. Each dot is the same dust mass, and the counts are invented.](../../images/mining-and-mineral-processing/toc.svg)

<a id="theory-18.3-p1"></a>
Powdered limestone is blown into a silo, and the air that carried it leaves through a filter and then an exhaust pipe, the *stack*. In a test on one afternoon, the dust concentration there fell from 2.52 to 1.37 mg per dry standard cubic metre between the first run and the third [[1]](#franklin "Advanced Industrial Resources (1999) · PDF p. 10, Appendix A · Dust concentration in runs 1 and 3."). **Can a lower outlet concentration show that less dust was created?**

<a id="theory-18.3-p2"></a>
No. A filter that keeps more dust also lowers the outlet, and so does dust that escapes before reaching the filter. Even the grains that do get into the air may have been ground long before. Multiplying the concentration by the matching gas flow gives the rate at which dust left the stack. Here that rate fell too, but it cannot tell us why. The picture shows two invented cases with the same two dots in the stack. Six dots became airborne in the upper case and twelve in the lower, where the filter kept more.

<a id="theory-18.3-p3"></a>
We will use three words with care. Dust is *made* when breakage produces grains below a chosen size, which we call *fines*. It is *released* when grains enter the air, whether they are new or old. It is *discharged* when it leaves through the stack.

## Knowledge graph

<a id="theory-18.3-fig2"></a>
<img src="../../images/mining-and-mineral-processing/graph.svg" width="360" alt="A map links a measured stack to dust that was not measured. From run 1 to run 3 the concentration falls from 2.519 to 1.370 mg per dry standard cubic metre, while dry flow changes from 2,416 to 2,466 dry standard cubic feet per minute. Multiplied on a common dry basis, they give the stack mass rate, which falls from 10.3 to 5.7 g/h. A broken link says the rate does not reveal new fines from breakage. Invented counts show a filter and hopper. At baseline 12 dots enter, 8 are caught and 4 get out. With 6 entering, 4 are caught and 2 get out. With 12 entering and more caught, 10 are caught and 2 get out. Caught counts all the dust the filter stops, including any still held inside. The real catch was not reported. Fines ground earlier can be stirred up into the filter. New fines join them only if carried in. At the bottom, a balance of fines below one size limit over the same hours estimates only the net gain, as out minus in plus signed buildup, where out is product, exported catch, stack and escape.">

<a id="theory-18.3-p4"></a>
Start at the top, with the first and last runs of the real test. We will calculate their stack rates below. From there, visit the brown box, the broken red link and the green box in turn.

<a id="theory-18.3-p6"></a>
The dots in the brown box are invented. Follow the brown arrows upward, from the powder to the filter and on to the stack. Suppose the *hood*, the inlet that draws dusty air into the duct, takes in every released grain, and the dry flow and duration never change. At the baseline twelve dots enter and four get out, so the filter passes a third. Halve what enters, let the filter still pass a third, and two get out. Or let twelve enter and the filter catch ten, and again two get out. If no dust builds up inside, weighing what is removed from the hopper, the bin under the filter, would tell these cases apart. The test report gives no such weight. And if some dust misses the hood, less enters the filter even though the powder releases just as much.

<a id="theory-18.3-p5"></a>
Now follow the red link from the stack to the new fines. It is broken because dust ground earlier can be stirred up and reach the same filter. The green arrows take another route. They bring the fines fed in, the catch sent away and the change in every store into one balance around the whole *circuit*, the powder and the collector together. The last green arrow carries the answer back to the new fines, and it is only a *net* gain, because small grains can also clump into larger ones. If ten dots of fines form and ten clump above the size limit, the net gain is zero. The report contains no such balance. To see what it does contain, we first need to know where along the path from rock to powder the test took place.

<a id="theory-18.3.1"></a>
## 18.3.1 Comminution and fugitive material

### What does a silo stack see?

<a id="theory-18.3.1-p1"></a>
In the [hot tube](high-temperature-particle-synthesis.md#theory-18.2.2-p1), grains met and stuck together. Here we start with a larger solid. *Comminution* is the breaking of rock into smaller pieces by crushing or grinding. As in the [breakup of a drop](../dynamics/breakup-fragments.md#theory-5.5.1-p4), the material is conserved while small pieces multiply. Few of those pieces need reach the air. According to a NIOSH handbook, the vast majority of dust particles created in crushing stay attached to the broken material [[2]](#niosh "NIOSH (2019) · printed p. 90, PDF p. 133 · Dust made in crushing mostly stays on the broken material. The handbook gives no fraction."). They can still come loose later, when someone moves the powder.

<a id="theory-18.3.1-p2"></a>
Our stack stands at that later step. Baghouse 37, a filter with fabric bags, served a storage silo and a truck loading point at a limestone grinding plant in Dalton, Georgia. The report says that finished product was blown into the silo and later loaded into trucks [[1]](#franklin "Advanced Industrial Resources (1999) · PDF p. 5, printed p. 2 · Baghouse 37 serves Silo 20 and the truck loadout."). The grinding happened upstream, outside this boundary. So the test is about handling powder that was already fine. It tells us nothing direct about crushing.

<a id="theory-18.3.1-p3"></a>
Dust that misses the hood or duct never reaches the filter. We call it *uncaptured*. Field notes often call it *fugitive*. A probe in the stack cannot count it.

### From a few milligrams to grams per hour

<a id="theory-18.3.1-p4"></a>
Let $c$ be the dust concentration in the stack gas and $Q$ the gas flow. Both must describe the same gas. The report gives them per *dry standard* volume, the space the gas would fill without its water vapour at one reference temperature and pressure. Use the same reference conditions for both quantities, here about 20 °C and 1 atm.

<a id="theory-18.3.1-p5"></a>
Multiply the two to get the stack mass rate $E$, the dust discharged per unit time, given here per hour. The test reported one mass for the particles recovered, without a size cut.

<a id="theory-18.3.1-eq1"></a>
[Equation 18.3.1.1](#theory-18.3.1-eq1)

$$
E=cQ.
$$

<a id="theory-18.3.1-p6"></a>
In run 1, $Q$ was 2,416 dry standard cubic feet per minute. A cubic foot is about 0.02832 m³, so $Q=2{,}416\times60\times0.02832\approx4{,}105$ m³ h⁻¹. At 2.519 mg m⁻³ this carries 10,340 mg, or 10.3 g, each hour. The last row gives the report's own rates, which our products reproduce to the printed digits.

| Quantity | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: |
| Sample (mg) | 6.50 | 4.40 | 3.60 |
| Dust (mg m⁻³) | 2.519 | 1.895 | 1.370 |
| Flow (ft³ min⁻¹) | 2,416 | 2,168 | 2,466 |
| Rate (g h⁻¹) | 10.34 | 6.98 | 5.74 |
| Report (lb h⁻¹) | 0.0228 | 0.0154 | 0.0127 |

<a id="theory-18.3.1-p7"></a>
Volumes in the table are dry standard volumes [[1]](#franklin "Advanced Industrial Resources (1999) · PDF p. 10, Appendix A, and PDF p. 12, Appendix B · Concentration, dry flow and emission rate, then net sample mass and 60 minutes of sampling."). From run 1 to run 3 the concentration fell by 46% and the stack rate by 44%, because the flow hardly changed. From run 2 to run 3 the flow rose by 14%. There the concentration fell by 28% but the stack rate by only 18%.

<a id="theory-18.3.1-p12"></a>
**Mixed bases spoil the product.** The products above work because both factors are dry and standard. The report also lists the flow at stack conditions, 2,527, 2,274 and 2,543 ft³ min⁻¹ [[1]](#franklin "Advanced Industrial Resources (1999) · PDF p. 10, Appendix A · Actual stack flow, listed above the dry standard flow."). Multiply the dry standard concentrations by those flows and the rates come out 4.6%, 4.9% and 3.1% too high.

<a id="theory-18.3.1-p8"></a>
Look again at the first row of the table. How can 6.50 mg recovered from the sampling train represent 10.3 g in the stack? The probe drew only a thin thread of the gas. Let $m$ be the dust it caught, $v$ the dry standard gas volume it drew and $t$ the sampling time. The reported concentration is the catch per sampled volume, $c=m/v$. The share of the stack gas that was sampled is $f=v/(Qt)$. In run 1 that was 91.12 of 144,960 ft³, about one part in 1,590. If the sample represents the passing gas, dividing the catch by that share gives the 10.3 g discharged during 60 minutes of active sampling.

<details class="theory-proof">
<summary>Show full derivation · Scale the sample up to the stack</summary>

<a id="theory-18.3.1-p9"></a>
Suppose the probe takes a representative sample, so that dust and gas are drawn in the same proportion. The dust discharged during sampling is then the catch divided by the sampled share. Divide by time to get the rate.

<a id="theory-18.3.1-eq2" tabindex="-1"></a>
[Equation 18.3.1.2](#theory-18.3.1-eq2) · Two routes to one rate

$$
\begin{aligned}
f&=\frac{v}{Qt},\\
E&=\frac{m}{f\,t}=\frac{m}{v}\,Q=cQ.
\end{aligned}
$$

<a id="theory-18.3.1-p10"></a>
The time cancels, and so does the unit of volume in $f$. The report gives 60 minutes of sampling and 91.12, 81.98 and 92.82 ft³ of dry standard gas. The sampled fractions are 0.000629, 0.000630 and 0.000627. If concentration and flow vary during a run, use the flow-weighted mean concentration with the mean flow.

<a id="theory-18.3.1-p11"></a>
**Two checks on the sample.** The probe must visit the whole cross-section, and gas must enter it at the speed of the stream around it. That second condition is [isokinetic sampling](../measurements/inlet-sampling.md#theory-10.1.1-p7). The reported isokinetic ratios range from 100.4% to 100.8% [[1]](#franklin "Advanced Industrial Resources (1999) · PDF p. 10, Appendix A · Isokinetic percentages for the three runs."). These run averages cannot establish complete particle recovery.

</details>

### Run it

<a id="theory-18.3.1-p13"></a>
The program calculates each stack rate twice. First it multiplies the printed concentration by the dry flow. Then it divides the recovered mass by the sampled share, and the result by the sampling time. Compare the two columns in grams per hour.

```python
CUBIC_METRES_PER_CUBIC_FOOT = 0.3048**3
GRAMS_PER_POUND = 453.59237
SAMPLING_MINUTES = 60


def stack_rate(concentration, dry_flow):
    """Return g/h from mg per dry standard m^3 and dry standard ft^3/min."""
    hourly_volume = dry_flow * 60 * CUBIC_METRES_PER_CUBIC_FOOT
    return concentration * hourly_volume / 1000


runs = {  # mg/m^3, ft^3/min, mg caught, ft^3 sampled (gas dry and standard)
    1: (2.519, 2416, 6.50, 91.12),
    2: (1.895, 2168, 4.40, 81.98),
    3: (1.370, 2466, 3.60, 92.82),
}
print("run  g/h from c*Q  lb/h    g/h from the catch")
for run, (concentration, dry_flow, caught, sampled_volume) in runs.items():
    rate = stack_rate(concentration, dry_flow)
    sampled_share = sampled_volume / (dry_flow * SAMPLING_MINUTES)
    scaled_catch = caught / sampled_share / 1000 * 60 / SAMPLING_MINUTES
    pounds = rate / GRAMS_PER_POUND
    print(f"{run:3d}  {rate:12.2f}  {pounds:.4f}  {scaled_catch:18.2f}")

flow_to_match = runs[1][0] * runs[1][1] / runs[3][0]
print(f"Run 3 concentration matches run 1 rate at {flow_to_match:.0f} ft^3/min")
print(f"At twice the run 3 flow: {stack_rate(1.370, 2 * 2466):.2f} g/h")
```

```text
run  g/h from c*Q  lb/h    g/h from the catch
  1         10.34  0.0228               10.34
  2          6.98  0.0154                6.98
  3          5.74  0.0127                5.74
Run 3 concentration matches run 1 rate at 4442 ft^3/min
At twice the run 3 flow: 11.48 g/h
```

<a id="theory-18.3.1-p14"></a>
The routes agree, as they should. Both use the same milligrams and the same flow, so this checks the arithmetic and not the test. The last two lines ask a different question.

### Could extra air alone explain the fall?

<a id="theory-18.3.1-p15"></a>
Suppose the stack had discharged 10.3 g every hour throughout, and that in run 3 more clean air simply joined the gas after the filter, where it can only dilute. What flow would that take? Hold $cQ$ fixed and the answer is $2{,}416\times2.519/1.370=4{,}442$ ft³ min⁻¹, 84% more than in run 1. The report gives 2,466, only 2% more. That 2% would have lowered the concentration only to 2.47 mg m⁻³, not to 1.37. Dilution alone does not account for the reported values.

<a id="theory-18.3.1-p16"></a>
Look now along the dashed line in the figure. It holds the concentration at the run 3 value and lets the flow grow. Beyond 4,442 ft³ min⁻¹ the stack with the *lower* concentration discharges *more* dust than run 1 did.

<a id="theory-18.3.1-fig1"></a>
<img src="../../images/mining-and-mineral-processing/flow.svg" width="360" alt="Stack particle rate in grams per hour against dry standard flow in cubic feet per minute. Two filled points use test values: run 1 at 2,416 and 10.3 g/h, with 2.519 mg per dry standard cubic metre, and run 3 at 2,466 and 5.7 g/h. A dashed calculated line rises from zero through run 3 at its concentration of 1.370. An open point marks where it equals the run 1 rate, near 4,442. A second open point marks a hypothetical doubled flow of 4,932 with 11.5 g/h.">

**Figure 18.3.1.1.** The concentration unit mg/dscm means milligrams per dry standard cubic metre. Dotted lines mark where the calculated rate equals the run 1 rate. Filled points are calculated from the concentration and flow reported for a run. The dashed line and open points are hypothetical. They assume that the concentration stays at 1.370 mg m⁻³ as the flow changes, a condition the test did not examine. Run 2 is left out, and the report states no uncertainty for its results.

### What the report leaves open

<a id="theory-18.3.1-p17"></a>
The reported stack rate was lower in run 3. Was less powder being handled? The report describes the silo as filling at 1.3 tons per hour [[1]](#franklin "Advanced Industrial Resources (1999) · PDF p. 5, printed p. 2 · A general filling rate, not tied to any run."), but gives no measured handling rate for each sampling interval. It says only “tons”, which we take to be short tons of 907 kg. Its appendix of process data holds only the pressure drop across the filter [[1]](#franklin "Advanced Industrial Resources (1999) · PDF p. 48, Appendix G · Pressure drop readings only."). An [emission factor](../dynamics/surface-reservoirs.md#theory-5.4.1-p4), the dust emitted per ton handled, needs that missing weight. If run 1 did handle 1.3 tons and run 3 only 0.72, both would have discharged about 8 g per ton.

<a id="theory-18.3.1-p18"></a>
Was any dust missing the filter? We cannot tell whether dust escaped during the sampled hour of run 2, or how much. A handwritten note on the visible-emissions sheet says that a tanker truck was loaded during run 2 for 3.5 minutes, and mentions “some fugitives” [[1]](#franklin "Advanced Industrial Resources (1999) · PDF p. 25 · Handwritten note, cropped by the scan. The sheet starts at 4:12 pm, dust sampling for run 2 at 16:23 (PDF p. 12)."). But the sheet starts run 2 at 4:12 pm, and the dust sampling started at 4:23 pm. The loading could fall wholly within the 11 minutes between. The scan also crops the load weight and the end of the note.

<a id="theory-18.3.1-p19"></a>
How much does the result depend on sample recovery? The filter paper alone caught 0.6, 1.7 and 1.3 mg. The decrease in total catch from run 1 to run 3 came from the dust rinsed out of the filter holder, nozzle and probe liner, 6.8, 3.6 and 3.1 mg. The laboratory then subtracted 0.9, 0.8 and 0.8 mg for residue in the rinse water itself [[1]](#franklin "Advanced Industrial Resources (1999) · PDF p. 31, Appendix E, and PDF p. 6 · Filter, wash and residue masses, then the recovery procedure. Run 2 uses duplicate weighings, and 235 mL of rinse water at 0.0035 mg per g."). For run 1 that gives $0.6+6.8-0.9=6.5$ mg.

<a id="theory-18.3.1-p21"></a>
For run 2 the printed parts give 4.5 mg against a reported 4.4. Rounding could explain the gap. Using the printed blank concentration and taking 235 mL of rinse water as 235 g gives a correction of $235\times0.0035=0.8225$ mg. With the mean duplicate weights this gives $1.65+3.60-0.8225=4.4275$ mg, which is consistent with 4.4. The correction itself is uncertain. The blank’s duplicate weights imply 0.25 mg, while the sheet lists 0.7 mg. We retain the reported sample totals [[1]](#franklin "Advanced Industrial Resources (1999) · PDF p. 31 · Blank A-20, duplicate tare and gross weights and printed residue.").

<a id="theory-18.3.1-p20"></a>
Three runs in sequence, with a few milligrams each, do not establish a trend or its cause. They leave us with a stack rate and several histories that could lie behind it.

<a id="theory-18.3.2"></a>
## 18.3.2 Prevention, enclosure and extraction

### One stack reading, four histories

<a id="theory-18.3.2-p1"></a>
Return to the dots, and let every stream be measured. Suppose the stack count halves from the baseline, from four dots to two, while the dry flow stays the same. The concentration halves too. What could have happened?

<a id="theory-18.3.2-p2"></a>
Begin with the air, and count *all* the airborne dust, so that $E$ keeps its meaning from the stack test. Every term is a dry mass rate over one reporting interval $\Delta t$, the same for all of them. The powder releases dust at rate $R$. Some escapes uncaptured at rate $L$, and some leaves through the stack at rate $E$. The rest is withdrawn from the hopper at rate $H$ or stays in the bags, ducts and hopper. Let $S$ be the stored mass at the end minus the mass at the start, divided by $\Delta t$. It is negative when the store shrinks. If nothing else adds or removes airborne dust,

<a id="theory-18.3.2-eq1"></a>
[Equation 18.3.2.1](#theory-18.3.2-eq1)

$$
R=H+E+L+S.
$$

<a id="theory-18.3.2-p3"></a>
Each dot is the same mass of dust, and the table counts dots per hour. We suppose that all the airborne dust is fine, so the same dots will serve when we count fines below. For now, nothing held in the collector or the rest of the circuit changes, and all removed catch leaves the circuit.

| Case | Released | Removed catch | Stack | Escape |
| --- | ---: | ---: | ---: | ---: |
| Base | **12** | 8 | 4 | 0 |
| A | **6** | 4 | 2 | 0 |
| B | **12** | 10 | 2 | 0 |
| C | **12** | 4 | 2 | 6 |
| D | **6** | 4 | 2 | 0 |

<a id="theory-18.3.2-p4"></a>
A and B are the opening picture. In A the powder releases less dust. In B the filter removes a larger fraction. The removed catch separates them, with 4 dots against 10. Now compare A with C. The stack agrees *and the removed catch agrees*. Yet C releases twice as much dust, and half of that never reaches the filter. In both cases the filter passes a third of the dust that reaches it. Collecting the entire escaping stream over that hour would reveal the missing six.

<a id="theory-18.3.2-p21"></a>
**When catch stays inside.** Run A for two hours, so $\Delta t=2$ h. Twelve dots are released, four leave through the stack and the filter keeps eight. Six of those are removed and two remain in a hopper that began empty. Per hour, $H=3$, $E=2$, $L=0$ and $S=(2-0)/2=1$, so $R=3+2+0+1=6$ as before. Adding all eight kept dots and then the stored two would count those two twice.

<a id="theory-18.3.2-p5"></a>
Now compare A with D over one hour. Every airborne stream agrees, even the escape. The same six dots become airborne, and all are accounted for. In D we suppose that breakage also made ten dots of fines that stayed in the powder. So with storage steady, removed catch, stack and escape together measure release. They do not measure how much dust was made.

### Count the fines, wherever they go

<a id="theory-18.3.2-p6"></a>
To estimate net formation we change two things. We draw the boundary around the whole circuit, and we count only *fines*, the grains below one chosen size limit. That limit now applies to every rate, including $R$, $H$, $E$, $L$ and $S$. The stack rate from the test had no size limit, so it cannot stand in for this $E$.

<a id="theory-18.3.2-p25"></a>
Fines enter with the feed at rate $F$ and leave with the product at rate $P$. The hopper withdrawal splits in two, $H=H_\text{out}+H_\text{ret}$. The exported part $H_\text{out}$ leaves the circuit. The returned part $H_\text{ret}$ goes back into the powder and never crosses the boundary. Let $I$ be the fines held anywhere inside, in the powder or the collector, so that the rate of change $\frac{\Delta I}{\Delta t}$ already includes $S$. The *net* rate at which fines are made, $M$, is breakage minus any clumping that carries fines back above the limit. It must balance the rest.

<a id="theory-18.3.2-eq2"></a>
[Equation 18.3.2.2](#theory-18.3.2-eq2)

$$
M=P+H_\text{out}+E+L+\frac{\Delta I}{\Delta t}-F.
$$

<a id="theory-18.3.2-p7"></a>
Each case starts with 100 dots of fines per hour in the feed. Nothing held inside changes, and all the catch is exported. Then $H_\text{out}+E+L$ is the release rate, so the net gain is product plus released minus feed.

| Case | Product | Released | Net made |
| --- | ---: | ---: | ---: |
| Base | 88 | 12 | **0** |
| A | 94 | 6 | **0** |
| B | 88 | 12 | **0** |
| C | 88 | 12 | **0** |
| D | 104 | 6 | **10** |

For D this gives $104+6-100=10$. For the baseline it gives $88+12-100=0$. **A stack can discharge dust while the net gain in fines is zero.** Perhaps no grain broke. Or perhaps ten dots were newly ground and ten others clumped above the limit. The balance cannot tell these apart. At a silo that receives finished powder, the first possibility deserves a test before anything else.

<a id="theory-18.3.2-p22"></a>
**When catch returns to the powder.** In A the filter gives up four dots an hour. Tip three back into the powder and export one, with nothing building up, and the product carries $94+3=97$. The air balance still counts all four, so $R=4+2=6$. The circuit balance counts only the one that left, and the net gain is $97+1+2-100=0$. Counting all four as exits would invent a gain of three. If all four went back, the product would carry 98, and $98+0+2-100=0$ again.

<details class="theory-proof">
<summary>Show full derivation · Two balances and the term that cancels</summary>

<a id="theory-18.3.2-p8"></a>
Split the circuit into the powder and the air, with the same size limit and interval for both. Suppose that grains cross the limit only in the powder, not in the air or the collector, and that withdrawn catch is exported or returned without waiting in between. Breakage and returned catch add fines to the powder, and release removes them. Let $\frac{\Delta I_\text{powder}}{\Delta t}$ be the signed change in fines held in the powder, divided by the elapsed time. A gain of 6 kg in two hours counts as 3 kg h⁻¹. Whatever the powder releases enters the air balance of [Equation 18.3.2.1](#theory-18.3.2-eq1), now counted for fines alone.

<a id="theory-18.3.2-eq3" tabindex="-1"></a>
[Equation 18.3.2.3](#theory-18.3.2-eq3) · Fines in the powder, then in the air

$$
\begin{aligned}
F+H_\text{ret}+M&=P+R+\frac{\Delta I_\text{powder}}{\Delta t},\\
R&=H_\text{out}+H_\text{ret}+E+L+S.
\end{aligned}
$$

<a id="theory-18.3.2-p9"></a>
Substitute the second line into the first. The returned catch is an input to the powder and an exit from the air, so it appears on both sides and cancels. Then write $\frac{\Delta I}{\Delta t}=\frac{\Delta I_\text{powder}}{\Delta t}+S$.

<a id="theory-18.3.2-eq4" tabindex="-1"></a>
[Equation 18.3.2.4](#theory-18.3.2-eq4) · Returned catch cancels

$$
\begin{aligned}
F+H_\text{ret}+M&=P+H_\text{out}+H_\text{ret}\\
&\quad+E+L+S+\frac{\Delta I_\text{powder}}{\Delta t},\\
M&=P+H_\text{out}+E+L+\frac{\Delta I}{\Delta t}-F.
\end{aligned}
$$

<a id="theory-18.3.2-p10"></a>
The last line is [Equation 18.3.2.2](#theory-18.3.2-eq2). With no return $H_\text{out}=H$, and with full return $H_\text{out}=0$. **Check the partial return.** With three of A's four dots returned, the powder balance reads $100+3+0=97+6$ and the last line gives $97+1+2+0-100=0$. The powder balance also shows why $R$ alone cannot give $M$.

<a id="theory-18.3.2-p23"></a>
Coarse material that a sorter sends back to the mill stays inside the boundary too. Stack dust that settles outside still belongs to $E$ alone.

<a id="theory-18.3.2-p11"></a>
**Why weigh fines?** A balance of *all* solids cannot reveal breakage, because breaking a grain leaves the total mass unchanged. Every term needs the same size limit and the same method of measuring it.

</details>

### Which term does each change move?

<a id="theory-18.3.2-p12"></a>
The two balances help us predict which readings could change when a plant alters how it handles dust. **Prevention** keeps dust from becoming airborne, and the NIOSH handbook uses the word for wetting [[2]](#niosh "NIOSH (2019) · printed p. 158, PDF p. 201 · Prevention applies water to keep dust from becoming airborne. Wet methods may not suit the mineral, later steps or the customer."). Take damp rock at a crusher as a separate example, since water may not suit a dry finished powder. Suppose wetting lowers $R$. If the damp fines stay on the rock, $M$ need not change. In dots, that is the step from the baseline to A.

<a id="theory-18.3.2-p13"></a>
An **enclosure** can lower $L$, and the stack reading may then get *worse*. Start from C and close the gaps, so that all twelve dots reach the same filter. It still passes a third, so the stack count rises from two to four. The outlet doubles while uncaptured dust falls from six to zero.

<a id="theory-18.3.2-p24"></a>
Now start from C again and redirect only half the escaping dust. Three dots still escape. Nine reach the filter, which passes three and keeps six. If two of those six stay in the bags, the removed catch is still four. The release is four removed, three from the stack, three escaping and two stored, or $R=4+3+3+2=12$. The stack is up by half while the removed catch and the release have not moved.

<a id="theory-18.3.2-p14"></a>
**Extraction** draws air through the hood and changes $Q$. Clean air added after the filter only dilutes. Double the flow that way and $c$ halves while $E$ stays put. A stronger draught at the hood is different. It may capture more dust, lift more from the powder and change what the filter passes. Then we can predict neither $c$ nor $E$ from the flow alone.

### What would settle it?

<a id="theory-18.3.2-p15"></a>
Each surviving pair needs its own observation, over the same interval as the stack test.

- **A or B?** Weigh the dust removed from the hopper and measure the change in what the collector holds. With no change, A gives four dots and B gives ten. If B left six in the bags, its removed catch would also be four.
- **A or C?** Collect and weigh all the dust that escapes during the interval. In A none does. In C it is six dots, half the released mass. One concentration reading beside the hood is not enough. The same reading in twice the outward flow carries twice the dust.
- **A or D?** Weigh the fines in the product. With the same feed, exported catch, losses and storage change, A gives 94 dots and D gives 104.

<a id="theory-18.3.2-p16"></a>
Could a tracer gas replace that collection? It shows where the air goes. Coarse grains can fall out of that air, so half the gas does not guarantee half the dust. Tracer particles of the same size come closer.

<a id="theory-18.3.2-p17"></a>
Could we skip the escape measurement and find it by difference? Breaking a grain leaves the total mass unchanged. So for *all* dry solids, subtract the product, exported catch, stack discharge and storage gain from the feed, and what is left is the escape. This gives the escape of every size. If 10 g escaped and only 3 g of it were fines, perfect scales would still say 10. Real scales add their own error. Suppose one short ton of powder, 907 kg, passes in an hour. An error of 1% in weighing the feed or the product is about 9 kg. If the escape were as large as the 10.3 g discharged in run 1, that error would be nearly 900 times larger. At this scale and precision the escape must be measured directly. The difference is useful only when the combined weighing error is much smaller than the escape.

<a id="theory-18.3.2-p18"></a>
At Baghouse 37, finding the *release* means measuring the stack discharge, removed catch, escaping mass and change in collector inventory over the same interval. To compare release per ton, also weigh the powder handled, and say whether it was filled or loaded. To estimate the *net gain* in fines, weigh the fines in every incoming and outgoing stream and in storage at both ends of the interval, and record how much withdrawn catch is exported and how much returns. That balance needs its own stack sample, cut at the same size limit. The grinding itself needs a boundary around the mill.

<a id="theory-18.3.2-p19"></a>
> At Franklin the reported stack rate fell from 10.3 to 5.7 g h⁻¹. Extra clean air after the filter would, by itself, have left it unchanged. That rate describes discharge and nothing upstream of it. Release also needs the removed catch, the escaping dust and the change in stored dust. The net gain in fines needs a balance of one size class around the whole circuit, with only exported catch counted as leaving. The report supplies neither.

<a id="theory-18.3.2-p20"></a>
Now suppose twelve dots become airborne, six miss the hood, and a perfect filter catches all six that reach it. What fraction of the released dust still escapes? Half. How can a collector report a high efficiency while a plant loses so much? [§18.4](industrial-collectors-and-emissions-accounting.md#theory-18.4-p1) takes up industrial collectors and emissions accounting.

[Part IV opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="franklin"></a>
[1] Advanced Industrial Resources, LLC (November 1999). *Performance Test Report of Baghouse No. 37 at Franklin Industrial Minerals*. Tests of 4 November 1999, Dalton, Georgia. Reference 18 for AP-42 §11.19.2, [EPA scan](https://gaftp.epa.gov/ap42/ch11/s1902/reference/ref18_c11s1902_2004.pdf), cited by PDF page. [Plant and silo, p. 5](https://gaftp.epa.gov/ap42/ch11/s1902/reference/ref18_c11s1902_2004.pdf#page=5). [Sample recovery, p. 6](https://gaftp.epa.gov/ap42/ch11/s1902/reference/ref18_c11s1902_2004.pdf#page=6). [Results, p. 10](https://gaftp.epa.gov/ap42/ch11/s1902/reference/ref18_c11s1902_2004.pdf#page=10). [Sampling data, p. 12](https://gaftp.epa.gov/ap42/ch11/s1902/reference/ref18_c11s1902_2004.pdf#page=12). [Run 2 visible emissions, p. 25](https://gaftp.epa.gov/ap42/ch11/s1902/reference/ref18_c11s1902_2004.pdf#page=25). [Laboratory masses, p. 31](https://gaftp.epa.gov/ap42/ch11/s1902/reference/ref18_c11s1902_2004.pdf#page=31). [Pressure drop, p. 48](https://gaftp.epa.gov/ap42/ch11/s1902/reference/ref18_c11s1902_2004.pdf#page=48). The rates in g h⁻¹, the sampled shares and the dilution test are our own calculations.
Return to [the opening](#theory-18.3-p1), [the silo](#theory-18.3.1-p2), [the three runs](#theory-18.3.1-p7), [the stack flows](#theory-18.3.1-p12), [the isokinetic ratios](#theory-18.3.1-p11), [the missing weights](#theory-18.3.1-p17), [the field note](#theory-18.3.1-p18), [the sample masses](#theory-18.3.1-p19) or [the blank correction](#theory-18.3.1-p21).

<a id="niosh"></a>
[2] National Institute for Occupational Safety and Health (2019). *Dust Control Handbook for Industrial Minerals Mining and Processing*, 2nd ed. By A. B. Cecala et al. DHHS (NIOSH) Publication No. 2019–124, RI 9701. [doi:10.26616/NIOSHPUB2019124](https://doi.org/10.26616/NIOSHPUB2019124). Printed pp. 90 and 158, PDF pp. 133 and 201.
Return to [dust left on the rock](#theory-18.3.1-p1) or [prevention](#theory-18.3.2-p12).
