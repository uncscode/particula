---
theorySection: true
theorySymbols:
  S: local-mobile-stock@theory-20.2.1-p3
  W: local-wear-mass@theory-20.2.1-p3
  D: local-direct-entry@theory-20.2.1-p3
  A: local-air-entry@theory-20.2.1-p3
  r: local-lift-fraction@theory-20.2.1-p3
  J: local-platform-source@theory-20.2.2-p2
  Q: local-platform-flow@theory-20.2.2-p2
  C: local-platform-concentration@theory-20.2.2-p2
description: Follow wear from wheel to road to air and test what a roadside filter, a platform monitor and a rooftop fiber can tell us about its origin.
---

# 20.2 Brake, tire, rail and road dust

<a id="theory-20.2"></a>
<a id="theory-20.2-fig1"></a>
![A wheel rolls left. Fragments fly from the brake and tire. Other fragments lie among pale grains on the road and rise behind the wheel.](../../images/road-dust/toc.svg)

<a id="theory-20.2-p1"></a>
A car brakes for a red light. It slows by using its electric motor to recover energy. Can the car still put brake dust into the air even if the brake pads never touch the discs on this stop?

Yes. The tires can stir up dust left by earlier traffic. When the pads do press against the discs, they can also shed fresh particles. A fragment caught beside the road may bear the chemical signature of a brake pad either way.

Imagine two roads with identical traffic. Count the mass of particles in one size range entering the air in an hour. Now remove only the tailpipe emissions, keeping wear and traffic fixed. On the dusty road, 12 of the original 17 milligrams still enter the air, about **71%**. On the clean road, 2 of the original 7 milligrams remain, about **29%**. The difference was lying on the road before the cars arrived.

## Knowledge graph

<a id="theory-20.2-fig2"></a>
<img src="../../images/road-dust/map.svg" width="400" alt="Fresh wear enters air directly or waits on a surface until lifted. Both routes give the same material fingerprint. At a steady input, doubling ventilation halves the excess concentration in a well-mixed space with no other loss. What can platform dust and rooftop fibers tell us about their sources?">

<a id="theory-20.2-p2"></a>
Start at the left wheel and follow one marked wear grain into the air. Now take the longer route through the dust on the road. A passing vehicle lifts the grain and the paths meet. The orange fingerprint stands for the grain’s chemical signature. Gray grains represent other local dust. How much dust took each route?

Once the grain is airborne, how much reaches a monitor? Compare the two boxes of air. Both show only the particles added locally. The **excess concentration** is the mass per volume above what comes in with the air. In a well-mixed space with no loss except ventilation, keep the dust input steady and double the airflow. At the new steady state the excess halves.

On a railway platform, fans can carry dust away as trains bring more into the air. Could the concentration tell us how much the rails wore away?

Even if we catch the particles, we still have to identify them. Take the fibers on the rooftop at lower right. What can their shape tell us about their material?

<a id="theory-20.2.1"></a>
## 20.2.1 Wear and surface inventories

### How much goes straight into the air?

<a id="theory-20.2.1-p1"></a>
As a brake pad rubs against a disc or a tire rolls over pavement, either surface can lose material. **Direct wear emissions** are the part that becomes airborne at once. **Resuspension** is the lifting of particles already on the road. That store can include earlier wear and even particles deposited from [exhaust](exhaust-particles.md#theory-20.1-p1) [[1]](#wear "OECD (2020) · §2.1, pp. 18–19 and §2.1.4, p. 24 · Direct emissions and resuspension."). A particle that lands and rises again has entered the air twice, even though it wore off only once.

<a id="theory-20.2.1-p2"></a>
For the next hour, count only particles in one fixed size range on two equal lengths of road. Imagine grains fine enough to be collected efficiently by a PM₁₀ inlet. The 10 refers to a nominal aerodynamic diameter of 10 µm. [Aerodynamic diameter](../properties/equivalent-diameters.md#theory-3.4.2-p1) is the diameter of a unit-density sphere that settles at the same speed in still air. An [inlet](../measurements/impactors-cyclones-and-electrical-collection-stages.md#theory-10.9.1-p4) selects particles gradually around its nominal size. Our calculation leaves their sizes unchanged and counts mass entering air, before any dilution or sampling.

<a id="theory-20.2.1-p3"></a>
Adapt the [surface balance](../dynamics/surface-reservoirs.md#theory-5.4.3-eq1) to a whole stretch of road. Use invented masses for one hour. Ignore runoff, outside deposits and any return of airborne dust.

The dusty road starts with a **mobile stock** $S$ of 40 mg, the loose material available for lifting. Passing traffic lifts a fraction $r=0.25$ of that starting stock. During the hour the brakes, tires and pavement produce $W=10$ mg of new wear in our size range. Of that, $D=2$ mg enters air directly. The rest joins the road at the end of the hour.

The non-exhaust mass entering air $A$ and the stock after that hour $S_1$, both in mg, are

<a id="theory-20.2.1-eq1"></a>
[Equation 20.2.1.1](#theory-20.2.1-eq1)

$$
\begin{aligned}
A &= D+rS,\\
S_1 &= (1-r)S+W-D.
\end{aligned}
$$

<a id="theory-20.2.1-p4"></a>
The air receives 2 mg of fresh wear and 10 mg of old dust. The road keeps 30 mg and gains 8 mg. Check the balance. Together the 12 mg in air and 38 mg on the road account for all 50 mg available. Adding *all* 10 mg of new wear to the 10 mg lifted would put the 8 mg that stayed on the road into the air as well. The 12 mg entering air exceeds the new wear by 2 mg, exactly the drop in the road’s stock.

<details class="theory-proof">
<summary>Show full derivation · How can more enter air than wears away?</summary>

<a id="theory-20.2.1-p5"></a>
Draw a boundary around the loose dust. New wear adds $W-D$ to it and traffic removes $rS$. Nothing drains away or blows in, and nothing airborne lands again during the calculation. We allow $0\le r\le1$ and $0\le D\le W$. Subtracting the initial stock gives

<a id="theory-20.2.1-eq2" tabindex="-1"></a>
[Equation 20.2.1.2](#theory-20.2.1-eq2)

$$
\begin{aligned}
S_1-S &= W-D-rS\\
&=W-A.
\end{aligned}
$$

<a id="theory-20.2.1-p6"></a>
So the excess of air entry over new wear is exactly the decline in stock. Rearranging gives the second line of [Equation 20.2.1.1](#theory-20.2.1-eq1). For constant inputs and $r>0$, set the stock change to zero to find the steady stock $S_*$ and the corresponding air entry $A_*$.

<a id="theory-20.2.1-eq3" tabindex="-1"></a>
[Equation 20.2.1.3](#theory-20.2.1-eq3)

$$
\begin{aligned}
S_* &= (W-D)/r,\\
A_* &= D+rS_* = W.
\end{aligned}
$$

Will the stock reach that balance? Subtract the steady stock from both sides of the update in [Equation 20.2.1.1](#theory-20.2.1-eq1). The gap after one hour is $(1-r)(S-S_*)$. At 25% lifting, three quarters of the gap remains each hour, whether the road started above or below the steady stock. For any fixed $0<r\le1$ the gap shrinks to zero, in one step if all the dust lifts.

With no other way out, even a small positive lifting fraction eventually sends as much to air each hour as wear adds. At zero lifting the stock grows by 8 mg each hour instead.

</details>

<a id="theory-20.2.1-p7"></a>
Now repeat the hour on a road that starts clean. There is nothing to lift, so only 2 mg enters air. Give each road an additional 5 mg of tailpipe particles in the same size range, then compare with an otherwise identical hour without them.

| Initial stock | With exhaust | Without exhaust | Share left |
| ---: | ---: | ---: | ---: |
| 40 mg | 17 mg | 12 mg | 12/17 ≈ 71% |
| 0 mg | 7 mg | 2 mg | 2/7 ≈ 29% |

<a id="theory-20.2.1-p8"></a>
The same 5 mg disappears from each road’s emissions. We changed only the exhaust. Traffic, braking and wear stayed fixed. In practice, a motor that recovers energy as a car slows can also reduce the work done by friction brakes. The two percentages describe this one-hour comparison alone.

### What happens when the road dries?

<a id="theory-20.2.1-p9"></a>
For a second experiment, start **both** roads with 40 mg and leave the exhaust off. On the dry road traffic lifts 25% each hour. Imagine moisture holds dust down on the other so only 5% lifts each hour for four hours. No water runs off. In hour five both roads are dry and traffic again lifts 25%. Which road sends more dust into the air then?

<a id="theory-20.2.1-fig1"></a>
<img src="../../images/road-dust/stock.svg" width="400" alt="Both roads start at 40 mg. After four hours the road with 25% lifting holds 34.5 mg and the one with 5% holds 62.3 mg. In hour five both lift 25% and the mass entering air rises to 17.6 mg on the previously damp road versus 10.6 mg on the other.">

**Figure 20.2.1.1.** Read the upper panel at the end of hour four, then the lower panel for hour five. The same lifting fraction acts on different amounts of dust. The lower panel includes 2 mg of direct wear each hour and no exhaust.

<a id="theory-20.2.1-p10"></a>
Each run starts afresh. Read the always-dry road first and the initially damp road second. Each row gives five hourly entries into air in mg. The code adds the unrounded values, so the printed total can differ by a hundredth from the sum of the printed entries.

```python
def entries(lift_fractions, removal=0.0):
    if len(lift_fractions) != 5 or not 0 <= removal <= 1:
        raise ValueError("Use five hours and remove 0 to 1")
    if any(not 0 <= f <= 1 for f in lift_fractions):
        raise ValueError("Lifting fractions must be 0 to 1")
    stock = 40.0
    direct = 2.0
    deposited = 10.0 - direct
    total = 0.0
    for hour, fraction in enumerate(lift_fractions, 1):
        if hour == 5:
            stock *= 1 - removal
        lifted = stock * fraction
        entry = direct + lifted
        stock = stock - lifted + deposited
        total += entry
        print(f"{entry:5.2f}", end=" ")
    print(f" total {total:.2f}")

entries([0.25] * 5)
entries([0.05] * 4 + [0.25])
```

```text
12.00 11.50 11.12 10.84 10.63  total 56.10
 4.00  4.30  4.59  4.86 17.56  total 35.31
```

<a id="theory-20.2.1-p11"></a>
The previously damp road gives the larger pulse in hour five, yet it releases less over all five hours. At the end of hour five, 54.7 mg remains on the previously damp road and 33.9 mg on the always-dry road. The 20.8 mg difference matches the gap between the two totals entering air.

Try `entries([0.05] * 4 + [0.25], removal=0.5)`. This time a wash removes half the stored dust just before hour five. Of the 62.3 mg shown at the end of hour four, about 31.1 mg remains, less than the other road’s 34.5 mg. The code uses the unrounded stock. Air entry falls to 9.78 mg against 10.63 mg. Try 0.4 instead. At 11.34 mg the pulse still exceeds the dry road’s. Holding dust down and washing it away can look alike until the surface dries.

### Can a roadside monitor see the difference?

<a id="theory-20.2.1-p12"></a>
A roadside monitor sees passing traffic mixed with air from elsewhere. Subtract the concentration at a background site over the same time to estimate the **roadside increment**. This works best when both sites receive the same incoming air. Wind can change the increment even at fixed emissions.

<a id="theory-20.2.1-p13"></a>
In London, Hicks and colleagues measured elements in PM₁₀ every hour at Marylebone Road and at Honor Oak Park, about 12 km away. A sensor in the road recorded surface wetness. The team used excess silicon as a sign of lifted mineral dust, barium for brake wear and zinc for tire wear [[2]](#london "Hicks et al. (2021) · §§2.1–2.3 and Table 1 · Sites, surface sensor and element assignments."). A brake fragment lifted from the road can still carry barium. Silicon alone can miss it [[2]](#london "Hicks et al. (2021) · §4.3 · Limits of silicon and overlap between wear and resuspension."). This is a problem for [source attribution](../climate/receptor-models.md#theory-9.4.1-p3). When two sources have the same signature, one marker cannot tell us how much came from each.

<a id="theory-20.2.1-p14"></a>
The team used vehicle counts, speed and the roadside excess of carbon dioxide to estimate how much passing exhaust had diluted. They multiplied the silicon increment by 3.6 to estimate the concentration of resuspended dust. Applying the dilution estimate gave an **emission factor**, mass released per unit of travel. One vehicle traveling one kilometer supplies one vehicle-kilometer. At 15–20 km/h the estimated mean for resuspension was 6.8 mg per vehicle-kilometer on dry roads and 5.3 on wet roads [[2]](#london "Hicks et al. (2021) · §§2.4 and 3.2.2, Tables 1 and 4 · Carbon dioxide dilution and mean fleet factors by speed and wetness."). These are averages under different road conditions. The comparison did not isolate wetness.

<a id="theory-20.2.1-p15"></a>
Those averages cannot give us the fraction lifted. We would need to know how much dust was available before traffic passed. And if every tailpipe went quiet, we would lose the exhaust tracer used to estimate dilution. We could instead measure air exchange independently. Can a change in fan settings tell us how much the airflow changed?

<a id="theory-20.2.2"></a>
## 20.2.2 Enclosed rail comparisons

<a id="theory-20.2.2-p1"></a>
At a platform underground, steel wheels run along steel rails. Brakes wear and trains move air over settled dust. A filter catches material from all these paths. Unlike the open road, a station can use fans to bring in outside air at a chosen setting.

<a id="theory-20.2.2-p2"></a>
Choose one particle size range. Imagine a well-mixed platform with a local input $J$ in µg/s. As on the road, both fresh wear and lifted dust contribute. This time we hold both contributions constant long enough for the air to reach a steady state. We neglect deposition and assume the available dust supply changes little over that time.

Air flows in and out at the same rate $Q>0$ in m³/s. Let $C_0$ and $C$ be the incoming and platform concentrations in µg/m³. At steady state the outgoing mass per second $QC$ equals the incoming $QC_0$ plus $J$. So the **excess above incoming air** is

<a id="theory-20.2.2-eq1"></a>
[Equation 20.2.2.1](#theory-20.2.2-eq1)

$$
C-C_0=\frac{J}{Q}.
$$

<a id="theory-20.2.2-p3"></a>
With 600 µg/s entering from local sources and 10 m³/s of ventilation, the excess is 60 µg/m³. Double the flow at fixed input and it falls to 30 µg/m³. If incoming air carries 10 µg/m³, the monitor goes from 70 to 40. Only the excess halves. Keeping the original flow and halving the input to 300 µg/s would give the same reading. In a real tunnel, stronger airflow might also lift more dust.

### What changed when the tunnel ventilation changed?

<a id="theory-20.2.2-p4"></a>
In Barcelona, Querol and colleagues compared two periods at Sagrera station in July 2011. Two sets of tunnel fans ran in the first period and one in the second. At Fontana station, the team sampled over the same dates without reporting a corresponding fan change [[3]](#metro "Querol et al. (2012) · §2.4, pp. 5059–5060 and Table 2, p. 5063 · Tunnel fan settings and sampling-point concentrations.").

<a id="theory-20.2.2-p5"></a>
Here are the daytime means at the sampling points for PM₂.₅, the finer fraction selected around 2.5 µm. The team changed filter inlets during the campaign. They estimated the first column from PM₁₀ using the PM₂.₅ to PM₁₀ mass ratio [[3]](#metro "Querol et al. (2012) · §2.1.1 and Table 2 · Sampling hours, inlet change and values inferred from size ratios.").

Each entry gives the mean ± one standard deviation in µg/m³. The switch from two sets of fans to one refers to Sagrera alone.

| Station | July 5–12, estimated | July 13–24 |
| --- | ---: | ---: |
| Sagrera | 21 ± 13 | 90 ± 27 |
| Fontana | 115 ± 16 | 150 ± 27 |

<a id="theory-20.2.2-p6"></a>
These are total concentrations. We have not subtracted incoming air. Sagrera rose by a factor of 4.3 and Fontana by 1.3. The larger change at Sagrera is consistent with ventilation playing a role. But the fan settings give no measured airflow, and the two stations already differed in layout and train service [[3]](#metro "Querol et al. (2012) · §2.1.1, pp. 5057–5058 · Stations and schedules."). We cannot turn the factor of 4.3 into a change in wear or even a change in air exchange.

<a id="theory-20.2.2-p7"></a>
Now compare composition. In the study's separate PM₂.₅ composition table, iron expressed as Fe₂O₃ accounted for 46.3 of 90 µg/m³ at Sagrera and 79.9 of 155 µg/m³ at Fontana [[3]](#metro "Querol et al. (2012) · §2.2 and Table 4, p. 5066 · Laboratory blanks and composition means for the filter samples."). That is about half the mass at each site despite the difference in concentration.

The researchers subtracted laboratory filter blanks, filters analyzed without collecting air. Use the ten-day filter means from that table for both parts of each ratio. Substituting 150 from the fan comparison would mix two sets of averages.

Expressing iron as Fe₂O₃ alone cannot identify the iron minerals or date a grain’s release. Would identifying a specific polymer do better?

<a id="theory-20.2.3"></a>
## 20.2.3 Fibers and material attribution

### What does a rubber signal weigh?

<a id="theory-20.2.3-p1"></a>
At a Helsinki roadside, Martinmäki and colleagues heated samples from six PM₁₀ filters and separated the compounds released as polymers broke apart. The products helped identify synthetic and natural rubber. One breakdown product, isoprene, can also come from other organic particles. The team used a different product, dipentene, to quantify natural rubber [[4]](#rubber "Martinmäki et al. (2025) · Polymer identification, Table 1 and kerbside PM10 results · Rubber markers and interference.").

<a id="theory-20.2.3-p2"></a>
Could the filters or their handling have supplied some of the signal? The team took two **field blanks** through the sampling procedure with very little air drawn through them. One showed measurable polyethylene and polypropylene. The team subtracted field blank contributions [[4]](#rubber "Martinmäki et al. (2025) · Quality assurance, Py-GC–MS analysis after Eq. 1 and kerbside PM10 results · Field blanks and subtraction."). These are different polymers from rubber. Two blanks cannot establish that every rubber measurement was free of contamination.

<a id="theory-20.2.3-p3"></a>
For April 22 to May 2, the team reported 106 ng/m³ of styrene-butadiene rubber and 42 ng/m³ of natural rubber. Together that is 148 ng/m³. Yet their estimate for whole tire and road wear particles was 549 ng/m³ [[4]](#rubber "Martinmäki et al. (2025) · Equation 2 and Table 3 · Rubber concentrations and inferred wear mass."). Where did the extra mass come from?

The authors first adjusted the synthetic rubber for the proportion of styrene in the calibration material and in tires. That gives 0.90 × 106 + 42 = 137.4 ng/m³. Road material can stick to tread fragments. The authors assumed rubber made up half the tread and tread made up half the mixed particle. Multiply by four and the rounded inputs give about 550 ng/m³. The filter analysis supplied the rubber signal. The conversion supplied the whole-particle estimate. Neither identifies the vehicle that last lifted the fragment.

### Is a fiber evidence of tire wear?

<a id="theory-20.2.3-p4"></a>
A long, thin shape tells us even less. Wright and colleagues collected particles falling onto a London rooftop. They examined 5% of the fibers in each sample by infrared spectroscopy, which identifies materials from the wavelengths they absorb. The team counted fibers in fallout. Of the fibers they analyzed, 69% were cellulose and 17% were petrochemical polymers. The rest included regenerated cellulose and unidentified fibers [[5]](#fibers "Wright et al. (2020) · §§2.1, 2.4 and 3.2, Fig. 2D · Fallout collection and composition by fiber count.").

<a id="theory-20.2.3-p5"></a>
Three cellulose fibers also turned up in a blank taken through the laboratory procedure [[5]](#fibers "Wright et al. (2020) · §2.5 · Procedural blank."). The study left tire wear outside its scope [[5]](#fibers "Wright et al. (2020) · §4 · Limits of tire attribution."). The 17% is a share by count in the analyzed subset. It gives neither the mass fraction of airborne PM₁₀ nor the share from tires.

### Back on the road, which surface held more dust?

<a id="theory-20.2.3-p6"></a>
A rooftop fiber gives no record of its journey. On the two roads we can look for what stayed behind. Return to the start of hour five, before washing. The previously damp road should hold more dust. How would we check?

**Measure the stock separately from the lift.** On each road, collect and weigh loose dust in the chosen size range from equal areas. Check what fraction the collection method recovers on each surface and correct for losses. Multiply the corrected mass per square meter by the area of the road segment to estimate its stock in mg. This assumes the sampled patches represent the segment. Use fresh patches for later measurements.

**Test lifting on neighboring patches.** Match the moisture and the force applied. A larger stock can still release less. If only 13% of 62.3 mg lifts, that gives about 8.1 mg, less than the 8.6 mg lifted from 34.5 mg at 25%. A lifting test alone measures the product of stock and lifting fraction.

To compare the air above those roads, pair each monitor with an upwind one and record wind, traffic and braking. With direct wear, lifting fraction and dilution matched, we predict a larger roadside increment from the larger stock.

### Can one hour’s balance tell us how much took each path?

<a id="theory-20.2.3-p7"></a>
Go back to the first dusty hour. Start with 40 mg and produce 10 mg of wear. Compare two ways to put 12 mg into the air.

| Direct wear | Fraction lifted | Old dust lifted | Stock left |
| ---: | ---: | ---: | ---: |
| 2 mg | 25% | 10 mg | 38 mg |
| 6 mg | 15% | 6 mg | 38 mg |

Even the change on the road is identical. To split the two paths we need independent evidence, such as a measurement of direct airborne wear under matched braking and tire conditions on a surface cleared of loose dust. Subtract the direct mass from the total mass released during that hour, here 12 mg. A roadside concentration alone cannot supply that total without an estimate of dilution. The test depends on clearing the dust without changing the wear itself.

> With the tailpipes off, wheels can still make new particles and lift old ones. To explain how much reaches a monitor, follow the dust on the surface as well as the air carrying it away. A material fingerprint can survive both journeys.

Once the grain is airborne, will a monitor on the roof see what reaches the sidewalk? [Follow it into a street canyon in §20.3](street-canyons.md#theory-20.3.1-p1).

[Part IV opening and symbols](../parts/part-iv/index.md) · [Index for this part](../parts/part-iv/subject-index.md)

## Sources

<a id="wear"></a>
[1] OECD (2020). [Non-exhaust Particulate Emissions from Road Transport](https://doi.org/10.1787/4a4dc6ca-en). OECD Publishing, pp. 18–19 and 24.
[Return to direct wear and resuspension](#theory-20.2.1-p1).

<a id="london"></a>
[2] Hicks et al. (2021). [Quantification of Non-Exhaust Particulate Matter Traffic Emissions and the Impact of COVID-19 Lockdown at London Marylebone Road](https://doi.org/10.3390/atmos12020190). *Atmosphere* 12, 190.
[Return to the markers](#theory-20.2.1-p13) and [the fleet estimates](#theory-20.2.1-p14).

<a id="metro"></a>
[3] Querol et al. (2012). [Variability of levels and composition of PM10 and PM2.5 in the Barcelona metro system](https://doi.org/10.5194/acp-12-5055-2012). *Atmospheric Chemistry and Physics* 12, 5055–5076.
[Return to the fans](#theory-20.2.2-p4), [the sampling points](#theory-20.2.2-p5), [station differences](#theory-20.2.2-p6) and [the composition](#theory-20.2.2-p7).

<a id="rubber"></a>
[4] Martinmäki et al. (2025). [Plastic and rubber polymers in urban PM10 by pyrolysis–gas chromatography–mass spectrometry](https://doi.org/10.1007/s00216-025-05906-z). *Analytical and Bioanalytical Chemistry* 417, 3835–3844.
[Return to the method](#theory-20.2.3-p1), [the blanks](#theory-20.2.3-p2) and [the mass estimate](#theory-20.2.3-p3).

<a id="fibers"></a>
[5] Wright et al. (2020). [Atmospheric microplastic deposition in an urban environment and an evaluation of transport](https://doi.org/10.1016/j.envint.2019.105411). *Environment International* 136, 105411.
[Return to the fiber counts](#theory-20.2.3-p4) and [the laboratory blank](#theory-20.2.3-p5).
