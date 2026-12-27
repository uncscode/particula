---
theorySection: true
theorySymbols:
  m: local-emitted-particle-mass@theory-13.5.1-p6
  L: local-dry-stock@theory-13.5.1-p6
  c: local-fraction-consumed@theory-13.5.1-p6
  E: local-emission-factor@theory-13.5.1-p6
  U: local-unidentified-emission@theory-13.5.1-p8
  z: local-share-missed@theory-13.5.1-p8
  P: local-plant-particle-concentration@theory-13.5.2-p6
  S: local-structure-particle-concentration@theory-13.5.2-p6
  V: local-vehicle-particle-concentration@theory-13.5.2-p6
  X: local-building-and-vehicle-concentration@theory-13.5.2-p12
  h: local-richest-other-profile@theory-13.5.2-p12
  g: local-second-marker-profile@theory-13.5.2-p21
  Y: local-second-marker-reading@theory-13.5.2-p21
description: Bound what a vegetation map leaves out at the edge of a town, then see what one marker in the smoke can and cannot say about buildings, vehicles and dust.
---

# 13.5 Fires at the wildland–urban interface

<a id="theory-13.5"></a>
<a id="theory-13.5-fig1"></a>
<img src="../../images/interface-fires/toc.svg" width="230" alt="A vegetation-only map covers the trees but misses a house and a car. Three smoke ribbons merge into one gray plume. Their widths compare known emissions in an invented inventory, excluding unidentified contents. The sampler is schematic. The widths give no source shares at the sampler." />

<a id="theory-13.5-p1"></a>
At the wildland–urban interface, houses and vegetation stand close enough for a fire to burn both. To ask [what was in the smoke](smoke-visibility.md#theory-13.4.2-p27), start with the fuel map. It shows the woodland that burned and leaves the houses blank. How much smoke does the map miss? In our invented example the mapped plants release 600 kg of fine particles. The buildings and vehicles we can identify release another 360 kg, so the map misses at least 37.5% of the total. Add building contents that nobody identified and the missing share could reach 55.9%. A map of vegetation fails when what it leaves out supplies enough of *the substance you asked about* to change your answer. Can a sample of the smoke tell us what was left out?

## Knowledge graph

<a id="theory-13.5-fig2"></a>
<img src="../../images/interface-fires/graph.svg" width="350" alt="Two independent invented examples. Example 1 shows a fuel inventory. Dry stock times fraction burned times particle yield gives 600 kg of particles from vegetation, 60 from vehicles and 300 from 30 tonnes of known building material. The 40 tonnes of building stock include 10 tonnes of unidentified contents marked with a question mark. At most 10 tonnes burned and an assumed yield of 0 to 40 g/kg burned allow another 0 to 400 kg beyond the known 960 kg. Below the divider, Example 2 starts with a separate air sample. Above background it has 12 micrograms of particles and 48 nanograms of marker per cubic meter. Each shape represents 1 microgram per cubic meter and each dot 1 nanogram per cubic meter. Assume 2 dots per vegetation circle, 5 per structure square and 8 per vehicle hexagon at sampling. Four circles and eight squares give the same 48 dots as eight circles and four hexagons. The dashed arrow shows that counting a fourth source in the sample separately could allow more mixes. Wind, dilution, background and particle loss affect the sample. In the aging example a vehicle hexagon keeps six of its eight marker dots." />

<a id="theory-13.5-p2"></a>
Start in the fuel example, with the box marked “?”. It holds 10 of the town’s 40 tonnes of building material. Nobody knows how much of it burned or what mass of particles each kilogram released, so it could add nothing or 400 kg. Now look below the divider. Each shape is 1 µg/m³ of particles from one kind of source, so eight squares are an amount of smoke and say nothing about the number of buildings. The dots are a *marker*, a chemical measured inside those particles. Count them in either box. Four parts plant smoke with eight parts building smoke carry the same particle mass and the same marker as eight parts plant smoke with four parts vehicle smoke. If we identified the material in the “?” box, would we know which mixture reached the sampler?

<a id="theory-13.5-p3"></a>
No. The fuel above the line and the air below are separate invented examples. Even for one fire, wind, dilution and particle loss intervene. The dashed arrow asks whether a fourth source contributes to the sample. Counting it separately could let more mixtures fit. §13.5.1 goes forward from fuel to smoke. §13.5.2 starts at the sampler and asks how far back we can go.

<a id="theory-13.5.1"></a>
## 13.5.1 Mixed fuel inventories

### A lost house is not a mass of fuel

<a id="theory-13.5.1-p1"></a>
After a fire we may have a count of destroyed buildings. California’s damage survey uses “destroyed” for more than 50% damage, and lists over 9,400 structures in that class for the Eaton Fire of January 2025 [[1]](#dins "CAL FIRE damage inspection layer, queried 26 December 2026 · Eaton Fire, class Destroyed (>50%), 9,419 records. The public layer has no field for mass or vehicles."). The class describes damage to the building. It does not say how many kilograms were there, or how many burned.

<a id="theory-13.5.1-p2"></a>
How much could burn in one house? A 2022 National Academies report works through a 1998 example house, adapted from an Environmental Protection Agency (EPA) list of materials. One table gives 30,272 kg of combustible material. The appendix prints 34,680 kg for the same house. Which should we use? Add up the seven combustible rows in the appendix and you get 30,273 kg. The printed appendix total is 4,407 kg too high for its own rows [[2]](#nasem "National Academies (2022) · p. 37, Table 3-2, and pp. 197–198, Table E-1 · Combustible mass of the 1998 example house. The row sum is ours. Both tables checked in the publisher’s edition."). The report does not explain the difference, so we cannot read it as extra fuel.

<a id="theory-13.5.1-p3"></a>
Even the consistent number is an engineering estimate for one example. It is the material present *before* a fire, without household contents or vehicles and without an uncertainty analysis [[2]](#nasem "National Academies (2022) · p. 37, Table 3-2, and p. 197 · Structural materials only, presented as an illustrative example without an uncertainty analysis."). Multiplying it by the number of destroyed buildings would not give the fuel consumed in a town.

### What do the maps assume?

<a id="theory-13.5.1-p4"></a>
The National Academies warned that fuel maps may mark urban land as unburnable, which leaves buildings and vehicles out [[2]](#nasem "National Academies (2022) · pp. 155–156 · Fuel data sets may identify urban areas as unburnable. Satellite methods often use one factor across land types."). A second assessment from that year described another route to error. The national inventory model it reviewed gave burned urban land a default load of *vegetation*, with emission factors for vegetation [[3]](#urbanski "Urbanski et al. (2022) · p. 155 (PDF 165), §5.4.8 · Default vegetative fuel loading and factors for burned urban areas in the National Emissions Inventory model described there."). Here the land counts, but as the wrong fuel. The authors judged an underestimate likely. Leaving out a positive contribution makes an otherwise correct total too low. A substituted row can err either way, depending on the substance.

<a id="theory-13.5.1-p5"></a>
Those statements describe practice in 2022. In December 2026 the California Air Resources Board documented separate estimates for structures and vehicles burned by wildfires from 2018 to 2024 [[4]](#carb "California Air Resources Board (2026) · pp. 1–2 · Structures and vehicles reported separately from vegetation, 2018–2024."). These are calculated from damage records, floor area, assumed vehicle counts, loads, fractions consumed and emission factors. They fill in the missing rows, but they are not measurements of smoke. So before you use an inventory, look for the row.

<a id="theory-13.5.1-p18"></a>
How much can the row matter in a real fire? For Eaton, McAvoy and others compared airborne laser surveys before and after the fire to estimate losses of building and vegetation volume. With assumed densities and burned fractions they turned it into 105 ± 30 kilotonnes of carbon from buildings and 57 ± 23 from vegetation [[5]](#mcavoy "McAvoy et al. (2026) · pp. 15 and 17–18, Tables 4 and 5, and p. 20 · Lidar volume loss converted with assumed combustible density, completeness and carbon fraction, uncertainties at one standard deviation. Vehicles are left out."). In this inventory a ledger of vegetation alone would miss about 65% of the sum of those central estimates. The surveys count vegetation up to 5 m tall only in wildland areas and taller vegetation in both wildland and urban areas. This is a modeled share of *carbon*, with vehicles left out. Nobody weighed the fuel that burned, and the share for particles could differ.

### Put the missing rows back

<a id="theory-13.5.1-p6"></a>
Section 13.1 gave [each fuel its own row](fire-emissions.md#theory-13.1.1-p5). For one row, let $L$ be the dry combustible stock in tonnes, $c$ the fraction consumed and $E$ the [emission factor](fire-emissions.md#theory-13.1.1-p2), here grams of primary fine particles per kilogram of dry material *consumed*. The emitted mass $m$ in kilograms is

<a id="theory-13.5.1-eq1"></a>
[Equation 13.5.1.1](#theory-13.5.1-eq1) · Emitted mass from one row

$$
m=L\,c\,E .
$$

<a id="theory-13.5.1-p7"></a>
The units work because one tonne at one gram per kilogram gives one kilogram. Here is the invented town. Its 40 t of building stock include 10 t of unidentified contents. Every row uses the same dry basis and particle size range, and no material appears twice.

| Fuel | Stock (t) | Consumed | Yield (g/kg) | Particles (kg) |
| --- | ---: | ---: | ---: | ---: |
| Plants (mapped vegetation) | 100 | 60% | 10 | 600 |
| Known building material | 30 | 50% | 20 | 300 |
| Vehicles | 4 | 50% | 30 | 60 |
| Unidentified contents | 10 | 0–100% | 0–40 | 0–400 |

The known rows add up to 960 kg. The map shows 600 and misses 360, or 37.5%.

### Could the map miss over half?

<a id="theory-13.5.1-p8"></a>
Leaving the last row blank would treat “unknown” as zero. Give it a range instead. Let $U$ be the kilograms of particles from the unidentified contents. If the map’s 600 kg is right for the plants, the share $z$ that the map misses is

<a id="theory-13.5.1-eq2"></a>
[Equation 13.5.1.2](#theory-13.5.1-eq2) · Share missed by the vegetation map

$$
z=\frac{360+U}{960+U} .
$$

<a id="theory-13.5.1-p9"></a>
At $U=400$ kg the share is 760/1360, or 55.9%. The map misses more than half only if $U$ is **more than 240 kg**. At exactly 240 kg it misses exactly half ([proof](#theory-13.5.1-eq3)). To exceed half with 10 t of stock, we need over 24 g of particles for each kilogram *present*. That is the fraction consumed times the yield. If all of it burns, a yield above 24 g/kg consumed is enough. If 80% burns, the yield must exceed 30 g/kg consumed. At 60% even our upper limit of 40 g/kg gives only half.

<a id="theory-13.5.1-fig1"></a>
<img src="../../images/interface-fires/charts.svg" width="430" alt="Two stacked panels from two separate invented exercises, not measurements. The upper panel plots the fine particle mass a vegetation-only map misses, in kilograms, against the percentage of unidentified building contents that is consumed. The possible range is a wedge. It is the single value 360 kilograms at zero percent and spreads to between 360 and 760 kilograms at 100 percent. From light to dark, the gray lines show 0, 24 and 40 grams emitted per kilogram consumed. A horizontal line at 600 kilograms, equal to the mapped emission, marks half of the total. The 40 gram line crosses it at 60 percent consumed. The 24 gram line only reaches it at 100 percent. The lower panel plots each source&#x27;s particle mass concentration against the vehicle concentration, both in micrograms per cubic meter. Every vertical slice adds to 12 and gives 48 nanograms of marker per cubic meter. As vehicles (blue) rise from 0 to 4, plants (green) rise from 4 to 8 and structures (orange) fall from 8 to 0. A vertical line at 2 marks one possible mixture, with 6 from plants, 4 from structures and 2 from vehicles." />

**Figure 13.5.1.1.** Two separate invented examples. Top, the particle mass the map misses as more of the unidentified contents burns. We allow any yield in the stated range at every positive fraction consumed. Each line gives a yield per kilogram consumed. The shaded wedge holds all those cases. The vertical axis starts at 300 kg. Read the values to compare them. At 760 kg the map misses just over twice the minimum of 360 kg. Above the horizontal line the map misses more than half. Read the lower panel when you reach the [air sample of §13.5.2](#theory-13.5.2-p6). Each vertical slice is one mixture that fits both readings. The marked slice at 2 is one of them and is not a best estimate.

<a id="theory-13.5.1-p10"></a>
So over half is *possible*. How likely is it? The wedge cannot say, because a range is not a probability. The answer also leans on the limit of 40 g/kg, which we assumed. Lower that limit to 24 or less and the map can never miss more than half. To reach 55.9% we need the highest yield and complete consumption together. To cross half, any combination above 24 g/kg of stock will do. For instance, 90% consumed at 30 g/kg gives 27 g/kg of stock.

<a id="theory-13.5.1-p11"></a>
Real yields may depend strongly on how things burn. In tests of building materials, emission factors for various combustion products often rose by factors of 10 to 50 when flames ran short of air [[2]](#nasem "National Academies (2022) · p. 55 · Factors in well-ventilated and under-ventilated flaming, conditions relevant to enclosure fires."). That range describes conditions relevant to enclosure fires. It gives us no specific multiplier for fine particles from a house burning in the open. It does warn against treating one yield as a property of the material alone.

### Ask about another substance

<a id="theory-13.5.1-p12"></a>
Keep the three known rows and the same fire. Now ask about a trace element. Suppose the fuels contain enough of the element that each kilogram consumed releases 0.01 g of it from plants, 1 g from buildings and 2 g from vehicles. (These yields are invented too.) Before you look at the table, guess what share the map misses.

| Known rows only | Plants | Buildings and vehicles | Missed by map |
| --- | ---: | ---: | ---: |
| Dry fuel consumed (t) | 60 | 17 | 22% |
| Fine particles (kg) | 600 | 360 | 37.5% |
| Trace element (kg) | 0.6 | 19 | 97% |

<a id="theory-13.5.1-p13"></a>
One map and one fire give three answers. The map may do for a rough fuel total and still miss nearly all of the element. Published factors for lead point the same way. An inventory of the Eaton and Palisades fires used 0.000187 g/kg for vegetation in its base case. The factors for structures (0.011 g/kg) and vehicles (0.0325 g/kg) were about 59 and 174 times as large [[6]](#schissel "Schissel et al. (2026) · Supporting Information, Table S3 (PDF 6–7) · Lead factors from Holder et al. (2023), also a source for the California inventory [4, p. 2]. Ratios calculated here."). These literature medians share a source with the California inventory. Neither inventory measured the factors at these fires.

<details class="theory-proof">
<summary>Show full derivation · When the map misses more than half</summary>

<a id="theory-13.5.1-p14"></a>
Use [Equation 13.5.1.1](#theory-13.5.1-eq1) for each known row. Plants give $100\times0.6\times10=600$ kg, buildings $30\times0.5\times20=300$ and vehicles $4\times0.5\times30=60$. The unidentified row gives $U=10\,c\,E$. It grows with both $c$ and $E$, so its limits are 0 and $10\times1\times40=400$ kg. Ask when the share in [Equation 13.5.1.2](#theory-13.5.1-eq2) exceeds one half. The denominator is positive, so multiplying by it keeps the direction of the inequality,

<a id="theory-13.5.1-eq3" tabindex="-1"></a>
[Equation 13.5.1.3](#theory-13.5.1-eq3) · The strict threshold

$$
\begin{aligned}
2(360+U)&>960+U ,\\
U&>240 ,\\
c\,E&>24 .
\end{aligned}
$$

Here $U$ is in kilograms and $cE$ in grams per kilogram of unidentified *stock*. Only the product sets the emitted mass. Burning 60% at 40 g/kg and burning everything at 24 g/kg both give 240 kg of particles, though they consume 6 and 10 t.

<a id="theory-13.5.1-p15"></a>
*What if the map is wrong about the plants?* Suppose 20 of its 100 t were never there. The real plants give 480 kg while the map still reports 600. The full total is $840+U$ and the map falls short by $240+U$. It now misses more than half only if $U$ exceeds 360 kg. Buildings and vehicles still supply $360+U$ kg. The extra 120 kg assigned to plants hide part of that omission, so the net error is smaller.

<a id="theory-13.5.1-p16"></a>
*What if the material is counted twice?* The town holds 40 t of building material, 30 known plus 10 unidentified. Enter all 40 in the building row *and* keep the last row, and the known total rises by 100 kg without any new fuel.

</details>

<a id="theory-13.5.1-p17"></a>
We now have a range for what left the ground. Could we narrow it by measuring the smoke?

<a id="theory-13.5.2"></a>
## 13.5.2 Attribution limits in a changing plume

### What rose faster than particle mass?

<a id="theory-13.5.2-p1"></a>
In January 2025 the Eaton Fire burned into the Los Angeles suburbs. At Pico Rivera, about 14 miles south of where it began, one instrument recorded elements in fine particles (PM₂.₅) hourly by X-ray fluorescence. Another estimated total PM₂.₅ by light scattering. Baliaka and others compared 5–7 January with a plume interval from 10:00 on 8 January to 10:00 on 11 January, local time [[7]](#baliaka "Baliaka et al. (2026) · Supplement S1.1, S2.1, S2.3 and S3 (PDF 2–5) · Site, hourly X-ray fluorescence and comparison intervals.").

| Period mean | Comparison | Plume | Reported ratio |
| --- | ---: | ---: | ---: |
| PM₂.₅ (µg/m³) | 14 | 66 | 4.59 |
| Lead in PM₂.₅ (ng/m³) | 0.86 | 75 | 86.82 |

<a id="theory-13.5.2-p2"></a>
Lead rose to about 87 times its comparison mean. Fine particle mass rose to less than five times its own [[7]](#baliaka "Baliaka et al. (2026) · Supplement Table S1 (PDF 21) · Period means and enhancement ratios. Lead converted from µg/m³ to ng/m³."). We use the published ratios because the printed means are rounded. The table gives neither the number of valid hours nor the spread within each period.

<a id="theory-13.5.2-p3"></a>
Did buildings supply the extra lead? The comparison already includes 7 January, the windy day the fire began, when silicon spiked without a visible rise in lead [[7]](#baliaka "Baliaka et al. (2026) · pp. 1 and 3 and Supplement S3 (PDF 5) · Ignition on 7 January. See also supplement Figures S1–S2 (PDF 11–12) for silicon and lead."). That soil dust is a poor match for the later lead peak. The comparison cannot rule out ash lifted later or an industrial source. We have no independent measurement of the mass each fuel lost that we can pair with this sample. And the [carbon estimate](#theory-13.5.1-p18) covers a different substance and a whole fire.

### From the ground to the monitor

<a id="theory-13.5.2-p4"></a>
Take just the known rows in our town. Plants emit 600 kg and buildings and vehicles emit 360 kg. Suppose each kilogram from buildings and vehicles contributes five times as much to the average particle concentration at one site as a kilogram from the plants, perhaps because [one plume rose higher](plume-rise.md#theory-13.2-p3). Compare the same interval and size range, with no added particles. Buildings and vehicles supply $5\times360/(600+5\times360)$, or 75% of the sample above background, despite supplying only 37.5% of the emissions. Reverse the advantage and their share drops to 10.7%.

<a id="theory-13.5.2-p5"></a>
So a share at the monitor cannot check the ledger until we know what happened on the way. Put the town aside and ask what the air alone can tell us.

### One total and one marker

<a id="theory-13.5.2-p6"></a>
For the air example, choose an invented chemical compound as our marker. We measure just that compound. The Pico Rivera record measured an element, lead, across its different chemical forms. Above background, our invented sample holds 12 µg/m³ of particles, and 48 ng/m³ of that mass is the marker. Call the particle concentrations from plants, structures and vehicles $P$, $S$ and $V$, all in µg/m³. The marker carried by each microgram of a source’s particles is that source’s *profile*. The emission factor in §13.5.1 used kilograms of fuel consumed as its basis. Here we divide by the particle mass in the sample. Suppose we know the profiles *at the sampler*. They are 2, 5 and 8 ng/µg for plants, structures and vehicles. A [receptor model](../climate/receptor-models.md#theory-9.4.1-eq1) adds up the sources, once for mass and once for the marker [[8]](#sp "Seinfeld & Pandis (2016) · p. 1053 (PDF 1081), Eq. 26.7 · Species concentration at a receptor as a sum of source contributions times mass fractions."),

<a id="theory-13.5.2-eq1"></a>
[Equation 13.5.2.1](#theory-13.5.2-eq1) · Mass and marker at the sampler

$$
\begin{aligned}
P+S+V&=12 ,\\
2P+5S+8V&=48 .
\end{aligned}
$$

<a id="theory-13.5.2-p7"></a>
We have two equations for three unknowns, and no concentration can be negative. How much choice that leaves depends on the readings. Here $V$ can be anything from 0 to 4, and the others [follow](#theory-13.5.2-p19),

<a id="theory-13.5.2-eq2"></a>
[Equation 13.5.2.2](#theory-13.5.2-eq2) · Every mixture that fits

$$
\begin{aligned}
P&=4+V ,\\
S&=8-2V ,\\
0&\le V\le4 .
\end{aligned}
$$

<a id="theory-13.5.2-p8"></a>
Plants supply 4 to 8 µg/m³, structures 0 to 8 and vehicles 0 to 4. Read one vertical slice of the [lower chart](#theory-13.5.1-fig1) for each choice of $V$. The two ends are the two boxes on the [knowledge graph](#theory-13.5-fig2). One microgram from plants and one from vehicles carry the same marker as two from structures, so trading them changes neither reading. Measuring the same two quantities more precisely would not help.

<a id="theory-13.5.2-p9"></a>
Yet something survives. Structures and vehicles *together* supply $8-V$, which is **4 to 8 µg/m³**. Plants alone would bring 24 ng/m³ of marker, not 48. So under these assumptions some of the smoke came from buildings or vehicles, though neither one is required.

### The smoke gets older

<a id="theory-13.5.2-p10"></a>
Now take 2, 5 and 8 as profiles measured only in fresh smoke. Let the real mixture be 6 from plants, 4 from structures and 2 from vehicles. On the way a quarter of each source’s marker changes into another compound that stays in the particles. Assume total particle mass stays the same. The vehicle hexagon in the knowledge graph keeps six of its eight dots. The sampler reads 12 µg/m³ and 36 ng/m³. A change of chemical form alone would leave the amount of elemental lead unchanged if all the lead stayed in the sampled particles. If we still use the fresh profiles, 2, 5 and 8, we find 8 to 10 µg/m³ from plants. The true value, 6, is not in that range, and yet the fit is perfect. Multiply the profiles by 3/4 as well, to 1.5, 3.75 and 6, and the original range of 4 to 8 comes back.

<a id="theory-13.5.2-p11"></a>
Dilution with clean air would have done no such harm. If all sources dilute equally, it lowers particle and marker concentrations by [the same factor](smoke-aging.md#theory-13.3.1-p5). The trouble starts when one of them changes by itself. That is why this kind of balance assumes that profiles stay constant and species do not react on the way, and that no important source is left out [[8]](#sp "Seinfeld & Pandis (2016) · p. 1055 (PDF 1083) and p. 1059 (PDF 1087) · Assumptions of the chemical mass balance, and its limits for species produced or consumed in transport.").

### Dust can remove the floor

<a id="theory-13.5.2-p12"></a>
Now leave a source out. Return to 48 ng/m³ and let wind lift dust or old ash that also carries 8 ng/µg. Then 8 µg/m³ from plants and 4 from dust fit both readings, with no smoke from buildings or vehicles at all. The lower limit, or floor, of 4 is gone. How rich must the other source be to do that? Let $X=S+V$, and let $h$ be the highest marker content in ng/µg among *all other* sources, plants included. Allow each source to supply as much as the readings permit. Of the two sources we want to bound, vehicles carry the most marker, 8 ng/µg. For $2\le h\le4$ the least that buildings and vehicles can supply [is](#theory-13.5.2-p22)

<a id="theory-13.5.2-eq3"></a>
[Equation 13.5.2.3](#theory-13.5.2-eq3) · A conditional floor

$$
X_\text{min}=\frac{12(4-h)}{8-h} .
$$

<a id="theory-13.5.2-p13"></a>
Here 12 is the particle concentration and 4 is the sample’s average marker content, 48/12 in ng/µg. At $h=2$ the floor is 4 µg/m³. At 3 it is 2.4, and from 4 upward there is none. A source at 4 could explain it alone. A richer one could mix with plants at 2. Even plants alone would fit if their true profile were 4 instead of 2.

<a id="theory-13.5.2-p29"></a>
A rich source also has to be plentiful. Removing the floor took 4 µg/m³ of dust carrying 8 ng/µg. Suppose separate evidence limits this dust to 1 µg/m³, and plants are the only other source besides buildings and vehicles. Then buildings and vehicles must still supply at least [3 µg/m³](#theory-13.5.2-p30).

<a id="theory-13.5.2-p14"></a>
This rival is real. Metals in wildland smoke can come from plants, from soil and from earlier pollution [[3]](#urbanski "Urbanski et al. (2022) · pp. 153–154 (PDF 163–164), §5.4.7 · Origins of metals in wildland fire smoke."). In 2022 the National Academies still listed tracers specific to interface fires as a research need [[2]](#nasem "National Academies (2022) · p. 80 · Tracers that would show the influence of interface fires are a research need.").

### Which second marker would help?

<a id="theory-13.5.2-p15"></a>
Go back to three sources with known profiles. Compare two candidates for a second marker, both in ng/µg for plants, structures and vehicles. One has 1, 2 and 3. The other has 1, 2 and 6. The first reads 20 ng/m³ for *every* mixture in [Equation 13.5.2.2](#theory-13.5.2-eq2), however well we measure it. The second reads $20+3V$. A reading of 26 gives $V=2$, and so 6, 4 and 2 µg/m³. Different numbers for different sources are not enough. The new marker must break the trade of one plus one for two ([proof](#theory-13.5.2-eq4)).

<a id="theory-13.5.2-p16"></a>
Does that settle it? Suppose 3 ng/m³ of the second marker changed into another particle compound on the way. Particle mass and the first marker stay fixed. We would read 23 and conclude $V=1$, with 5 from plants and 6 from structures. That answer looks reasonable, fits exactly and is wrong. All three readings went into the fit. A negative mass could still warn us, but here all three masses are positive.

If dust matches vehicles on both markers, replacing all 2 µg/m³ of vehicle particles with dust leaves all three readings unchanged. We need [a reading kept out of the fit](../climate/receptor-models.md#theory-9.4.1-p42), and profiles appropriate to the age of the smoke.

### Change the yield or the marker reading

<a id="theory-13.5.2-p17"></a>
Can the map miss more than half at a yield limit of 20 g/kg? The second calculation uses one marker, with the original profiles of 2, 5 and 8 ng/µg. It takes one reading at a time, 48 and then 36 ng/m³, always with 12 µg/m³ of particles. On the line beginning `for marker in`, change `(48, 36)` to `(72, 24, 97)`. Before you run it, predict which mixtures fit each reading. At 72, could there be no smoke from vehicles?

```python
# Invented. Dry t × g/kg → kg
vegetation = 100 * 0.60 * 10
structures = 30 * 0.50 * 20
vehicles = 4 * 0.50 * 30
unknown = 10  # dry t, contents
print("Missed kg")
print("Over half possible?")
for cap in (40, 20):
    low = structures + vehicles
    high = low + unknown * cap
    print(
        f"{cap} g/kg:",
        f"{low:.0f}-{high:.0f}",
        high > vegetation,
    )

print("Plant structure vehicle")
print("All three in µg/m³")
mass = 12  # µg/m³
for marker in (48, 36):
    print(f"{marker} ng/m³")
    if not (
        2 * mass <= marker
        <= 8 * mass
    ):
        print("No mixture fits")
        continue
    extra = marker - 2 * mass
    pair = extra / 3  # s + 2v
    least = max(0, pair - mass)
    most = pair / 2
    for v in (least, most):
        s = pair - 2 * v
        p = mass - pair + v
        print(
            f"{p:5.1f}",
            f"{s:9.1f}",
            f"{v:7.1f}",
        )
```

```text
Missed kg
Over half possible?
40 g/kg: 360-760 True
20 g/kg: 360-560 False
Plant structure vehicle
All three in µg/m³
48 ng/m³
  4.0       8.0     0.0
  8.0       0.0     4.0
36 ng/m³
  8.0       4.0     0.0
 10.0       0.0     2.0
```

<a id="theory-13.5.2-p28"></a>
At 20 g/kg the map can miss at most 560 kg, less than the 600 it shows. Now the marker. At 72 ng/m³ vehicles must supply at least 4 µg/m³. Without them, even 12 µg/m³ from structures would carry only 60 ng/m³. The mixtures run from 0, 8 and 4 µg/m³ for plants, structures and vehicles to 4, 0 and 8. Plants run out at the first end and structures at the second.

At 24 ng/m³ the program prints one mixture twice. The particles average 24/12 = 2 ng/µg, which is the plant profile. Any smoke from structures or vehicles would raise that average, so both must be zero. The two ends have met. Add 96 to the list of readings as well. They meet there too, where the average is 8 and only vehicles fit. Between 24 and 96, many mixtures fit. At 97 ng/m³ none does, because no mix of these sources can average more than 8 or less than 2. Then a reading, the background, a profile or the list of sources must be wrong. The failed fit does not say which.

<a id="theory-13.5.2-p18"></a>
Now doubt the background. Put the readings back to `(48, 36)` and set `mass = 10`, as if another 2 µg/m³ of the particles had come with the outside air and carried none of the marker. For 48 ng/m³, the vehicle end now has 5.3 µg/m³ from plants and 4.7 from vehicles. Vehicles carry more marker per microgram than structures, so the mixture with vehicles and no structures gives the smallest combined contribution. That minimum has risen from 4 to 4.7, although nothing about the smoke changed.

<details class="theory-proof">
<summary>Show full derivation · The mixtures, the second marker and the floor</summary>

<a id="theory-13.5.2-p19" tabindex="-1"></a>
*Every mixture.* Units first. A profile in ng/µg times a concentration in µg/m³ gives ng/m³. Subtract twice the first line of [Equation 13.5.2.1](#theory-13.5.2-eq1) from the second to get $3S+6V=24$, so $S=8-2V$. Put this in the first line and $P=4+V$. No concentration can be negative. $V\ge0$ sets one end and $S\ge0$ gives $V\le4$. Plants are positive throughout this case. At other readings plants can set an end instead. At 72 ng/m³ the same steps give $S=16-2V$ and $P=V-4$. Now $P\ge0$ sets the lower end, $V\ge4$, and $S\ge0$ sets the upper, $V\le8$. The ends meet when both limits allow only the same $V$. At 24, $S=-2V$, so $S\ge0$ needs $V\le0$ while $V\ge0$ still holds. Only $V=0$ is left. At 96, $S=24-2V$ and $P=V-12$ need $V\le12$ and $V\ge12$. Beyond either reading the limits cross, and no $V$ satisfies both.

<a id="theory-13.5.2-p20"></a>
*Older smoke.* With 36 in place of 48, the same step gives $3S+6V=12$. Then $S=4-2V$ and $P=8+V$, with $V$ from 0 to 2. If all three profiles fall by the same quarter, divide the marker line by 0.75 and Equation 13.5.2.1 returns.

<a id="theory-13.5.2-p21"></a>
*A second marker.* Let its profile be $g_\text{P}$, $g_\text{S}$ and $g_\text{V}$, and its reading $Y$. Put Equation 13.5.2.2 into the sum of the three contributions,

<a id="theory-13.5.2-eq4" tabindex="-1"></a>
[Equation 13.5.2.4](#theory-13.5.2-eq4) · When a second marker helps

$$
\begin{aligned}
Y&=4g_\text{P}+8g_\text{S}\\
&\quad+V(g_\text{P}-2g_\text{S}+g_\text{V}) .
\end{aligned}
$$

The bracket must differ from zero. For 1, 2 and 3 it is $1-4+3=0$. For 1, 2 and 6 it is 3. This is the [blended source of §9.4](../climate/receptor-models.md#theory-9.4.1-p21), where the blend is now a real kind of fuel.

<a id="theory-13.5.2-p22" tabindex="-1"></a>
*The floor.* Buildings and vehicles supply $X$ and carry at most 8 ng/µg. Everything else supplies $12-X$ and carries at most $h$. The marker cannot exceed what these limits allow,

<a id="theory-13.5.2-eq5" tabindex="-1"></a>
[Equation 13.5.2.5](#theory-13.5.2-eq5) · Limit on the marker for $h<8$

$$
\begin{aligned}
48&\le 8X+h(12-X) ,\\
X&\ge\frac{48-12h}{8-h} .
\end{aligned}
$$

The step divides by $8-h$, which is positive for $h<8$. Vehicles with the richest other source reach the limit exactly, so for $2\le h\le4$ it is the smallest possible value. For $h>4$ use $24/(h-2)$ µg/m³ from the richest other source and the rest from plants. This reaches 4 ng/µg without buildings or vehicles, even when $h\ge8$ and the division no longer applies. A source poorer than plants leaves $h=2$, so the floor stays at 4, although the range for plants can widen.

<a id="theory-13.5.2-p30" tabindex="-1"></a>
*A limit on the dust.* Subtract twice the mass line from the marker line again, now with dust at 8 ng/µg. Each µg/m³ of dust supplies 6 of the 24 ng/m³ that plants leave unexplained, just as vehicles do. With 1 µg/m³ of dust, $3S+6V=18$. Since $3S\le6S$, we have $6X\ge18$ and $X\ge3$. Less dust leaves more to explain, so 3 is the least for any amount up to 1. Plants at 8, vehicles at 3 and dust at 1 reach it, with 12 µg/m³ of particles and $16+24+8=48$ ng/m³ of marker.

</details>

### The morning after

<a id="theory-13.5.2-p23"></a>
One last invented case brings back [carbon monoxide as the tracer](smoke-aging.md#theory-13.3.1-p1). At a site in town the backgrounds are already subtracted and we report dry air volumes at the same temperature and pressure. The wind picked up at 07:00 and nothing more burned overnight. Did the share of smoke from buildings triple?

| Above background | 18:00 | 08:00 |
| --- | ---: | ---: |
| CO (ppb) | 400 | 100 |
| Marker (ng/m³) | 80 | 60 |
| Marker per CO (ng/m³ per ppb) | 0.20 | 0.60 |

<a id="theory-13.5.2-p24"></a>
If both started with the same marker per unit of conserved excess CO and only dilution acted, a quarter of 80, or 20 ng/m³, would remain. The other 40 need an explanation. Dust or ash lifted at 07:00 could supply all of it if it entered the sampled size range with negligible CO. Smoke from a different part of the fire could too. The marker fell from 80 to 60, but that does not mean less was added. And if the morning CO background was really 50 ppb lower, excess CO was 150 ppb. Dilution would leave 30 ng/m³ and the observed ratio would double to 0.40 instead of tripling. Lower the assumed morning background by 200 ppb instead, if the recorded background allows it. Excess CO becomes 300 ppb, and 60 divided by 300 gives the evening ratio of 0.20. Even the rise disappears. The ratio alone cannot tell us whether the share from buildings changed at all.

<a id="theory-13.5.2-p25"></a>
What would separate the explanations? Dust often shows up in coarser particles and brings soil elements with it. A site upwind shows what was already in the air. Samples from later windy days, after the smoke has gone, show what the ground can still supply.

### Back to the houses

<a id="theory-13.5.2-p26"></a>
So what did the lead at Pico Rivera show? The particles carried more lead per unit mass in the plume interval. The authors group the lead with other elements as “urban materials” and link it to vehicles, electronics and building materials together [[7]](#baliaka "Baliaka et al. (2026) · p. 3 and Supplement S6 (PDF 8) · The urban materials factor holds all of the measured lead. In background air the same factor reflects resuspension or industrial emissions."). The same group of elements also appears in ordinary air, from lifted dust or industry. The fit points us toward urban sources, but the lead used in the fit cannot independently confirm that label. It does not give a number of houses, a mass of fuel or a share for buildings alone.

> Name the substance before you judge the map. Show how much the answer depends on unidentified fuel. In our three-source sample, buildings and vehicles together supplied at least 4 µg/m³. With enough marker-rich dust even that lower limit falls to zero.

<a id="theory-13.5.2-p27"></a>
This chapter began with one known fuel, [white pine needles](fire-emissions.md#theory-13.1-p1). Even there, the researchers inferred how much burned in each phase from the carbon in the smoke. As smoke rises, spreads and ages, each step hides something about the one before. At the edge of a town even the fuel is uncertain. Which single measurement, on the ground or in the air, would take you furthest back along that path? Now suppose all you know is that a hill has disappeared from view. [What would identify fog](fog-visibility.md#theory-14.1.2-p1) when smoke can hide the same hill?

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="dins"></a>
[1] California Department of Forestry and Fire Protection (2025). Damage inspection data, public layer DINS_2025_Eaton_Public_View. [Damage records](https://services1.arcgis.com/jUJYIo9tSA7EHvfZ/arcgis/rest/services/DINS_2025_Eaton_Public_View/FeatureServer/0), queried 26 December 2026. Return to [the damage class](#theory-13.5.1-p1).

<a id="nasem"></a>
[2] National Academies of Sciences, Engineering, and Medicine (2022). *The Chemistry of Fires at the Wildland-Urban Interface*. The National Academies Press. [doi:10.17226/26460](https://doi.org/10.17226/26460). P. 37, [Table 3-2](https://www.nationalacademies.org/read/26460/chapter/5); pp. 55 and 80; pp. 155–156, [chapter 7](https://www.nationalacademies.org/read/26460/chapter/9); pp. 197–198, [Table E-1](https://www.nationalacademies.org/read/26460/chapter/15). Return to [the two totals](#theory-13.5.1-p2), [what the example leaves out](#theory-13.5.1-p3), [the maps](#theory-13.5.1-p4), [the supply of air](#theory-13.5.1-p11) or [the missing tracers](#theory-13.5.2-p14).

<a id="urbanski"></a>
[3] S. P. Urbanski, S. M. O’Neill, A. L. Holder, S. A. Green and R. L. Graw (2022). Emissions. In D. L. Peterson, S. M. McCaffrey and T. Patel-Weynand, eds., *Wildland Fire Smoke in the United States: A Scientific Assessment*. Springer. [doi:10.1007/978-3-030-87045-4_5](https://doi.org/10.1007/978-3-030-87045-4_5). Chapter 5, pp. 153–155. Return to [the substituted fuel](#theory-13.5.1-p4) or [metals in wildland smoke](#theory-13.5.2-p14).

<a id="carb"></a>
[4] California Air Resources Board (2026). *Inventory of Emissions from Structures and Vehicles Burned by Wildfires (HOMESITE Wildfire)*. [Version of 16 December 2026](https://ww2.arb.ca.gov/sites/default/files/2026-12/Wildfire-Structures%26Vehicles_EmissInv_Tech-Doc%28v2026-12-16%29_2.pdf). Pp. 1–2. Return to [the separate rows](#theory-13.5.1-p5).

<a id="mcavoy"></a>
[5] S. McAvoy, A. Agarwal, N. Driscoll and F. Kuester (2026). Volumetric impact characterization of the 2025 Palisades and Eaton fires using aerial LiDAR. *Remote Sensing* 18(17), 2943. [doi:10.3390/rs18172943](https://doi.org/10.3390/rs18172943), CC BY 4.0. P. 15; p. 17, Table 4; p. 18, Table 5; p. 20. Return to [the modeled carbon](#theory-13.5.1-p18).

<a id="schissel"></a>
[6] C. Schissel and others (2026). Fine spatial and temporal scale fuel and emissions inventories for the Eaton and Palisades Wildland Urban Interface (WUI) Fires. *ACS ES&T Air* 3, 156–164. [doi:10.1021/acsestair.5c00287](https://doi.org/10.1021/acsestair.5c00287). [Supporting Information](https://doi.org/10.1021/acsestair.5c00287.s001), Table S3 (PDF 6–7). We could not open the main article. Return to [the lead factors](#theory-13.5.1-p13).

<a id="baliaka"></a>
[7] H. D. Baliaka, R. X. Ward, S. M. Raffuse and others (2026). Fire at the boundary: Airborne toxic metals from the 2025 Los Angeles urban firestorm. *Science Advances* 12(44), eaei4455. [doi:10.1126/sciadv.aei4455](https://doi.org/10.1126/sciadv.aei4455), CC BY 4.0. [Open copy and supplement](https://authors.library.caltech.edu/records/gwfd5-qf768). Pp. 1 and 3, supplement S1–S3, S6, Figures S1–S2 and Table S1. Return to [the site](#theory-13.5.2-p1), [the ratios](#theory-13.5.2-p2), [the comparison’s limits](#theory-13.5.2-p3) or [what the lead showed](#theory-13.5.2-p26).

<a id="sp"></a>
[8] J. H. Seinfeld and S. N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. Wiley, ISBN 9781118947401. P. 1053, Eq. 26.7; pp. 1055 and 1059. Return to [the balance](#theory-13.5.2-p6) or [its assumptions](#theory-13.5.2-p11).
