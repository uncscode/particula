# In two CLOUD8 chamber runs, the initial SO₂ covers about half the particle growth if loss occurs late

![In CLOUD8 run 1249.03, the measured dry volume gain was 11.66 µm³/cm³. With uniform particle loss after growth, complete conversion of the initial SO₂ to ammonium sulfate could account for 4.83 µm³/cm³.](../../../images/cloud8-sulfur/toc.svg)

How much can aerosol particles grow in a cloud that receives no fresh sulfur? In the CLOUD chamber at CERN, [Hoyle and colleagues](https://doi.org/10.5194/acp-16-1693-2016) supplied sulfur dioxide (SO₂) and ozone throughout their experiments. We asked how much of the measured dry volume gain the initial SO₂ alone could explain. If particles were lost uniformly across sizes after growth, complete conversion to ammonium sulfate would account for **41% in CLOUD8 run 1249.03 and 54% in run 1249.09**. If particles disappeared first, fewer would share the sulfur. The experiment’s correction for missing particles would then amplify the apparent gain.

We used Particula to test whether settling could remove enough particles early on. We also simulated what would happen if the dry residues entered a second cloud. In one ascent, extra sulfate increased the number of droplets at least 3 µm across while reducing the number at least 6 µm across.

## Hoyle and colleagues found that particles grew as the chamber cloud formed

When the researchers lowered the chamber pressure, the air cooled and water condensed on aerosol particles. Ozone [oxidized dissolved SO₂](../../../theory/chemistry/aqueous-chemistry.md#theory-2.5.3-p1) to sulfate. After the droplets evaporated, the sulfate remained on the particles. The authors asked how well reaction rates measured in bulk water could predict growth inside these small droplets. Their model generally captured growth on acidic seeds. On more neutral seeds, the result depended strongly on how much ammonia could enter the droplets and raise their pH.

The researchers measured dry particle size distributions before and after each expansion. Fewer particles remained after the cloud. Some left with the air as pressure fell. Others could settle or strike a wall. To compare volumes at the original count, the authors multiplied the final particle volume by the ratio of initial to final particle number, then subtracted the initial volume. A change in which particles survive can therefore change the reported gain.

The original model used measured gas histories. We asked what would happen if an isolated cloud started with the SO₂ listed in [Tables 4 and 5](https://acp.copernicus.org/articles/16/1693/2016/acp-16-1693-2016.pdf#page=13) and received no more. Four warm chamber expansions had the smallest sulfur inventories of the 31 reported experiments. We identify each expansion by its CLOUD8 run number.

## With late loss, the initial supply falls short in runs 1249.03 and 1249.09

First, estimate the maximum volume of dry ammonium sulfate the gas could supply. Convert every SO₂ molecule and provide enough ammonia to neutralize the product. Keep the original dry seed volume unchanged. If the pressure drop removes the same fraction of gas and particles, it leaves the sulfur available per particle unchanged. Uniform loss after growth also leaves the mean volume per particle unchanged.

In runs 1249.03 and 1249.09, this calculation leaves about 7 µm³ of dry volume per cm³ of air unexplained. In runs 1306.20 and 1306.27, the differences are small compared with the particle sizing uncertainty.

![Measured gain and maximum gain from initial SO₂, in µm³/cm³ of initial air. Run 1249.03 pairs 11.66 with 4.83, run 1249.09 pairs 15.67 with 8.52, run 1306.20 pairs 4.11 with 4.15, and run 1306.27 pairs 3.22 with 3.40.](../../../images/cloud8-sulfur/inventory.webp)

*Under uniform loss after growth, runs 1249.03 and 1249.09 would need more sulfur per surviving particle.* We read the measured gains from [Figure 10a](https://acp.copernicus.org/articles/16/1693/2016/acp-16-1693-2016.pdf#page=16). Whiskers show ±5% for reading the graph. The authors separately estimate volume uncertainties of about 14% above 50 nm dry diameter and 22% below it.

How much of that maximum could the droplets capture before evaporating? To test incomplete uptake, we calibrated a simple Particula tracer separately for each expansion. We chose the exposure so that holding SO₂ constant reproduced the authors’ modeled gain. We then let the same droplets deplete a shared gas supply. The predicted gains fell in all four runs relative to the constant SO₂ case.

**Depletion reduces growth for the same droplet history.** All volumes are in µm³/cm³ of initial air. The first two volume columns are readings of the authors’ measured and modeled series in Figure 10. The tracer models sulfur capture and converts the captured mass to a dry salt equivalent.

| CLOUD8 run | SO₂ (ppb) | Measured gain | Hoyle model | Finite tracer |
|---|---:|---:|---:|---:|
| 1249.03 | 1.3 | 11.66 | 4.97 | 3.10 |
| 1249.09 | 2.3 | 15.67 | 12.34 | 6.52 |
| 1306.20 | 1.1 | 4.11 | 4.33 | 2.69 |
| 1306.27 | 0.9 | 3.22 | 4.94 | 2.61 |

## Early particle loss can increase the corrected volume gain

Suppose half the particles disappear before oxidation while the gas stays behind. The survivors can each receive twice as much sulfate. The count correction then assigns that larger gain to the original population. Losing mostly small particles increases the apparent gain further because the survivors started larger.

For run 1249.03, suppose all additional particle loss occurred uniformly across sizes before oxidation, and all the initial SO₂ became ammonium sulfate. To explain the entire gain, at most 41% of the particles left after depressurization could still be present when uptake began. Even if the survivors keep all the seed material, at most 50% could remain. Particula settling calculations leave considerably more particles in the air.

**Settling leaves too many survivors at the tabulated conditions.** Fractions exclude particles lost with air during depressurization. The first two rows assume complete conversion and all additional particle loss before uptake.

| Fraction remaining | 1249.03 | 1249.09 |
|---|---:|---:|
| Maximum with uniform loss | 41.4% | 54.3% |
| Maximum if all seed volume remains | 49.8% | 67.4% |
| Modeled in well-mixed air after 300 s | 87.3% | 91.6% |
| Lowest modeled in still air after 360 s | 76.5% | 85.1% |
| Lowest modeled in still air after 600 s | 60.8% | 75.1% |

Could longer settling times or measurement uncertainty close the gap? The paper describes evaporation in [4–6 minutes](https://acp.copernicus.org/articles/16/1693/2016/acp-16-1693-2016.pdf#page=4) and elsewhere cites [400–600 seconds](https://acp.copernicus.org/articles/16/1693/2016/acp-16-1693-2016.pdf#page=12). We tested both ranges, assumed that all settling preceded oxidation, and let the survivors retain all the initial seed sulfur. We also increased the estimated SO₂ supply and reduced the growth needed to explain the measurements.

**Under these extreme assumptions, the initial supply covers the gain at 240 s in run 1249.09. In run 1249.03 it takes the longest interval tested, 600 s.** Positive values give the remaining deficit in µm³/cm³. Negative values mean the assumed inventory could cover the adjusted gain.

| Most favorable settling and sizing assumptions | 1249.03 | 1249.09 |
|---|---:|---:|
| 240 s | +2.31 | −0.09 |
| 360 s | +1.40 | −1.16 |
| 500 s | +0.07 | −2.58 |
| 600 s | −1.13 | −3.73 |

The 600 s extreme holds liquid water at its peak for the entire interval. Real droplets grow, react, and settle together. The [loss calculation](methods.md) shows why even a precise final count would leave the sequence uncertain.

## In a simulated second cloud, more droplets reach 3 µm and fewer reach 6 µm

The chamber study measured dry growth across each expansion. The second cloud is hypothetical. To ask how sulfur supply might affect the next cloud, we simulated two versions of the first cloud based on run 1249.09. In one, droplets depleted a finite SO₂ supply. In the other, we held the SO₂ concentration constant. We shared the new salt equally among activated seeds in each simulation and applied only the common loss of gas and particles during expansion. We then placed each population in fresh moist air rising at 1 m/s.

After 120 m of ascent, maintaining SO₂ in the first cloud put more droplets between 3 and 6 µm. The finite supply left a cluster of particles just below 1 µm and a larger tail above 6 µm. The left panel groups particles by wet diameter. The right panel counts all particles at or above each diameter.

![Simulated wet sizes and cumulative counts after 120 m of ascent in a second cloud based on run 1249.09. With SO₂ maintained, the distribution peaks near 3.5 µm. With finite gas it includes a submicrometer peak and more droplets above 6 µm.](../../../images/cloud8-sulfur/sizes.webp)

*Changing the counting threshold reverses the comparison.* Switching from finite to maintained SO₂ raised the count at or above 3 µm from 3,319 to 4,751 droplets/cm³. At or above 6 µm, the count fell from 319 to 139 droplets/cm³. Dotted lines mark the two thresholds. The curves use the calibrated tracer exposures.

To count just the droplets from 3 to under 6 µm, subtract the count at 6 µm and above from the count at 3 µm and above. Using the rounded counts gives 3,319 − 319 = 3,000 droplets/cm³ with finite SO₂ and 4,751 − 139 = 4,612 with maintained SO₂. The increase of 1,612 droplets/cm³ in this band outweighs the decrease of 180 droplets/cm³ at larger sizes, leaving a net gain of 1,432 droplets/cm³ at or above 3 µm.

Extra salt can help more particles take up water. As more droplets grow, they compete for vapor. The result also depends on where we sample. At 50 m the maintained case still had 257 fewer droplets/cm³ at or above the 3 µm threshold. By 65 m it had 471 more. A count at one height cannot tell us how many droplets crossed their activation threshold earlier.

## The chemistry changes the size of the effect

Equal sharing gives every activated seed the same added volume. We replaced that assumption with a calculation of acidity, ozone transport, and oxidation in each size class. Two alternative fits raised the ammonia supply or reaction rates to approximate the authors’ modeled growth in runs 1249.03 and 1249.09. In each fit we varied the initial size distribution, water history, and ascent conditions across 64 paired simulations.

In run 1249.09, both fits gave more droplets between 3 and 6 µm and fewer at or above 6 µm when SO₂ was maintained. When ammonia could also run out, the median count difference fell to zero, though the largest difference at or above 3 µm was still about 15 droplets/cm³. In 1306.20, with a different seed population and a faster ascent, the median paired difference in counts at or above 3 µm was negative.

**The simulated shift depends on the first cloud and the updraft.** Entries are median paired differences in droplets/cm³ at 120 m, maintained minus finite SO₂. The ascent speeds center on 1 m/s for 1249.09 and 2 m/s for 1306.20. The first two size classes are disjoint. We took each median separately, so they need not sum to the last column.

| Run and chemistry | 3 to under 6 µm | At least 6 µm | At least 3 µm |
|---|---:|---:|---:|
| 1249.09, nominal | +137 | −39 | +93 |
| 1249.09, ammonia fit | +318 | −72 | +234 |
| 1249.09, rate fit | +305 | −67 | +226 |
| 1249.09, finite ammonia | ≈0 | ≈0 | ≈0 |
| 1306.20, ammonia fit | ≈0 | ≈0 | −37 |

The two fits required 2.3 times the estimated gas ammonia or 4.3 times the nominal oxidation rates. These factors depend on [how readily ammonia ionizes in cold droplets](methods.md). Of 32,768 chemistry cases, 3,569 came within 20% of the original model’s volume gain. None also passed our [pH and ammonium tests](methods.md), whether we counted only ammonium from gas uptake or included an additional source as sulfate formed. These scenarios test consequences of different growth histories. They cannot identify the chamber chemistry.

## A larger sulfate difference can produce a smaller count difference

The 64 pairs above use the tabulated water content at the midpoint of a cloud pulse. A skewed pulse can peak earlier or later. For 16 settings from run 1249.09, we instead prescribed the peak water content at three values spanning the rounding interval of the published value. We redistributed water among the seeds to keep the modeled median wet diameter fixed.

Comparing the endpoints, 0.85 and 0.95 g/m³, higher peak water increased the difference in sulfate production but reduced the difference in counts at or above 3 µm in all 16 ammonia-fit pairs. In one pair the count difference reached its minimum at 0.90 g/m³. Finer size and time resolution preserved the direction of the [two smallest and two largest decreases](methods.md).

![Across 16 paired comparisons based on run 1249.09, increasing peak water raises the median extra dry volume from 2.50 to 3.06 µm³/cm³ and reduces the median extra count at or above 3 µm from 309 to 167 droplets/cm³.](../../../images/cloud8-sulfur/water.webp)

*The two clouds respond differently to higher peak water in the first cloud.* Both panels show paired differences (maintained minus finite SO₂). Thin lines follow individual settings. Heavy lines connect the medians. We counted droplets after 120 m of ascent in the second cloud.

## The decisive measurement is when particles disappear

Before using a chamber growth factor in an isolated cloud, compare the starting sulfur inventory with the gain per survivor. For run 1249.03, the missing observation is the sequence of particle loss and oxidation. Suppose 35% of the particles left after depressurization survive, with losses uniform across sizes. Even with complete conversion, at least 68% of oxidation would have to occur after half of that additional particle loss. More oxidation before that point would rule out this history.

We would align the chamber pressure, metered SO₂ input, and gas monitor readings with cloud onset, then compare complete dry size scans and sulfate measurements across the expansion. The inlet response and timing need checking before combining them. Gas concentration alone cannot establish how much sulfur entered if the feed kept pace with consumption.

## Reproduce the comparison

[Calculate the four sulfur budgets](budget.py) on a CPU, inspect the [assumptions and sensitivity tests](methods.md), or [download the data and redraw the figures](data.md). The figures use saved calculations and require no GPU to redraw.
