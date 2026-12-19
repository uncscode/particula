# How much of a heated aerosol residue was stable at entry?

![Two simulated aerosols retain 46 of 100 mass units after 3.1 seconds at a 300 °C heater setting. One starts with 46 stable units. The other starts with 10 and forms 36 in the heater.](../../../images/sharpe-graphitization/toc.svg)

When a heated particle looks more like soot, did the heater make new material or expose what was already there? [Sharpe and colleagues](https://doi.org/10.1080/02786826.2026.2759833) observed changes in the carbon spectra of heated organic particles. In one sample we reconstructed a 5.38-fold rise in a relative X-ray signal. Under matched conditions, selective loss alone would require **at least 81% of the reference signal to disappear**. The published plots do not establish that absolute change. In a separate archive, a related ratio rose 42% across two scans without a documented heating step.

For airborne particles, we used Particula to ask which measurement could distinguish newly formed residue from material that survived. When inlet composition could vary with particle size, evaporation alone matched three simulated mass readings from a model with conversion, even after we removed vapor from one run. We then split one 400 nm feed between two heaters and removed vapor before cooling only in the hotter run. In one simulation with rapid conversion, the hotter run retained 13.8 percentage points more mass. In another, retention fell even though conversion made most of the residue. **Under controlled conditions, a sufficiently large rise can rule out ideal evaporation alone. A fall cannot exclude conversion.**

## Similar carbon spectra can accompany different losses

Heating can enrich carbon with double bonds in two ways. Material rich in those bonds can survive while other material leaves, or reactions can make new bonds. The difference matters when researchers use a heated residue to estimate a particle’s original soot content or the volatility of its coating. For example, [Shetty et al.](https://doi.org/10.1080/02786826.2021.1873909) found that low-volatility brown carbon could bias estimates of how coatings enhance black carbon absorption. Their optical comparison illustrates the cost of incompletely removing a coating. The calculations here concern mass and do not predict optical enhancement.

Sharpe et al. studied particles made from pipe-repair waste condensate on grids in a transmission electron microscope. They report signs of graphitic structure near 300 °C. We verified the abstract and [supplement](https://doi.org/10.6084/m9.figshare.35050379.v1). The full article and raw heating scans were unavailable to us. Our reconstruction uses the representative particles and spectra in the supplement.

![X1 and X2 differ in their projected shrinkage by 200 °C. Their reported indices of carbon in sp² bonds both rise from about 0.09 to about 0.45.](../../../images/sharpe-graphitization/geometry.webp)

*Left, each track contributes equally to the mean of the cubed diameter ratios. Shading spans alternative readings of overlapping lines and markers in Figs. S2–S3. The vertical lines mark the sampled temperatures. Right, Table S2 reports a spectral index relative to highly oriented graphite for four condensates.*

At 200 °C the upper estimate for X1 was 54.3% on this geometric measure. The lower estimate for X2 was 81.3%. The gap still exceeded nine percentage points at 389 °C. A particle can flatten or lose height on a grid, so these estimates describe projected sizes. They cannot establish how much carbon remained.

For X2, the X-ray signal near the carbon absorption edge rose 5.38-fold relative to a band above the edge. Removing unchanged absorbers could do that only if at most 18.6% of the original post-edge signal survived, assuming matched particles and a fixed optical response. The smallest X2 track still gives a cubed diameter ratio of 44%. The [spectral inventory test](evidence.md) shows why that apparent discrepancy could disappear with a different baseline or sampled population. In a [separate archive of related particles](scans.md), even the way the spectra were acquired mattered. Across successive scans of seven X2 particles, the 285.4 eV signal rose only 4.6% while the 320 eV reference fell 26.5%. The ratio rose 42%. Scan mode, elapsed time and exposure changed together. We cannot subtract this effect from the heating measurements.

## What a steady outlet can hide

A thermodenuder heats airborne particles for seconds. The microscopy protocol included five-minute holds. We used no microscope-derived reaction rate. Instead we took four heating times from a [field instrument check in Leipzig](https://doi.org/10.5194/acp-14-10145-2014) and asked whether extending the time could reveal conversion.

We let vapor escape and gave three particle sizes equal shares of incoming mass. One mixture contained 46% stable material. The second started at 10% and could convert some of its volatile material to a stable product. We adjusted one rate so that both mixtures left the same total at 3.1 seconds.

![At 3.1 seconds each mixture leaves 46% overall. With conversion the 100, 200 and 400 nm particles retain 30%, 45% and 63%, while evaporation alone leaves 46% at each size.](../../../images/sharpe-graphitization/origin.webp)

*Simulated mass at the hot outlet, expressed as a percentage of the mass entering in that group. The orange portion formed in the heater. Stable means the material does not evaporate on the modeled timescale.*

Across 0.9–9.4 seconds, each total stayed within 0.8% of its own reference. In one mixture, 78% of the residue at the reference time formed during heating. Both competing processes finished quickly. Larger particles lost material to the gas more slowly per unit mass, which left more time for conversion. A [different temperature dependence](heating.md) made the time response easier to see.

## Equal particle counts introduce a second explanation

A 400 nm sphere carries eight times the mass of a 200 nm sphere of the same density. At equal counts, the larger particles can supply much more vapor to the gas around them. That vapor can slow net loss enough to imitate conversion.

We challenged the size comparison with **two new mixtures** in separate, initially vapor-free parcels. Each model had to reproduce the same three synthetic readings at the same inlet concentrations. Both succeeded. Evaporation with vapor return required 42.6% initially stable material in our fit. The model with conversion required 8.6%.

![The models match at 200 nm for 0.9 seconds and at 400 nm for 0.9 and 9.4 seconds. With eightfold dilution at 400 nm, the short run leaves 46.4% and 62.6%.](../../../images/sharpe-graphitization/loading.webp)

*Left, the three targets and an additional prediction at equal inlet mass concentration. Right, the 400 nm long run responds strongly to loading under evaporation alone. Symbols show calculated cases. The dotted line marks the original 11.64 mg/m³ feed.*

Diluting only the 400 nm feed to 1.455 mg/m³ reduced its short-run retention to 46.4% for evaporation alone. The competing model still gave 62.6%. These high concentrations deliberately favor vapor return. The separation applies to these fitted examples. Other mixtures may agree even after dilution.

## What comes back during cooling?

A detector usually sees particles after they cool. We halved the 400 nm loading once more and allowed each run to cool for half its heating duration. The original evaporation model now left **10.1 percentage points more** mass in the large particles than in the small ones. At the hot outlet the large particles had retained slightly less.

We refitted evaporation alone to the two cooled readings of the conversion model. Both models now left 45.4% after the short run and 57.5% after the long run. We changed one more thing. Just before the long run cooled, we removed 99% of its vapor. The short run kept its vapor. Evaporation alone now left **29.4%** in the long run, compared with **57.1%** with conversion.

That 27.7-point difference depends on what enters the instrument. When we let the larger particles start with 12 percentage points more stable material, evaporation alone reproduced all three cooled readings. There was no need for conversion.

## Change the temperature and keep one feed

We took the same 400 nm feed in each model and added a run at 235 °C, keeping the 9.4-second exposure. The 300 °C run still lost 99% of its vapor before cooling. The cooler run kept its vapor.

| Simulated mass retained | 235 °C | 300 °C | Change in percentage points |
|---|---:|---:|---:|
| Evaporation, different initial mixtures by size | 63.2% | 57.1% | −6.1 |
| Competing conversion | 43.3% | 57.1% | +13.8 |

These are predictions from two fitted examples. In the [temperature comparison](decision.md), conversion competes more successfully at high temperature because its rate rises faster than evaporation in this particular mixture. Giving the two processes equal activation energies nearly erases the rise. Raising the vaporization enthalpy from 100 to 140 kJ/mol makes retention **fall 8.6 points even though 86.5% of the hotter residue formed in the heater**. A [conditional bound](bound.md) limits the increase from ideal evaporation to eight points for the specified separator experiment. It allows many volatile components and repeated vapor return. It requires measurements of the thermal paths, inlet composition, mass, vapor losses and particle properties. The microscopy data cannot supply them. At much lower loading, the [same comparison without a separator](decision.md) can work if the particles are the only source of vapor.

## Which measurement would change the interpretation?

For an airborne test, start with a uniform aerosol. Use a temperature scan at two residence times to choose a comparison, then repeat it on fresh material. Count particles and measure dry mass directly at entry and exit. Remove multiply charged contaminants and repeat the hotter run with and without vapor removal. A strong response would make us include vapor exchange before fitting a reaction. An excess that survives the controls would justify looking for chemistry.

For microscopy, compare four groups of fresh particles. Cross heating on or off with electron imaging during the experiment or only at the end. Match X-ray exposure and measure absolute carbon absorption across the original particle footprints, counting vanished particles as zero. This would distinguish a gain in absorption from enrichment of a shrinking residue. Identifying newly formed soot would still require independent structural evidence.

[Download the data and rerun the calculations](data.md) or [repeat the dilution and vapor removal comparisons](dilution.py) from saved results.
