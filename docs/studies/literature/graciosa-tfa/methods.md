# How salt loading and droplet contact time limit TFA transfer

The [Graciosa comparison](index.md) asks whether drying the outlet spray could account for the measured gaseous trifluoroacetic acid (TFA). The salt in the spray tells us how much seawater those droplets represent. That volume sets the required seawater concentration if the droplets supply all the gas. We then ask how much more acid the droplets could collect from drops returning to the tank.

## At pH 5 and 45% relative humidity, less than half the TFA enters the gas at equilibrium

For the [published equilibrium calculation](https://doi.org/10.5194/acp-26-18325-2026), we used Eqs. 1–3 and [Table S4](https://acp.copernicus.org/articles/26/18325/2026/acp-26-18325-2026-supplement.pdf). With relative humidity $h$ expressed as a fraction, Particula’s κ activity relation gives the water-to-dry volume ratio $\kappa h/(1-h)$. We assumed liquid spheres, κ = 1.1 and densities of 1,000 kg/m³ for water and 2,160 kg/m³ for salt. We neglected curvature, crystallization and organic dry volume.

At 45% relative humidity (RH), 370 µg/m³ of water implies 888 µg/m³ of salt. At 90% RH the same salt holds 4,070 µg/m³ of water. We used the authors’ rounded 4,100 µg/m³ only to reproduce their gas fraction at 90% RH.

For aerosol water $W$ in µg/m³, the equilibrium gas fraction $f$ follows from the effective Henry coefficient $H$ in mol/(L atm).

$$
H = 5800\,10^{-0.14 \times 0.60}(1+10^{\mathrm{pH}-0.54}),
\qquad f = \frac{1}{1 + R T H W\,10^{-12}} .
$$

We used $T=298$ K and $R=0.082057366$ L atm/(mol K) for partitioning. We prescribed pH and ionic strength throughout drying. The model omits charge balance and changes in activity coefficients in concentrated brine.

Partial release more than doubles the amount of TFA the spray must carry in this example. At 1 atm and 298.15 K, the measured mean of 202.01 parts per trillion (ppt) by mole corresponds to 941.46 ng/m³ for a TFA molar mass of 114.02 g/mol. Multiplying by the mixed air flow of 0.006 m³/min gives 5.65 ng/min in gas. If only a fraction $f$ enters the gas, the droplets must initially carry $5.65/f$ ng/min.

| Unenriched outlet spray alone | Fraction in gas | Initial TFA flux (ng/min) | Required seawater TFA (mg/L) |
| --- | ---: | ---: | ---: |
| Complete release | 100% | 5.65 | 37.1 |
| Equilibrium at pH 5 and 45% humidity | 44.50% | 12.7 | 83.4 |

The instrument measured a gas mixing ratio. Interpreting the inferred gas flux as an emission rate requires steady conditions, known background and complete gas recovery.

## Enrichment and higher seawater TFA can produce the same gas mixing ratio

At 35 g of salt per liter, the inferred salt represents 25.37 µL of original seawater per m³ of mixed air. Dividing 941.46 ng/m³ by that volume gives 37.1 mg/L for complete release from unenriched spray alone. Let $E$ be the initial TFA-to-salt ratio in spray divided by that in seawater. If the spray supplies a fraction $s$ of the measured gas, the required seawater concentration becomes $37.1\,s/(E f)$ mg/L.

At the [306 ng/L Atlantic reference concentration](https://www.umweltbundesamt.de/system/files/medien/11850/publikationen/35_2024_texte_tfa_meerwasser.pdf), explaining all the gas would require roughly 121,000-fold enrichment even with complete release. Gas alone cannot distinguish enrichment from a higher starting concentration.

The required concentration stayed well above the reference across the tested assumptions. First we paired daily gas means with salinity estimates from the same dates. Then we varied the contribution of larger particles, salinity, air flow carrying spray and background correction together.

| Complete release, no enrichment | Required concentration relative to 306 ng/L |
| --- | ---: |
| Nominal loading and mean gas | 121,000× |
| Same-day gas and [independent seawater ion sums](https://doi.org/10.17043/zinke-2023-mesocosm-azores-1) | 85,000–151,000× |
| Combined loading and background extremes | 58,000–926,000× |

The six ion samples on five common dates constrain salinity alone. The combined extremes correspond to 17.8–283 mg/L. This range spans scenarios with some interdependent inputs. We assigned no probabilities to them.

For the spray loading, we varied κ from 1 to 1.3, salt density from 2,000 to 2,160 kg/m³ and submicron water at 90% RH from 102 to 108 µg/m³. Extending the spectrum to 10 µm multiplied submicron volume by factors of 22 to 41. We assigned spray to 3 or 6 L/min while keeping gas at 6 L/min. Only in this sensitivity test did we use flanking ambient readings to vary scrubber removal from zero to complete.

## Finite contact limits how much acid can move between drops

The pump could supply enough water, but the sweep air could carry away very little vapor. At 306 ng/L, complete release would require 18.46 mL/min of source water out of the pump’s 1,800 mL/min. Drying that much spray to equilibrium at 90% RH would remove 15.50 mL/min of water. At 293.25 K, a dry 3 L/min sweep reaching 90% RH can export only 0.04694 mL/min, even if none evaporates from the bath.

Could acidic returning drops at pH 2 supply gas to alkaline outgoing droplets at pH 8.1 without drying all the returning water? With unlimited contact, the combined TFA in gas and outgoing droplets exceeded the observed gas demand. Limiting collection to the nominal 270 s air residence nearly eliminated that supply.

The first two rows isolate the effect of collection time. The others add flight constraints and molecular resistance. Each value gives the mixing ratio after dilution if all the TFA in gas and outgoing droplets became gas.

| Transfer at 306 ng/L | Gas plus outgoing droplet inventory (ppt equivalent) |
| --- | ---: |
| Equilibrium with unlimited collection time and the full pump flow | 319.88 |
| Same source and size spectrum, 270 s of collection | 0.2122 |
| Finite flights for both populations, 21 sizes, continuum diffusion | 0.07532 |
| Refined to 55 sizes, continuum diffusion | 0.07503 |
| 55 sizes with molecular resistance, unit accommodation | 0.06326 |

Our flight model tracked water loss, drag and gravity in a 0.25 m headspace with fluctuating vertical air velocity. Each flight ended at return, lid impact or 1,350 s. We integrated the chance of extraction along each path and inferred launch rates from the required outlet salt flux in each size class.

We assumed that the sampler drew air uniformly from a fraction $u$ of the tank height. While a drop occupied that region, its extraction rate was $1/(270u)$ per second. Dividing the required outlet flow of salt in each size class by the mean extraction probability gave the launch flow. A low chance of extraction could exhaust the pump or evaporation budget before the spray supplied enough salt.

Sampling throughout the tank made it easier to match the outlet spectrum. Of 48 combinations of air motion, launch height, humidity and sampling region, 28 met the pump and vapor limits. All 24 with distributed sampling passed, compared with 4 of 24 when sampling was confined to the upper fifth. The actual flow field is unknown.

For each case we selected a returning drop size and speed that maximized delivery within the remaining water and vapor budgets. The most favorable refined calculation used 97% RH and distributed sampling. We applied Particula’s Fuchs–Sutugin correction to molecular transfer. Eight independent groups of flights gave 0.06289–0.06368 ppt equivalent at unit accommodation. This spread covers trajectory sampling alone.

### How the drops share one gas concentration

An outgoing droplet can collect acid that a returning drop has released. Counting all the acid released as gas at the outlet would count some acid twice. We solved for a single gas concentration $G$ in the headspace while holding the bath concentration $C$ fixed. For each size class $i$, the acid remaining in drops at the end of a flight per unit of original water is $A_i C+B_i G$. The two coefficients describe retention and uptake. We averaged them over extraction, return, lid impact and any flights still airborne at the time limit.

With launch flows $J_i$ and a sweep of 3,000 mL/min, conservation requires

$$
\frac{G}{C} = \frac{\sum_i J_i(1-A_i)}{3000 + \sum_i J_i B_i}.
$$

All flows use mL/min and both concentrations use the same mass and volume units. Only the gas swept out and the acid in extracted droplets enter the tube. The [bath depletion test](timing.md) examines what changes when the water concentration falls.

## Earlier acidification leaves less TFA for release in the tube

When outgoing droplets acidified gradually as they dried in the tank, they retained less dissolved TFA. Compared with an abrupt change at the inlet, gradual acidification gave slightly more gas at the inlet but about half as much at the detector.

We followed gas, salt, water and TFA from the same simulated flights into a 1.5 m tube. Mixing tank air with an equal flow of dry air gave 48.5% RH and a mean transit time of 1.452 s.

| Outgoing droplet chemistry at unit accommodation | Mixed inlet gas (ppt) | Detector gas at uniform transit (ppt) |
| --- | ---: | ---: |
| Switch from pH 8.1 to 2 at the inlet | 0.00732 | 0.06300 |
| Gradual acidification with water loss | 0.00782 | 0.03048 |
| Remain at pH 8.1 | 0.00732 | 0.00715 |

Most of the gas in the abrupt case came out of the droplets inside the tube. Start with the 0.06326 ppt equivalent in the last row of the [transfer calculation](#finite-contact-limits-how-much-acid-can-move-between-drops). That total already includes 0.00732 ppt of inlet gas, leaving 0.05594 ppt equivalent dissolved. At the detector, only about 0.00026 ppt equivalent remained dissolved (0.06326 − 0.06300). Keeping the droplets at pH 8.1 instead left the gas mixing ratio slightly below its inlet value.

The imposed chemistry mattered much more than time resolution. Halving the maximum time step from 2.5 to 1.25 ms changed the abrupt prediction by 0.000026 ppt. Giving returning drops a pH of 1.2 and a tenfold lower Henry coefficient raised the prediction to 3.29 ppt.

The abrupt case scales linearly with source concentration at fixed pH, partition coefficients, transfer rates and flow. Multiplying 306 ng/L by $202.01/0.06300$ gives 0.981 mg/L. This formal extrapolation includes acid supplied by returning water. Whether the chemistry could remain unchanged over that concentration range is unknown.

## Irreversible escape could bypass the equilibrium limit

To test how much acid could escape without returning from the gas, we treated the surface of a 100 µm diameter drop as a perfect sink for dissolved TFA. Every molecule reaching the surface escaped irreversibly. At a liquid diffusivity of 10⁻⁹ m²/s and 0.25 s exposure, restricting escape to the initially neutral fraction greatly increased the water needed to supply the gas.

| Molecules available for irreversible escape at 306 ng/L | Required water (mL/min) |
| --- | ---: |
| All dissolved TFA | 24 |
| Only the initially neutral fraction at pH 2 | 715 |

Both throughputs fit within the pump flow. Neither the mass of exposed drops nor the irreversible boundary condition was measured. The outlet balance alone cannot exclude such a pathway.

[Study overview](index.md) · [Data and downloads](data.md) · [Burst fits and label test](timing.md) · [Budget calculation](budget.py)
