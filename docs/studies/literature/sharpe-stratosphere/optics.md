# How much can absorption differ at the same soot mass?

At 550 nm, two model populations of spherical cores from 40 to 300 nm can agree on the size distribution, carrier frequencies, total elemental carbon (EC) mass and EC mass by host size, meet our tolerances on the DCOTSS summaries and still differ by **6.18 m²/g EC** in mass absorption cross section (MAC). If the two must also have the same mass-weighted mean core diameter, the largest gap on our grid falls to **1.57 m²/g EC**. The absorbing material here is a model proxy for the EC identified by X-ray microscopy. No airborne black carbon mass or absorption value was fitted.

## What do images add to a bulk measurement?

We fixed EC to three alternative fractions of modeled dry mass. The [paper and supplement](https://doi.org/10.1039/D5EA00127G) give roughly 1% and 0.5% with potentially different averaging conventions. We treated both as scenarios and doubled the larger value as a stress test. Every row retains the same reconstructed distribution of host sizes above 100 nm.

| Cumulative information | 0.5% EC | 1% EC | 2% EC |
| --- | ---: | ---: | ---: |
| Total EC mass and host counts | 14.34 | 12.92 | 11.46 |
| Also 135 particles bearing EC | 12.58 | 9.35 | 6.91 |
| Also their numbers by host size | 10.25 | 7.90 | 5.17 |
| Also their pooled projected positions | 9.68 | 7.31 | 4.29 |
| Also carrier counts by flight and size, and flight compositions | 5.11 | 6.81 | 4.01 |

*Largest MAC differences in m²/g EC for compact cores of 40–300 nm at 550 nm. Each column fixes the same total EC mass for both populations throughout. The last row also requires each flight’s mean individual EC fraction to agree with Table S4 to rounding precision.*

At 1% EC the largest single reduction comes from learning how many particles carry EC. The count of 135 cuts the gap from 12.92 to 9.35 m²/g EC. Learning how those carriers split across host sizes brings it down to 7.90. Only then do we add the pooled positions, which bring it to 7.31. Each step measures what the new information adds given the rows above it.

At 0.5% EC the flight information has a larger effect, cutting the remaining gap from 9.68 to 5.11.

The last row at 1% EC gives 6.81 m²/g EC. The Images bar in Figure 3 allows the common EC inventory to vary, so the gap can reach 7.01. The Mass bar at 6.18 also requires [equal EC mass in each host size bin](index.md#a-mass-measurement-changes-the-optical-comparison), a stronger condition than matching the number of carriers there.

## Does the size allocation change the modeling decision?

The [deposited-area calculation](selection.md) predicts many of the large EC carriers from particle size alone. To see what this means for optics, we took each whole-particle reconstruction and replaced the observed numbers of carriers in its size bins with their expected numbers under a constant event rate per unit footprint area inferred from the paper’s dome model. We kept the counts of all hosts, each flight’s EC total, the composition and offset constraints, and the same compact optical response. Only the allocation of positive labels changed. The optical weights can be fractional in this test.

| Distribution of carriers | EC mass by host bin | Also match mean core diameter | Five mass bands and mean diameter |
| --- | ---: | ---: | ---: |
| Fewest shaded particles, reconstructed | 5.79 | 1.52 | 1.74 |
| Same hosts, dome prediction | 5.73 | 1.56 | 1.77 |
| Most shaded particles, reconstructed | 6.30 | 1.63 | 1.89 |
| Same hosts, dome prediction | 6.02 | 1.60 | 1.85 |

*Largest gaps in m²/g EC at 550 nm. Here each pair uses the same allocation on both sides. The common mass can vary across comparisons. These integer host counts differ slightly from the plotted heights used directly in Figure 3.*

The dome prediction moves the equivalent of only 18.6 and 16.8 of the 135 labels between size bins, measured by half the sum of absolute changes in the pooled counts. The rates were fitted to the same flight totals. Each change in the table is below 5% of the original gap. A disk area proportional to squared diameter moves the first reconstruction’s mass gap from 5.79 to 6.53 and its five-band gap from 1.74 to 2.10, increases of 13% and 21%.

The EC inventory can even reverse the direction of a change. Giving each host on a flight the same chance of a label raises the first five-band gap from 1.74 to 2.51 when we let the common mass vary. Fix both populations at 1% EC and the same change lowers it from 1.74 to 1.27. Equal chances predict far too few large positives. Across both reconstructions, five allocation rules (the bars, dome area, disk area, volume and equal chances) and both inventory choices, adding the mean core diameter to EC mass in the fine bins reduces the gap by a factor of **3.0 to 3.9**.

What if one population follows the bars and the other follows the dome prediction? The dome model allocates 2.23 and 2.38 expected carriers to three small bins with none observed. With a 40 nm minimum core, the two populations cannot have identical EC mass in every bin. This conflict follows from the positive lower limit on core mass. It supplies no test of the allocation model.

Pooling the mass into five bands restores feasibility. The comparison now uses the same five bands in every column.

| Shaded count and matching requirement | Both use bars | Both use dome | One of each |
| --- | ---: | ---: | ---: |
| Minimum, five mass bands | 6.03 | 6.00 | 6.07 |
| Minimum, also mean diameter | 1.74 | 1.77 | 1.78 |
| Maximum, five mass bands | 6.52 | 6.27 | 6.49 |
| Maximum, also mean diameter | 1.89 | 1.85 | 1.88 |

*Largest absolute MAC difference in m²/g EC for 40–300 nm cores at 550 nm. The common mass can vary. The final column takes the larger of the two possible directions of disagreement. A [separate optimization](data.md#redraw-or-rerun) checks both directions and the same-allocation baselines.*

We would retain the diameter measurement across these scenarios. A label audit aimed only at refining these frequencies would have lower priority. Before estimating absolute absorption we would check soot-free standards through the same collection and classification steps. False labels could change the number of absorbers, their masses or their optical constants.

## How we construct comparable populations

Let $D$ be host diameter, $c$ the volume-equivalent EC diameter and $u$ the distance between centers divided by host radius. Each populated state has nonnegative weight $x_{Dcu}$ in units of carriers per 135 carriers. A host contains either no core or one spherical core. Noncarriers fill the difference between the available and occupied host counts. The weights describe a population distribution and can be fractional.

- We used 15 logarithmic host bins with geometric centers from 107 to 806 nm. Twelve contained detectable EC in at least one flight. We scaled each flight’s reconstructed EC counts to its Table S1 total, preserving its relative frequencies above the cut. The [denominator checks](observations.md#what-happened-below-100-nm) explain the assumption that the carriers survive this cut.
- Core diameters run from 40 to 300 nm in 10 nm steps with $q=c/D\le0.875$. We sampled $u$ from zero in steps of 0.025, including the final allowed displacement $1-q-0.025$. The extra clearance avoids contact. These are modeling limits.
- We required a feasible assignment of every host–core pair to flights. The sum over flights reproduces the state counts summed over position. The sum over cores reproduces each flight’s carrier counts by host size. Flight IDs of individual projected positions are unknown.
- For matrix and EC densities $\rho_h=1.65$ and $\rho_e=1.8$ g/cm³, the mass fraction in one carrier is $\rho_e q^3/[\rho_h+(\rho_e-\rho_h)q^3]$. Its flight average among carriers must lie within the corresponding S4 fraction ±0.0005, multiplied by the ratio of all particles to carriers in S1. This allowance represents rounding only. In the alternate bulk calculation the ratio of sums replaces this mean.
- An isotropic direction at fixed $u$ gives probability $1-\sqrt{1-(s/u)^2}$ below projected offset $s<u$, and one at or above $u$. Each population must come within 0.116 of the observed cumulative fraction at each tenth from 0.1 to 0.9. The [sampling scale and assumptions](observations.md#what-can-a-projected-position-establish) are explicit. The extra “same offset” test equates the two predicted cumulative distributions at these edges while retaining the allowance against the data.

For each particle state we compute absorption cross section $C$ in nm². With $c$ in nm the population MAC in m²/g EC is

$$
M(x)=\frac{10^3\sum x_{Dcu} C_{Dcu}}
{(\pi/6)\rho_e\sum x_{Dcu} c^3}.
$$

The numerator depends on both position and size. The denominator weights the soot volume. We maximize $M(x_A)-M(x_B)$ with equal denominators and any further matching requirements on the two populations. A Charnes–Cooper transformation divides both populations and their constraints by the same positive relative EC mass. This gives a linear program. The reference diameter used to scale the variables cancels. We use SciPy’s HiGHS solver and check equality and inequality residuals. Each comparison chooses its own common mass, so its endpoints need not bound other pairs.

### Why one diameter helps

The mass-weighted mean is $D_{43}=\sum x c^4/\sum x c^3$. Equality of this diameter reduces to one moment constraint because the denominators already match. At fixed host size, concentrating EC mass in large cores leaves less for small cores whose coatings enhance absorption more. The pair that gives 6.18 has 0.769% EC by mass on both sides and $D_{43}$ values of 148 and 257 nm. The lower-MAC side puts 38.7% of its mass at the 300 nm ceiling, making the choice of maximum diameter consequential. The pair that gives 1.57 has 0.879% EC and $D_{43}=202.4$ nm on both sides. Its MACs are 11.15 and 9.58 m²/g EC.

An alternative is the binary EC-versus-rest mixing index $\chi_2$. At fixed total composition, equating the mass-weighted sum of within-particle binary entropies equates this index. We checked it with Particula’s `get_mixing_state_index` using the two component masses, including noncarriers. Its advantage over $D_{43}$ depends on wavelength. Previous studies have related [mixing state to absorption enhancement](https://doi.org/10.5194/acp-21-18055-2021) and [mixing assumptions to optical errors](https://doi.org/10.5194/acp-22-9265-2022). Our comparison asks how far apart two results can remain when specific summaries agree.

## How much resolution is enough?

| Additional matching requirement | 405 nm | 550 nm | 870 nm |
| --- | ---: | ---: | ---: |
| Core spectrum alone | 2.24 | 2.27 | 1.98 |
| EC mass in 12 host bins | 8.02 | 6.18 | 2.50 |
| That mass plus $D_{43}$ | 2.34 | 1.57 | 1.12 |
| That mass plus $\chi_2$ | 1.41 | 1.41 | 1.45 |
| EC mass in five host bands plus $D_{43}$ | 2.62 | 1.80 | 1.28 |

*Each entry is the largest MAC difference in m²/g EC, optimized separately. All rows have the same image constraints and equal total EC mass. The first matches core counts at every core diameter without matching EC mass by host size. The five bands split at 200, 300, 400 and 500 nm.*

At 550 nm, two, three, five and twelve host bands with $D_{43}$ give 2.51, 2.10, 1.80 and 1.57. The five-band advantage over the unpaired core spectrum is small. Allow the paired diameters to differ by 9 nm and the gap rises to 2.25. At 10 nm it reaches 2.30. This crossover is specific to the grid and the other exact matches. A 20% allowed difference relative to mean band masses plus a 10 nm discrepancy in $D_{43}$ for cores at least 80 nm gives 2.47, even with their detected mass held equal. Instrument calibration and the mass below detection matter.

Independent absorption channels would supply a stronger test. The populations that maximize the 550 nm mass-only gap differ by 7.91 m²/g at 405 nm and 2.17 at 870 nm with their weights held fixed. Requiring exact agreement at 405 nm limits the 550 nm gap to 1.50 even without matching mass by host bin. These are simulated comparisons using fixed refractive indices. Absorption by organic material would especially complicate the short-wavelength channel.

## Which assumptions can reverse the inference?

| Change at 550 nm | EC mass by host bin | Also match $D_{43}$ |
| --- | ---: | ---: |
| Main compact model | 6.18 | 1.57 |
| Omit the projected positions | 7.12 | 2.18 |
| Raise the upper core limit to 400 nm | 7.21 | 2.14 |
| Raise the lower core limit to 80 nm | 5.23 | 1.51 |
| Bulk reading of S4 | 7.91 | 2.40 |
| Omit S4 and flight assignments | 12.00 | 6.18 |
| Equal the observed offset histogram exactly | 4.03 | 0.95 |
| Allow 0.19 cumulative error | 6.43 | 1.71 |
| Uniform centers in the available volume | 4.93 | 0.80 |
| Centers at the outermost allowed radius | 3.79 | 0.76 |
| Impose external smoke core-size summaries | 2.42 | 1.49 |
| Use centered optics for every state | 6.83 | 1.52 |
| Allow different EC indices between populations | 7.66 | 5.38 |

*Largest MAC differences in m²/g EC. A changed optical law replaces the response of each particle. It can increase the gap even when it ignores displacement. Only adding constraints to an unchanged response guarantees a smaller or equal gap.*

The observed offsets have value. At equal mass by host size, allowing a cumulative discrepancy of 0.116 reduces the gap from 7.12 to 6.18. Making the two **predictions** agree exactly while letting them share the same error against the data changes it only to 6.16. Requiring both predictions to match the **observations** exactly would give 4.03. The last calculation treats a sparse histogram as a known probability distribution.

What if we retained each position with the mass it represents? At fixed EC mass in each host bin we required the same mass-weighted mean **squared projected offset** in each bin. For isotropic views the expectation for one state is $2u^2/3$. Matching these moments leaves 4.82 m²/g, compared with 6.16 for identical pooled predictions. When we already know the entire host-by-core size table, the same moments cut the gap from 1.04 to 0.46. The value of a positional measurement depends on whether we can associate it with the absorbing mass.

We integrated uniform positions with 24-point Gauss–Legendre quadrature and used the 0.025 clearance for both placement laws. On identical host–core populations, centering the absorber raises modeled MAC by 0.01–1.06 m²/g for uniform placement and 0.20–1.76 for the outermost placement. The position correction itself thus depends on the unavailable size assignments.

The external smoke check reads approximate mass-weighted diameter quartiles of 130, 175 and 235 nm and a mean near 195 nm from [Beeler et al., Figure 2A](https://doi.org/10.1038/s41467-024-50070-0), allowing 15 nm on quartiles and 10 nm on the mean. These observations came from a different plume and altitude. If that prior were justified, adding a mean diameter would provide less than a twofold improvement. The index comparison likewise weakens the benefit when one population has EC index $1.75+0.44i$ and the other $1.95+0.79i$.

A core-size measurement cannot resolve which refractive index applies. The 5.38 m²/g left by this choice exceeds the 4.61 removed by matching the mean diameter under the main optical law.

Perturbing the bar boundaries gives a range of 1.54–1.60 for the second column of results. Omitting each flight in turn gives 1.50–1.74, keeping the pooled positions because the published marks lack flight IDs. Either test holds the model of the inclusion fixed. [Irregular aggregates](aggregates.md) challenge that assumption directly.

## Can whole particles give different answers?

A linear program can split a carrier among states. We asked whether a difference survives with 135 whole particles and tighter composition constraints. Figure S7 plots per-particle mass fractions. We resolved 89 runs of EC color. Treating each as a separate carrier with a mass fraction known to within 0.025 is a deliberately strong reading. Adjacent particles can merge in the raster and faint marks can disappear.

First we tightened the fractional model. Within each flight, each visible run needs its own unit of carrier capacity. For every consecutive group sorted by EC fraction we required at least that much capacity between the smallest fraction minus 0.025 and the largest plus 0.025. These interval tests suffice because a disconnected set of eligible fractions splits into disjoint groups. We also intersected the 0.116 position allowance with exact binomial intervals at the nine cumulative edges, allowing either outcome for the extra mark and using 0.05/18 per tail. These are sensitivity restrictions under independent sampling.

On a 2.5 nm core grid this reduces the 550 nm mass-matched gap from 6.33 to 4.65 m²/g EC. Equating predicted offsets leaves 4.64. Matching $D_{43}$ instead leaves 1.42, down from 1.60 without the extra restrictions. The 10 nm grid misses an allowed composition interval entirely, making that version infeasible.

Next we constructed whole-particle pairs from the two [integer count reconstructions](audit.md#budget-before-the-original-counts-are-known). Each pair shared the same host sizes, flight assignments, individual offsets and all 89 visible core masses. Within each flight and host size, the remaining carriers shared the same total EC mass. We redistributed only that mass.

- Place the 46 unresolved carriers at the large or small end of each flight’s size distribution, or spread the visible carriers at even ranks. Assign visible EC fractions in increasing or decreasing order of host size.
- For unresolved carriers compare equal core size or diameter proportional to host size with loading each carrier to capacity in turn. Use 40 or 80 nm as a minimum, 300 nm as a maximum and $q$ at most 0.75 for unresolved and 0.875 for visible carriers. Require both populations to satisfy S4.
- Set each shared displacement to the same fraction of the smaller clearance available in that pair of hosts. Search fractions from 0.001 to 1 in steps of 0.001 for the best cumulative fit. Keep the 0.116 tolerance, a projected mean of 0.40 ± 0.02 and tail probabilities of at least 0.005 at each edge. The tails use sums of independent Bernoulli draws with carrier-specific projection probabilities and one spare mark. This exploratory check screens out implausible tails that a cumulative tolerance alone can miss.

Twenty of 48 constructions met the composition requirements. Twelve also passed the position checks. Their differences ranged from 0.10 to 1.42 m²/g EC. In the widest pair, case 24, the mean core diameters were 204 and 238 nm and the MACs were 10.57 and 9.15. This is an attainable example within a narrow construction. **It supplies no upper bound for 135 whole carriers.** The similar 1.42 above comes from a separate optimization with matched mean diameter and fractional weights.

## Can the numerical method resolve the difference?

We set the surrounding refractive index to one, the transparent host to 1.50 and the absorbing core to $1.95+0.79i$. These values define controlled optical contrasts. The study’s `eccentric.py` uses Particula’s exterior-sphere Mie coefficients and translates vector spherical waves between the two centers along the displacement axis. For each azimuthal order, it matches tangential fields at the two spherical boundaries. Orientation averaging uses the trace for extinction and the squared matrix norm for scattering. Absorption is their difference. The main expansion orders are 28 for the host and 14 for the core.

- Raising the orders to 38 and 18 leaves both headline gaps unchanged to two decimals. A transparent inclusion absorbs less than $10^{-9}$ in efficiency units in the six limiting checks. Replacing the host with air reproduces Particula’s bare-core absorption within $10^{-8}$ relative.
- We compared six geometries against the independent [multiple-sphere T-matrix code (MSTM)](https://github.com/dmckwski/MSTM) using fixed orders. Relative discrepancies in extinction, scattering and absorption were below 0.1%. Replacing the absorption efficiencies for all 210 distinct states in eight saved pairs changes their gaps by less than 0.001 m²/g. For all 12 whole-particle pairs an additional 758 evaluations give a maximum gap change of 0.000061 m²/g. These checks establish numerical agreement on the attainable differences.
- A separate calculation starts from the bar heights and uses EC mass shares as the unknowns. Each population has 22,704 states resolving flight, host size, core size and position together. The two populations share a mass per carrier. We used an interior-point solve and bounded the effect of residuals in the dual constraints using the unit sum of each population’s mass shares. The resulting upper bounds agree with the attainable gaps of 6.18, 6.16, 4.82 and 1.57 to within $10^{-5}$ m²/g before rounding. Both calculations use the same single-particle optical response.
- For the upper limit with mass and $D_{43}$, we also formed an affine estimate from the dual multipliers. Its inputs are the host-bin shares of EC mass except the last, $D_{43}$ in nm and the inverse relative mean core mass. Optimizing the positive and negative residuals separately brackets every population on the grid. Twice the worst absolute residual agrees with the attainable gap within $10^{-5}$ m²/g at all three wavelengths for both five and full host bands.
- Core steps of 20, 10 and 5 nm paired with displacement steps of 0.05, 0.025 and 0.0125 give gaps of 5.98, 6.18 and 6.28. With $D_{43}$ the gaps are 1.54, 1.57 and 1.58. Extending core support to 20–400 nm gives 7.33 and 2.16. These are finite-grid results. Choices about which particles are physically possible matter more than numerical precision.

[Return to the study](index.md) · [Check the saved populations](data.md)
