# When could early particle loss explain the CLOUD8 volume gain?

In CLOUD8 run 1249.03, the initial SO₂ alone could explain the measured growth if about 59% of the particles left after depressurization disappeared before oxidation. This estimate assumes uniform loss across sizes and complete conversion to ammonium sulfate. Losing the same particles after oxidation would leave a large deficit. We test whether settling could account for that much early loss, then examine how chemistry and water affect a separate [simulation of a second cloud](index.md).

## Why the order of loss matters

[Hoyle et al. (2016), §4.3](https://doi.org/10.5194/acp-16-1693-2016) correct for the missing particles. Let $V_0$ and $V_1$ be the initial and final dry volume per cm³ of air. Let $r$ be the final particle count divided by the initial count. The corrected gain is

$$
G = V_1/r - V_0.
$$

Take $r=pk$, where $p=0.8$ is the fraction left after a common loss of gas and particles during expansion and $k$ is the fraction surviving further particle loss. Because expansion removes the same fraction of gas and particles, it leaves the available sulfur per particle unchanged. We use the Table 4 SO₂ value as a hypothetical starting concentration. The authors supplied gas throughout the experiment.

Divide the gas ammonia concentration in Table 5 by its mole fraction to estimate the molar density of air. Multiply by the SO₂ mole fraction and by the [molar volume of ammonium sulfate](https://www.merckmillipore.com/INTL/en/product/Ammonium-sulfate%2CMDA_CHEM-101816), 132.14/1.77 cm³/mol. Converting cm³ to µm³ gives the maximum dry salt volume $C$ per cm³ of initial air. This assumes enough oxidant and ammonia. We estimate $V_0$ on the same basis from initial particle ammonium divided by the measured ammonium-to-sulfate molar ratio.

If loss is uniform across sizes, the largest possible corrected gain is $C$ for loss after oxidation and $C/k$ for loss before oxidation. In the early case, the surviving fraction must therefore satisfy $k\leq C/G$. If the survivors retain all the original seed material, the most favorable limit becomes $k\leq(C+V_0)/(G+V_0)$.

| Quantity | 1249.03 | 1249.09 |
|---|---:|---:|
| Estimated seed volume (µm³/cm³) | 1.96 | 6.30 |
| Maximum early survival $k$ with uniform loss | 0.414 | 0.543 |
| Corresponding total survival $r$ | 0.331 | 0.435 |
| Maximum $k$ with all seed material retained | 0.498 | 0.674 |
| Extra sulfur needed with late loss (µmol per chamber) | 1.91 | 2.00 |

Start with 100 particles in run 1249.03. Expansion leaves 80. At the uniform-loss limit, 41.4% of those 80 survive until oxidation, or about 33 of the original 100. The additional loss is about 47 particles. That is 59% of the 80 left after expansion. The volume correction uses the fraction of the original count still present, so divide the final volume by 0.331.

At $k=C/G$, two histories produce identical corrected gains and final counts. In the first, the cloud loses particles before converting the initial SO₂. In the second, it converts both the initial and additional SO₂ before losing particles. This second history requires at least $26.1p(G-C)/(132.14/1.77)$ µmol of extra sulfur in the 26.1 m³ chamber. The lost particles then carry away an extra 7.03 µg of newly formed sulfate per m³ in run 1249.03 and 7.36 µg/m³ in run 1249.09, using 96.06 g/mol for sulfate.

For gradual uniform removal, let $b=(1+k)/2$ be survival halfway through the additional loss. Let $q$ be the fraction of oxidation that follows that point. The count correction can amplify the contribution of each unit of sulfate by at most $1/b$ before that point and $1/k$ afterward. For complete conversion,

$$
q \geq \frac{G/C-1/b}{1/k-1/b}.
$$

For run 1249.03 with $k=0.35$, at least 68% of oxidation must occur after half the additional particle loss. At 90% conversion, replacing $C$ by $0.9C$ raises that minimum to 87%.

## Could settling remove enough particles before oxidation?

We used Particula’s slip-corrected settling velocities at the minimum temperature. The chamber volume and [3 m diameter](https://ep-news-wp.web.cern.ch/cloud-experiment/) imply an effective height of 3.69 m. We divided the activated population into 48 equal-count lognormal quantiles and scaled their volumes to the tabulated liquid water. We assumed that unactivated particles stayed airborne.

For fall distance $z$ and height $H$, a well-mixed population retains $\exp(-z/H)$. A still column that starts uniformly filled retains $\max(1-z/H,0)$. We integrated over 120 intervals. The reference uses a sine pulse of liquid water and a standard deviation of 0.13 in log diameter. We also tried widths of 0, 0.25, and 0.40, squared sine pulses, and constant peak water. Durations span 240, 300, 360, 400, 500, and 600 seconds.

To give the initial SO₂ the best chance of explaining the gain, we assumed that all settling preceded oxidation. We combined the lowest still-air survival with three further adjustments.

- Reduce the graph reading by 5%. Reduce the corrected final volume by 14%, then subtract another 8% of the volume that the whole initial count would occupy at 50 nm. This overstates the correction available for small particles.
- Increase the estimated initial volume by 22% below 50 nm and 14% above. Retain it all and add 17.031 g/mol of ammonia per missing ammonium equivalent to neutralize the original seed.
- Raise SO₂ by 0.05 ppb. Allow residual water at 3% relative humidity by multiplying the total available volume by $1+0.61(0.03/0.97)$.

Divide the available volume by the surviving fraction $k$, then subtract the result from the adjusted final volume. A positive difference means that the initial supply still falls short. For run 1249.03, the difference turns negative between 500 and 600 s with liquid water held at its peak. Several assumptions behind this result, especially preserving all seed material while droplets settle out, would be difficult to realize together. By comparison, the reference case with well-mixed air retains 77% of the particles even at 600 s.

## What passes into a second cloud?

For the second-cloud simulations, we applied only the common 20% loss of gas and particles. We fitted a lognormal seed distribution between 17 and 415 nm to the published number concentration and median diameter and our estimate of seed volume. Starting with the largest seeds, we selected enough particles to match the fraction that exceeded 1 µm in the authors’ cloud model. We split one bin as necessary.

**Tracer calculation.** For each run, divide the published modeled gain by $C$ to obtain exposure $E$. Maintaining SO₂ then gives $CE$ by construction. Depleting it gives $C[1-\exp(-E)]$. Particula’s resolved chemistry represents the activated drops by one weighted particle at peak water for 180 s. We set its uptake probability from collision speed, cross section, number, and exposure. Six and twelve CUDA steps reproduced the analytic finite gain within 0.001 µm³/cm³. We used the analytic values to distribute equal added volume per activated seed.

**Size-dependent chemistry.** We also calculated oxidation separately in each activated size class using the equilibrium and Henry coefficients in [Hoyle et al., Tables 1 and 2](https://acp.copernicus.org/articles/16/1693/2016/acp-16-1693-2016.pdf#page=10) and the oxidation rates in [Table 3](https://acp.copernicus.org/articles/16/1693/2016/acp-16-1693-2016.pdf#page=13), with the ammonia parameters given here. At each midpoint step we solved charge balance and partitioned SO₂ and ammonia across droplets sharing the same air. A finite supply accounts for both dissolved and reacted material. We used the minimum temperature, tabulated ozone, liquid diffusion, gas transport, and an ozone accommodation coefficient of 0.04. The [ammonia Henry coefficient](https://henry.mpch-mainz.gwdg.de/henry/casrn/7664-41-7) is 0.59 mol m⁻³ Pa⁻¹ at 298.15 K with temperature coefficient 4,200 K. Dry salt equivalents track oxidized sulfur even when neutralization is incomplete.

**Ammonia ionization.** For NH₃(aq) + H₂O ⇌ NH₄⁺ + OH⁻, [Shah et al. (2020), Table 2](https://acp.copernicus.org/articles/20/12223/2020/acp-20-12223-2020.pdf#page=5) give $K_b(298\,\mathrm{K})=1.7\times10^{-5}\,\mathrm{M}$ and a slope of −450 K. With $T$ in kelvin, we use

$$
K_b(T)=K_b(298)\exp[-450(1/T-1/298)].
$$

Hoyle et al. print −4353.09 K in Table 1. We do not know which value their code used. We checked the slope independently using $K_b=K_w/K_a$, where $K_a$ describes NH₄⁺ ⇌ H⁺ + NH₃(aq). [Goldberg et al. (2002), §8](https://www.nist.gov/system/files/documents/srd/jpcrd615.pdf#page=129) give 51.95 kJ/mol for that dissociation at 298.15 K. Combining it with the water ionization slope in Hoyle et al. gives $-\Delta H_b/R\approx -6710+51950/8.314\approx -462$ K. This check supports the rounded cloud chemistry value.

At 278 K the change raises $K_b$ from 5.944 × 10⁻⁶ to 1.525 × 10⁻⁵ M. At fixed pH and gas concentration, the ammonium from dissolved ammonia scales with $K_b$. A smaller value therefore makes the fit call for more ammonia. The sulfur inventory and tracer calculations use neither ammonia ionization nor the fitted multipliers.

We fitted two alternatives to the **modeled** gains for runs 1249.03 and 1249.09 by minimizing squared log ratios. One fit multiplied the ammonia supply by 2.324. The other multiplied the oxidation rates by 4.309. Using the slope printed in Table 1 gave 5.885 and 21.356, respectively.

A separate screen used 4,096 scrambled Sobol settings per run (seed 20131120) for each of two assumptions. In one case the seed ammonium stayed fixed. In the other, an external source supplied ammonium in proportion to newly formed sulfate at the initial ammonium-to-sulfate molar ratio. We varied ammonia and rate multipliers logarithmically (0.1–20 and 0.316–31.6), water allocation exponent (0–1.2), pulse asymmetry (±0.8), duration (240–360 s), midpoint water (±0.05 g/m³), and activated fraction (±10%).

[Table 5](https://acp.copernicus.org/articles/16/1693/2016/acp-16-1693-2016.pdf#page=14) reports the peak additional ammonium in the droplets. Hoyle et al. attribute that uptake to gas-phase ammonia (§4.2.3). Our fixed-seed cases (`follow=0`) use the same definition. The external-source cases (`follow=1`) test how the comparison changes if we count both sources. At each time step we added the prescribed ammonium to the ammonium from dissolved ammonia, then took the maximum of that sum over time. Both cases exclude the initial seed ammonium.

Of 32,768 cases, 3,569 came within 20% of modeled growth. None also reproduced maximum pH at the median activated size within 0.2 and peak additional ammonium within 25%. These tolerances test model consistency.

**Second ascent.** We carried the dry residues and untouched seeds into fresh air at 95 kPa, 283 K, and 99% relative humidity with [hygroscopicity κ of 0.61](https://acp.copernicus.org/articles/7/1961/2007/acp-7-1961-2007.pdf#page=5). Particula’s adaptive ParcelROS3 solver used a relative tolerance of 10⁻⁶. We verified that total water varied by less than 10⁻⁹ kg/kg. At each height, we counted particles whose wet diameter met or exceeded each threshold and reported the counts per local cm³ of air. We did not model an instrument response.

## Which differences survived refinement?

Within each pair of ascents, only the SO₂ supply in the first cloud differed. We subtracted the finite result from the maintained result. Across pairs, we varied the shape of the seed size distribution while preserving all three fitted quantities. We also varied temperature (278–288 K), κ (0.53–0.72), ascent speed (±15%), duration, and pulse shape. We used a scrambled Sobol sequence with seed 124903. At fractional time $t$, the pulse was proportional to $\sin(\pi t)[1+b\cos(\pi t)]$ with $|b|\leq0.8$. We fixed either the midpoint or the maximum. A fitted power of dry diameter allocated water to match the modeled median droplet size at the chosen water content.

The midpoint comparison used 64 pairs per run and chemistry. The peak comparison used 16 settings at three water levels. At the central peak water level, we repeated the first 12 settings with finer resolution. We increased the number of dry size bins from 1,024 to 1,536 and chemistry steps from 600 to 1,200 while halving parcel output spacing from 0.25 to 0.125 m. For run 1249.09 with the ammonia fit, the median count difference at or above 3 µm changed from +218 to +214 droplets/cm³.

We also repeated the lowest and highest water levels for the settings with the two smallest and two largest decreases in the count difference. With finer resolution, the decreases changed from 26, 59, 238, and 250 to 43, 49, 268, and 260 droplets/cm³. All four retained their sign. These selected cases test numerical resolution. The [saved tables and scripts](data.md) let readers examine other settings.
