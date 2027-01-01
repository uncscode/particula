# Smaller droplets reconcile rising counts with a weaker lidar return in the polluted Π Chamber

![Dry-air injection increased the number of 2–8 µm cloud droplets and reduced the number above 8 µm. The reconstructed counter spectrum gives +202 and −130 per cm³. The prescribed-flow model gave +209 and −104.](../../../images/pi-chamber-lidar/graphical-abstract.svg)

When warm, dry air entered the polluted Π Chamber, the counter recorded 72 more cloud droplets/cm³. At the same time the cloud lost a third of its liquid water and the lidar return weakened. We used the size distributions published by Yeom et al. to calculate which droplets scattered light back toward the laser. The cloud gained droplets between 2 and 8 µm and lost larger drops, which had supplied just over half the backscatter calculated at the counter. A chamber model with prescribed air motion and a fitted wet-droplet supply captured that shift. Along the central beam it matched the clean cloud’s 19% mean decrease in the interior. In polluted air it gave an 11% decrease against 23% measured. [Yeom et al. (2026)](https://doi.org/10.1029/2026GL123212)

## A counter and a lidar sample four steady clouds

Yeom et al. fed 130 nm salt seeds into the side of a 1 m high chamber. At each of two seed loadings, they measured a steady background cloud and a second cloud with warm, particle-free air entering through the roof at 20 L/min. The WELAS counter sampled at 0.65 m above the floor. The downward-looking 515 nm lidar measured returns at successive heights along the chamber axis. The supplement places the counter to one side of the beam but gives no horizontal separation. [Experimental methods and Figs. 1–2](https://www.osti.gov/servlets/purl/3484638) · [Supporting Fig. S1](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2026GL123212#support-information-section)

| At the counter, 0.65 m above the floor | Clean background → entrained | Polluted background → entrained |
| --- | ---: | ---: |
| Haze, 0.583–2 µm (cm⁻³) | 11 → 13 | 305 → 440 |
| Cloud droplets, 2–40.679 µm (cm⁻³) | 140 → 142 | 1,562 → 1,634 |
| Liquid water (mg/m³) | 136.7 → 85.3 | 306.9 → 207.1 |

The polluted cloud gained both haze and cloud droplets. Yeom et al. proposed that some droplets evaporated into haze and that brief, local increases in supersaturation activated nearby particles. A counter at one position sees the resulting size distribution. The lidar lets us ask how far that local shift can explain the change through the cloud. [Yeom et al., Figs. 1–2](https://www.osti.gov/servlets/purl/3484638)

We reconstructed 112 wet-diameter bins per cloud from Figure 1b, scaling each haze and cloud distribution to its published total. We read liquid water from Figure 1 with about ±2 mg/m³ graphical uncertainty and digitized 251 lidar points from Figure 2a. We could not retrieve the native data or estimate run-to-run variability. [Authors’ data archive](https://digitalcommons.mtu.edu/all-datasets/79/)

## Where the counter and lidar see the cloud

Follow three droplets around one of two modeled circulation rolls in the polluted chamber. The diamond marks the counter, which samples droplets at one point. The vertical line marks the lidar beam. Its return here averages 27 sampled heights between 0.30 and 0.70 m. For this illustration we placed the counter 13.5 cm to the side of the beam.

<iframe title="Animated Π Chamber overview with droplet paths, counter size distributions and lidar return" src="/study-data/pi-chamber-lidar/flow-animation/" loading="lazy" height="850" style="display:block;width:100%;border:0"></iframe>

The dashed and dotted curves show the two steady clouds measured by Yeom et al. The moving curves show how the model responds to a 60-second pulse or to continuous dry-air injection. Watch which droplet sizes become more abundant at the counter as the return along the beam weakens. [Open the animation full size](../../../../website/public/study-data/pi-chamber-lidar/flow-animation/index.html)

## How much of each cloud can one chamber flow describe?

We used two models to ask how the supply and movement of droplets shape the measured spectrum. The two-layer seed-growth model grows droplets from dry salt in four exchanging patches per layer. Particles and vapor mix between patches, and the modeled counter samples the upper-layer mean. The prescribed-flow model fits the supply of wet particles separately for each cloud and lets advection, turbulent diffusion and settling carry them to the instruments. All four states share the flow parameters and one lidar gain. Differences in fit can therefore reflect either the wet supply or how particles move.

![Measured size distributions and lidar profiles compared with two-layer seed growth and prescribed flow. The prescribed flow with a fitted wet supply gives smaller spectrum errors in all four clouds. In the polluted background, much of the lower lidar profile remains too weak.](../../../images/pi-chamber-lidar/kinematic-spectra-lidar.png)

In the top row, the clean background has a broad peak near 14 µm. In the polluted background the peak lies near 5 µm and shifts to 4 µm when dry air enters. The prescribed-flow model follows those peaks and gives smaller spectrum errors in every cloud. Across all four clouds its error is 12.4%, compared with 68.2% for two-layer seed growth. We scored both on the same size bins. Those bins were set aside when fitting prescribed flow. The two-layer case was selected using the full spectra and lidar profiles. [Comparison scores (figure ZIP)](../../../../website/public/study-data/pi-chamber-lidar/figure-data.zip)

| Cloud state | Measured / prescribed-flow cloud peak (µm) | Spectrum error, two-layer / prescribed flow | Lidar error, two-layer / prescribed flow |
| --- | ---: | ---: | ---: |
| Clean background | 13.9 / 11.5 | 88% / 19% | 37% / 12% |
| Clean entrained | 9.2 / 9.2 | 64% / 11% | 28% / 21% |
| Polluted background | 4.8 / 5.0 | 57% / 9% | 14% / 24% |
| Polluted entrained | 4.0 / 4.3 | 59% / 9% | 29% / 22% |

The table reports the peak of the count per log-diameter interval. Spectrum error is the sum of absolute count differences divided by the measured count in reserved bins. Lidar error is the root-mean-square difference divided by the mean observed return at reserved heights. Each cloud carries equal weight. Liquid water and published count totals constrain the fit across the whole spectrum, so these scores measure interpolation within the four clouds. [Water constraint and scoring details](instrument-constraints.md)

## Why does the polluted lidar return weaken?

In polluted air the counter gained about 202 droplets/cm³ between 2 and 8 µm and lost 130/cm³ above 8 µm. Multiplying each measured size bin by its 515 nm backscatter cross section shows why the return can fall. The smaller droplets contribute slightly more backscatter after entrainment, but the loss from larger drops outweighs that gain. The split uses the measured bin edge nearest 8 µm (8.056 µm). Dividing at 6 or 10 µm gives the same direction of change. [Size-resolved calculation (figure ZIP)](../../../../website/public/study-data/pi-chamber-lidar/figure-data.zip)

| Polluted wet diameter | Change from counter spectrum (cm⁻³) | Change from prescribed-flow spectrum (cm⁻³) | Calculated local backscatter from counter spectrum, background → entrained (10⁻³ m⁻¹ sr⁻¹) |
| --- | ---: | ---: | ---: |
| Haze, below 2 µm | +135 | +146 | 0.019 → 0.028 |
| Smaller cloud droplets, 2–8 µm | +202 | +209 | 2.74 → 2.85 |
| Larger cloud droplets, above 8 µm | −130 | −104 | 3.20 → 1.82 |
| All visible particles | +207 | +251 | 5.96 → 4.70 |

To recover the counter’s gain of **72 cloud droplets/cm³**, combine only the two rows above the 2 µm cutoff (+202 − 130). Including haze adds another 135/cm³ and gives the last row’s gain of 207/cm³. The larger drops made up about 326 of the 1,562 background cloud droplets per cm³, about 21%, yet supplied 3.20 / 5.96 ≈ **54% of the calculated backscatter from all visible particles** at the counter. Their loss cost 1.38 in the table’s backscatter units. Haze and smaller droplets together added only about 0.12.

The reconstructed counter spectrum gives a 21% decrease in local backscatter. The lidar measured a 23% decrease along a different path, averaged over the 27 heights shared by the polluted profiles between 0.30 and 0.70 m. Their agreement in direction is consistent with the loss of larger drops. Predicting the magnitude along the beam requires knowing how droplets are distributed with height. The prescribed-flow model already gives too little return through much of the lower polluted cloud before dry air enters and predicts only an 11% decrease in the interior. Across all four clouds its error at reserved lidar heights was 20.3%, compared with 28.2% for seed growth. [Paired interior returns (figure ZIP)](../../../../website/public/study-data/pi-chamber-lidar/figure-data.zip)

The dotted curves show why a good lidar profile alone can mislead. Keeping the background wet supply fixed slightly improves the fit to the polluted entrained profile, even though the model loses 267 cloud droplets/cm³ where the counter gained 72. We compare the range-corrected lidar return directly because the paper’s retrieved extinction also uses the counter spectrum. [Fixed wet-supply comparison](instrument-constraints.md#lidar-can-favor-a-model-that-loses-droplets) · [Extinction reference](extinction.md)

## Which chamber circulations fit the counter and the beam?

The four maps show how air could move under the same roof inflow. The inlet-only field carries dry air down from the roof and outward. One roll carries air across the beam. Paired rolls produce ascent or descent along the beam. The colors show air speed on a shared scale. Each panel gives the four-cloud errors for reserved size bins, reserved lidar heights and the water values used in calibration.

![Four modeled chamber flows on the same air-speed scale. Streamlines show inlet flow alone, a single roll, and paired rolls with central ascent or descent. The dashed line is the lidar axis. A diamond marks the assumed probe location. The single roll has the lowest spectrum error of the four shown, while the central updraft has the lowest lidar error.](../../../images/pi-chamber-lidar/kinematic-flows.png)

The joint calibration favored inlet-driven flow with turbulent diffusion. For a centered counter, the fitted diffusivity was 5 × 10⁻⁴ m²/s. The reserved lidar heights favored paired rolls with a 5 cm/s central updraft. At the assumed 13.5 cm counter offset marked by the diamonds, lidar errors were 20.2% for inlet-only flow and 17.7% for the updraft configuration. Spectrum errors were 12.4% and 13.0%, respectively. The fits also differ in where wet particles appear and how quickly they leave the visible size range. The ranking persisted across the tested offsets, but the actual circulation and probe separation remain unknown. [Placement tests](https://github.com/uncscode/particula/blob/main/studies/pi-chamber-flow/measurement-locations.md) · [2023 probe traverse](https://pmc.ncbi.nlm.nih.gov/articles/PMC10589611/) · [Independent circulation measurements](https://amt.copernicus.org/articles/14/5473/2021/)

<details>
<summary>Velocity equation and inlet geometry</summary>

The maps use a streamfunction $\psi$ to specify horizontal and vertical air velocity, $u=-\partial\psi/\partial z$ and $w=\partial\psi/\partial x$. The first term carries inlet air toward the exhaust. The second adds a circulation roll or a pair of rolls.

$$
\psi(x,z)=\frac{Q}{b}\big[F_{\mathrm{out}}(x)-F_{\mathrm{in}}(x)\big]\frac{z}{H}e^{(z-H)/L}
+\frac{U}{k}\sin\!\big[k(x+R)\big]\sin(\pi z/H).
$$

Here $x$ gives horizontal position relative to the beam and $z$ is height above the floor. The chamber has radius $R=1$ m and height $H=1$ m. A section of thickness $b=\pi R/2$ has the same volume as the cylindrical chamber. The functions $F_{\mathrm{in}}$ and $F_{\mathrm{out}}$ give the fractions of roof inflow and outflow to the left of $x$. We assumed a 0.16 m central inlet and two 0.20 m roof-edge outlets. The inlet flow rate $Q$ is zero in background air and 20 L/min during entrainment. The length $L$ sets how deeply the inlet flow reaches and is 0.35 m in the selected inlet-only field. Setting $U=0$ gives the inlet-only field. For rolls, $k=m\pi/(2R)$ with $m=1$ or $2$, and the sign of the roll velocity $U$ sets its direction.

</details>

## What must a dry-seed model explain?

A seed-growth mechanism has to sustain the dense background cloud as well as explain its response to dry air. The two-layer case selected for the spectrum figure starts too sparse and loses droplets under entrainment. Fitting the wet supply brings the prescribed-flow model close to both measured populations.

| Polluted cloud droplets (2–40.679 µm) | Background (cm⁻³) | With dry inflow (cm⁻³) |
| --- | ---: | ---: |
| Counter measurement | 1,562 | 1,634 |
| Two-layer seed growth, selected on spectrum and lidar | 757 | 675 |
| Prescribed flow with fitted wet supply | 1,582 | 1,687 |

A separate two-layer run illustrates why both counts matter. A localized dry inlet produced a gain of 73 droplets/cm³, almost exactly the measured 72, from a background of only 456/cm³. Matching the gain alone would therefore accept a simulated cloud missing more than two-thirds of its background droplets. The measured spectrum narrows the question to the extra 2–8 µm droplets. Did they grow into that size range near the counter, arrive from elsewhere, or stay suspended longer? A pulse of tagged salt, sampled at the counter and the floor, could distinguish earlier delivery from slower fallout. [Dry-seed comparison and tracer test](seed-growth.md) · [Two-layer replay](closure.py)

## Reproducing the comparison

Download the [source data](../../../../website/public/study-data/pi-chamber-lidar/source-data.zip) for the reconstructed observations and model inputs, or the [figure data](../../../../website/public/study-data/pi-chamber-lidar/figure-data.zip) to replot the curves, flow maps and graphical abstract. The [supporting tables](../../../../website/public/study-data/pi-chamber-lidar/supporting-tables.zip) preserve the dry-seed sensitivity calculations.

| Calculation | Inputs and results |
| --- | --- |
| Droplet spectra, water, lidar and prescribed flow | [Study inputs and replay instructions](https://github.com/uncscode/particula/tree/main/studies/pi-chamber-flow) |
| Optical contribution of each size range | [Size-resolved optical calculation](https://github.com/uncscode/particula/blob/main/studies/pi-chamber-flow/size_optics.py) |
| Dry-seed growth and localized dry-air injection | [Runnable two-layer example](closure.py) · [Observations and simulation outputs](https://github.com/uncscode/particula/tree/main/docs/data/pi-chamber-lidar) |
