# Different aging pathways fit the shift toward lower volatility in Williams Flats smoke

![NASA’s four-engine DC-8 samples the plume. The aged smoke retained 19.7% of its optical volume. Two Particula fits give cumulative vapor uptake of 0.074 and 0.017 µg per standard m³ per ppbv excess CO.](../../../images/williams-flats-smoke/toc.svg)

Overnight, the fraction of Williams Flats smoke particle volume remaining after heating to 350 °C rose from 8% to 20%. Could changes within the particles explain this increase, and how much organic vapor did the fits require? We fitted Particula to the aircraft size distributions, organic composition and two heater measurements. Two fits reproduced the aged hot fraction while inferring markedly different amounts of vapor uptake. With the organic hydrogen-to-carbon ratio (H:C) withheld, the fit took up 0.074 µg per standard m³ per ppbv of excess carbon monoxide and predicted aged H:C of 1.23. A fit that included H:C and allowed hydrogen-rich material to oxidize inside the particles took up 0.017 in the same units and predicted 1.67, close to the measured 1.69. The elemental measurements narrow the plausible pathways. The amount of condensation still depends on how the model represents the organics.

## Two heaters sampled the Williams Flats plume as it aged

NASA’s DC-8-72 sampled fresh Williams Flats smoke on 7 August 2019 and intercepted the aged plume the following day. Saide et al. asked why aging smoke extinguished more light per unit aerosol mass. They used two heaters to test whether the particles’ tendency to evaporate changed along with their size and optical properties. The hot instrument measured optical particle volume after roughly 1–2 seconds at 350 °C. That volume includes refractory material and depends on optical sizing. The cooler instrument measured the fraction of nonrefractory organic mass remaining after about 70 seconds at 40 °C. [Saide et al., 2022](https://doi.org/10.1029/2022GL099175) · [NASA flight log](https://asapdata.arc.nasa.gov/sensors/master/missions.html) · [NASA aircraft description](https://www.nasa.gov/aeronautics/dc-8-aircraft/) · [FIREX-AQ aerosol measurements](https://doi.org/10.5067/ASDC/FIREXAQ_Aerosol_AircraftInSitu_DC8_Data_1)

We first checked whether the hot-heater age trend survived a comparison at similar organic aerosol loading, since loading itself affects gas–particle partitioning. Reintegrating the archived heated and unheated size spectra recovered the increase across all three age groups in Saide et al.’s Figure 1k (Table 1a). At 40 °C their fresh-smoke volatility distribution also predicted the earlier of two selected measurements much more closely than the later one (Table 1b).

*Table 1a. At an organic aerosol loading of 100–200 µg per standard m³, the fraction of 0.10–1.00 µm particle volume surviving the hot heater more than doubled. We read Saide et al.’s measured medians from Figure 1k to about ±0.002. The reconstruction takes medians of individual heated-to-unheated volume ratios.*

| Smoke age | Saide et al., measured hot volume fraction | Reconstructed hot volume fraction |
| --- | ---: | ---: |
| Less than 2 h | 0.074 | 0.073 |
| 2–10 h | 0.101 | 0.106 |
| 10–50 h | 0.200 | 0.203 |

*Table 1b. Saide et al.’s Figure S9 compares warm-heater measurements with their calculation using a fresh-smoke volatility distribution. That calculation reproduced the earlier sample more closely. The marks can be read to about ±0.006 in retained fraction.*

| Smoke age | Measured warm organic mass fraction | Saide et al., fresh-smoke calculation |
| --- | ---: | ---: |
| 4.1 h | 0.51 | 0.53 |
| 26.6 h | 0.85 | 0.60 |

A finite heating time leaves two explanations open. Particles may retain more material because they are larger and evaporate more slowly, or because their organics have shifted to lower volatility. That shift could occur through condensation of oxidized vapor or through reactions within the particles. The size spectra and the bulk composition help test those explanations together. [Saide et al., supporting information, Figure S9](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9788259/supplementaryFiles)

## How much atmospheric vapor uptake do the measurements require?

### One parcel supplies both heater inlets

Each simulated parcel starts from the dry particle spectrum measured at the 0.67 h crossing. We prescribed dilution and meteorology between that crossing and each sampled endpoint. Within the parcel, particles grouped by dry size coagulate, react and exchange organic species with a common gas reservoir. At the endpoint, the hot and warm instruments draw from the modeled parcel. The evaporation calculation uses the same species, diffusion, particle curvature and ideal organic mixing in each branch, with the inlet temperature and residence time specific to that instrument. [Parcel, inlet and fitting methods](methods.md) · [Cappa, thermodenuder evaporation model](https://doi.org/10.5194/amt-3-579-2010)

We represented the emitted organics with six populated bins from the biomass-burning volatility distribution of May et al. Each bin has an effective saturation mass concentration (C*) between 0.01 and 10,000 µg m⁻³ at 298 K. Lower C* favors partitioning into particles. We assigned surrogate formulas to represent compounds with similar behavior. [May et al., biomass-burning volatility distributions](https://doi.org/10.1002/jgrd.50828)

Three Particula fits recur throughout the comparison. The H:C-withheld fit represents the six source bins with C₈H₁₀ compounds containing two to four oxygen atoms. It fits the organic oxygen-to-carbon ratio (O:C), organic mass, particle counts, size spectra and heater responses. The H:C-fitted case also fits bulk organic H:C and permits a hydrogen-rich source surrogate, C₈H₁₆O₄. Both cases allow gas oxidation and particle accretion, in which smaller organics combine to form larger molecules. The H:C-fitted case with particle oxidation additionally allows condensed C₈H₁₆O₄ to form C₈H₁₄O₆. Table 1b identifies the separate calculation by Saide et al.

*Table 2. Each comparison samples a different property of the modeled parcel. Excess CO is the enhancement above background and serves as a dilution tracer.*

| Stage | Measured or prescribed conditions | Output compared with observations |
| --- | --- | --- |
| Atmosphere | Crossing age, endpoint temperature, pressure and excess CO, exponential dilution between endpoints | Organic mass per excess CO, atomic ratios and dry size spectra |
| Hot optical inlet | Inlet dilution, pressure, prescribed warm-up to 350 °C, nominal 1.5 s residence | Heated size bands, counts above 20 nm and volume fraction remaining |
| Warm organic-mass inlet | 40 °C, 70 s residence, inlet loading inferred from nearby measurements at the plotted smoke age | Organic mass fraction remaining |
| Independent flight instruments | Optical wavelength or cloud-counter supersaturation | Dry extinction or cloud condensation nuclei (CCN) per excess CO |

The dry and hot size comparison uses 21 fresh transects (0.67–3.81 h) and eight blocks from one aged encounter (19.20–24.34 h), each above 50 ppbv excess CO. The 8% and 20% hot fractions in the opening use background-corrected window enhancements. Table 1a instead compares individual volume ratios at matched organic aerosol loading. For the warm heater, Saide et al.’s Figure S9 gives ages and fractions without sample timestamps or individual inlet loadings. Nearby flight measurements supplied loading estimates for 38 of 39 discernible marks. These estimates enter the fit alongside the directly measured dry and hot constraints.

### Size spectra limit how much vapor the fit can exchange

A fit can reproduce the heated volume fraction while putting that volume in particles of the wrong size. In the 48 measured optical diameter channels, the dry volume distribution shifted toward larger particles from fresh to aged smoke. The H:C fit with particle oxidation reproduced the fresh peak at 309 nm. In aged smoke it put the dry peak at 394 nm, compared with 435 nm measured, and the heated peak at 230 nm, compared with 266 nm measured. Both aged model peaks fell below the measurements across the central 80% of the paired refits.

![Dry and heated optical volume spectra at 48 measured diameters for fresh and aged smoke. The model reproduces the fresh dry peak and puts both aged peaks at smaller diameters than measured.](../../../../website/results/williams-flats-smoke/figure-5-1.png)

*Figure 1. Each point is a native optical channel. Points and bars show the median and middle half of 21 fresh transects or eight aged blocks with excess CO above 50 ppbv. The line shows the nominal Particula fit with H:C and particle oxidation. Shading spans the 10th–90th percentiles of the modeled flight medians across 32 matched Monte Carlo draws. For each channel, measured and simulated counts are converted to volume using the same calibrated midpoint and divided by the logarithmic diameter width. The two flights share a vertical scale within each row. The heated row has its own scale so the residue is visible.*

| Peak of the volume distribution | Aircraft (nm) | Nominal model (nm) | Model 10th–90th percentile (nm) |
| --- | ---: | ---: | ---: |
| Fresh, dry | 309 | 309 | 309–324 |
| Fresh, 350 °C | 134 | 163 | 148–163 |
| Aged, dry | 435 | 394 | 375–394 |
| Aged, 350 °C | 266 | 230 | 219–242 |

*Table 3. Peak diameters are the channel centers with the greatest volume per logarithmic diameter interval. The last column uses the peak of each draw. Omitting one aged block at a time left both measured aged peaks unchanged. The corresponding fresh heated peak varied from 134 to 189 nm.*

The fit used six broader optical bands. Figure 1 retains the fitted parameters and resolves 50 source sizes, one per measured channel plus two smaller sizes constrained by particle counters. Splitting these groups into 98 or halving the time steps preserved all four nominal peak diameters. The initial spectrum came from a fresh crossing, so agreement on the fresh flight partly reflects that shared input. [Six-band calibration and native-channel comparison](compare.py)

Size measurements also limited the mass the model could transfer into particles. In the H:C-withheld case, adding size constraints reduced gross aged vapor uptake from 0.162 to 0.074 µg per standard m³ per ppbv excess CO. Absolute volume was less certain than diameter. Over the size range with high mass-spectrometer transmission, the two instruments gave a median volume-weighted diameter of 283 nm across 58 fresh samples. The volume inferred from mass was 1.76 times the optical volume (interquartile range 1.31–2.01). [Size calibration and instrument comparison](methods.md)

### The hot heater and elemental ratios favor different parts of the chemistry

Switching the pathways on individually shows what each measurement contributes. Fitting gas oxidation of a volatile C₈H₁₀O₂ precursor into a condensable C₈H₁₀O₈ surrogate raised aged particle O:C from 0.462 to 0.616, but moved the hot fraction farther from the aircraft value. Allowing pairs of condensed C₈ units to form the less volatile C₁₆H₁₈O₁₄ surrogate gave a fitted hot fraction that rose from 0.163 to 0.206, close to the measured 0.197. With both pathways, the fit reproduced both heater fractions and still underestimated aged particle O:C (Table 4).

*Table 4. Aged flight medians from Particula process tests with H:C withheld. The four fits use the same source surrogates and size, heater, organic mass and O:C measurements. The gas-only and particle-only rows each add one process to partitioning and collisions.*

| Modeled process | Hot volume fraction | Warm organic mass fraction | Particle O:C |
| --- | ---: | ---: | ---: |
| Aircraft | 0.197 | 0.847 | 0.699 |
| Partitioning and collisions | 0.163 | 0.807 | 0.462 |
| Plus gas oxidation | 0.155 | 0.823 | 0.616 |
| Plus particle accretion | 0.206 | 0.794 | 0.492 |
| Both gas oxidation and particle accretion | 0.201 | 0.847 | 0.642 |

The gas precursor represents a mixture. For example, measured creosol emissions in three other Williams Flats source encounters could supply only 13–27% of the observed hot-volume gain under a calculation that adds two oxygen atoms and retains all products. Laboratory work on guaiacol and syringol supports both oxygen addition and fragmentation. Daylight and nitrate-radical chemistry can both contribute in wildfire plumes, but the aircraft observations leave the integrated overnight oxidant exposure uncertain. [Gkatzelis et al., wildfire emissions](https://doi.org/10.5194/acp-24-929-2024) · [Yee et al., phenolic oxidation](https://doi.org/10.5194/acp-13-8019-2013) · [Decker et al., plume oxidants](https://doi.org/10.5194/acp-21-16293-2021)

### Fitting bulk organic H:C changes the inferred vapor budget

A model can match the aged hot fraction with too little hydrogen in its organics. The C₈H₁₀ source surrogates have H:C of 1.25, the highest ratio in the H:C-withheld formulation. The aircraft measured 1.74 fresh and 1.69 aged. Scoring H:C with those same formulas gave only 1.23 aged. The C₈H₁₆O₄ surrogate has H:C of 2 and permits higher bulk H:C. In our particle-oxidation case it can lose hydrogen and gain oxygen under prescribed daylight. Oxygenated aliphatics have been observed alongside sugars and aromatics in other wildfire particle samples. The formula and vapor pressure of this particular surrogate remain modeling assumptions. [Wildfire particle speciation](https://doi.org/10.5194/acp-21-5719-2021)

![Fresh and aged measurements and fitted distributions for hydrogen-to-carbon and oxygen-to-carbon ratios, hot volume retention and warm organic mass retention.](../../../../website/results/williams-flats-smoke/figure-3-1.png)

*Figure 2. All three modeled series are Particula fits to the aircraft measurements. The two H:C-fitted cases include C₈H₁₆O₄ and differ in whether it can oxidize in the particles. Aircraft intervals give the interquartile range across sampling windows. Model intervals give the 10th–90th percentiles of flight medians across refits, with 64 draws for H:C withheld and 32 matched draws for each H:C-fitted case. The two flights sampled one overnight aging episode.*

*Table 5. Nominal Particula fits to both flights. Oxidizing C₈H₁₆O₄ in the particles reverses the modeled H:C trend and reduces inferred vapor uptake. All three fits underestimate fresh organic mass. Paired values are fresh / aged.*

| Quantity | Aircraft | H:C withheld | H:C fitted | H:C fitted + particle oxidation |
| --- | ---: | ---: | ---: | ---: |
| H:C | 1.743 / 1.691 | 1.243 / 1.229 | 1.661 / 1.697 | 1.688 / 1.672 |
| O:C | 0.456 / 0.699 | 0.461 / 0.642 | 0.467 / 0.622 | 0.477 / 0.672 |
| Hot volume fraction | 0.081 / 0.197 | 0.079 / 0.201 | 0.083 / 0.200 | 0.081 / 0.196 |
| Warm organic mass fraction | 0.551 / 0.847 | 0.601 / 0.847 | 0.653 / 0.832 | 0.647 / 0.855 |
| Organic mass per excess CO (µg sm⁻³ ppbv⁻¹) | 0.522 / 0.265 | 0.220 / 0.189 | 0.197 / 0.194 | 0.200 / 0.190 |
| Cumulative aged uptake (µg sm⁻³ ppbv⁻¹) | — | 0.074 | 0.043 | 0.017 |

Table 5 compares the three nominal fits. Cumulative uptake counts additions from vapor across species and size groups over the atmospheric trajectory. Evaporation can occur along the same trajectory. For example, the fit with particle oxidation took up 0.017 and released 0.054 µg sm⁻³ ppbv⁻¹ in the aged case. All three fits underestimate fresh organic mass per excess CO, which limits confidence in their absolute mass budgets.

How much of the drop in uptake came from fitting H:C itself? Comparing the first two model columns in Table 5 also changes which molecules the fit can use. The [replay archive](methods.md#reproduce-a-flight-median-or-redraw-a-figure) includes a fourth fit that separates these changes. In `aging-chemistry/rich-family/nominal-metrics.csv`, select day 8 and compare `rich-blind` with `both-nominal`. Both allow the hydrogen-rich surrogate and exclude its particle-phase oxidation.

Adding H:C to that fit reduced cumulative uptake by 0.020 µg sm⁻³ ppbv⁻¹, from 0.063 to 0.043. The inferred source mass share of the hydrogen-rich surrogate and its accretion product rose from 38% to 58%, bringing aged H:C from 1.545 to 1.697, close to the measured 1.691. Yet H:C still rose with age in that fit, while the aircraft recorded a decline.

Allowing particle oxidation in the final column lowered nominal uptake further to 0.017 and reversed the modeled H:C trend. The decline of 0.016 was smaller than the observed 0.051. Subtracting nearby backgrounds changed carbon-weighted fresh H:C by less than 0.001 in the 11 eligible crossings. The aged flight lacked a comparable elemental background. [Aerosol mass spectrometer elemental calibration](https://doi.org/10.5194/acp-15-253-2015)

### The heater permits a range of volatility distributions

Similar heater fractions can correspond to very different volatility distributions (Table 6). Raising the assumed C* of the oxidation product from 0.357 to 94.38 µg m⁻³ raised inferred aged vapor uptake from 0.017 to 0.040 µg sm⁻³ ppbv⁻¹. The aged hot fraction changed by only 0.004. Even the reported fraction of low-volatility material depends on whether a populated bin falls just above or below the chosen cutoff.

*Table 6. The mass fraction with C* strictly below 1 µg m⁻³ at 298 K changes markedly across fitted mixtures with almost identical aged hot fractions. The last two rows move one source bin across the reporting threshold.*

| Particula fit | C* changed (µg m⁻³) | Low-volatility mass fraction, fresh / aged | Aged hot volume fraction |
| --- | --- | ---: | ---: |
| H:C fitted + particle oxidation | Product 0.357 | 0.156 / 0.685 | 0.196 |
| H:C fitted + particle oxidation | Product 94.38 | 0.132 / 0.386 | 0.200 |
| H:C fitted | Source 0.99 | 0.555 / 0.844 | 0.200 |
| H:C fitted | Source 1.00 | 0.111 / 0.377 | 0.200 |

### Fitting fresh and aged smoke gives a closer match than transferring a fresh-only fit

How far does a fit to fresh smoke carry into the next day? We refitted the two H:C-fitted cases on 32 paired Monte Carlo draws that varied the sampled windows, calibration, sizing, initial counts, age and heater residence time. With both flights in the fit, the particle-oxidation case gave a median aged vapor uptake of 0.015 µg sm⁻³ ppbv⁻¹ (10th–90th percentiles 0.009–0.027). The nominal result of 0.040 for the more volatile product falls outside this interval. Uncertainty about the chemistry matters even after propagating the measurement and fit uncertainties.

*Table 7. Both calibrations use measured age, CO and meteorology at the aged endpoint. Each entry gives a modeled median and its 10th–90th percentile range across refits. The fresh-only calibration excludes all aged responses. The proposed particle pathway was informed by the aged H:C measurement, so this transfer test is retrospective.*

| Aged outcome | Aircraft | Fit both flights | Fit fresh flight only |
| --- | ---: | ---: | ---: |
| Hot volume fraction | 0.197 | 0.197 (0.189–0.211) | 0.294 (0.251–0.357) |
| Warm organic mass fraction | 0.847 | 0.853 (0.826–0.877) | 0.757 (0.518–0.859) |
| H:C | 1.691 | 1.672 (1.660–1.681) | 1.706 (1.629–1.771) |
| O:C | 0.699 | 0.671 (0.658–0.684) | 0.640 (0.583–0.710) |

The fresh-only fit predicted that 29% of the aged volume would survive heating, compared with 20% measured. Even its 10th percentile was 25%. The nominal fresh-only particle oxidation rate was effectively zero. Including the aged measurements raised the fitted rate to 0.139 h⁻¹ at peak daylight. The two-flight fit describes this overnight episode more closely, while its performance in another plume remains open.

## Independent optics and CCN measurements test the fitted particles

The independent instruments tested two consequences of the fitted sizes and composition. Dry particles attenuate light through scattering and absorption. At 532 nm the fit captured part of the observed increase in extinction per excess CO with age, while underestimating extinction on both flights. The cloud condensation nuclei (CCN) counter tested how many particles activate at a specified supersaturation. Table 8a uses a prescribed refractive index for extinction and a prescribed hygroscopicity for CCN on the fitting grid. Table 8b repeats the CCN control on the finer grid used to calculate water uptake from composition.

*Table 8a. These measurements were withheld from fitting. Predictions from the H:C fit with particle oxidation give medians (10th–90th percentiles) across the paired refits. Extinction is the attenuation of light by particle scattering and absorption.*

| Independent measurement per ppbv excess CO | Aircraft fresh / aged | Model fresh | Model aged |
| --- | ---: | ---: | ---: |
| Dry extinction at 532 nm (Mm⁻¹ ppbv⁻¹) | 1.52 / 1.77 | 1.15 (0.92–1.37) | 1.32 (1.11–1.53) |
| CCN at nominal 0.34% supersaturation (standard cm⁻³ ppbv⁻¹) | 22.4 / 0.032 | 17.4 (16.7–18.7) | 9.4 (8.8–10.1) |

### How much water do the fitted organics take up?

The three organic classes produced similar fresh CCN counts with formula-based molar masses, even though their water uptake below saturation differed. At 0.34% supersaturation, the aircraft measured a fresh enhancement of 22.4 standard cm⁻³ per ppbv excess CO. Using the fitted dry sizes and composition, the Binary Activity Thermodynamics (BAT) model predicted 18.0 for each class. At water activity 0.80, the corresponding fresh diameter growth ranged from 4% for hydroperoxide-containing organics to 11% for hydroxyl/carboxyl organics.

*Table 8b. Each modeled row summarizes 32 paired replays of the H:C fit with particle oxidation, using 50 dry size cohorts. Each replay takes the median across 21 fresh windows and, separately, eight blocks from one aged encounter. CCN columns give the median and 10th–90th percentiles across replays, in standard cm⁻³ per ppbv excess CO. The final column gives median wet-to-dry diameter ratios calculated from total particle volume at water activity 0.80. Each class assignment applies to all organic surrogates in that scenario.*

| Organic molar mass | BAT functional class | Fresh CCN | Aged CCN | Diameter ratio, fresh / aged |
| --- | --- | ---: | ---: | ---: |
| Aircraft measurement | | 22.4 | 0.032 | |
| Formula | Hydroxyl/carboxyl | 18.0 (17.0–19.0) | 9.1 (8.5–9.7) | 1.11 / 1.15 |
| Formula | Ketone | 18.0 (17.0–19.0) | 9.1 (8.5–9.7) | 1.07 / 1.11 |
| Formula | Hydroperoxide-containing SOA | 18.0 (17.0–19.0) | 9.1 (8.5–9.7) | 1.04 / 1.06 |
| From volatility | Hydroxyl/carboxyl | 17.5 (16.4–18.3) | 9.0 (8.4–9.7) | 1.11 / 1.15 |
| From volatility | Ketone | 17.5 (16.4–18.3) | 9.0 (8.4–9.7) | 1.07 / 1.11 |
| From volatility | Hydroperoxide-containing SOA | 10.0 (7.7–10.9) | 8.9 (8.3–9.6) | 1.04 / 1.06 |
| Prescribed hygroscopicity control | | 17.3 (16.6–18.7) | 9.0 (8.4–9.7) | 1.13 / 1.13 |

The flight fit constrains bulk O:C and H:C. For each surrogate we used its assigned elemental ratios, zero N:C and a molar mass to estimate density. BAT gives the activity of water mixed with that organic. We added the water volumes at a common activity across species, treated the dry core as insoluble and calculated Köhler activation at 298 K with the surface tension of water (0.072 N m⁻¹). The CCN comparisons propagate dry-fit and supersaturation uncertainty. [Gorkowski, Preston & Zuend, BAT thermodynamics](https://doi.org/10.5194/acp-19-13383-2019)

The hydroperoxide-containing case was most sensitive to how we assigned molar mass. For example, C₈H₁₆O₄ gives 176 g mol⁻¹ by formula. Treating its effective saturation concentration of 10 µg m⁻³ as a pure-component value at the same elemental ratios gives 266 g mol⁻¹. Using volatility-derived masses for all surrogates lowered the fresh prediction for this class to 10.0. Across two alternative dry volatility fits, the nominal fresh prediction ranged from 9.2 to 17.0 for the same class. The fresh counter therefore has limited power to identify functional groups. [Li et al., CHO volatility relation, Eq. 2 and Table 1](https://doi.org/10.5194/acp-16-3327-2016)

All six BAT cases overpredicted aged CCN, with medians of 8.9–9.1 against 0.032 measured. Within the eight aged blocks used for the comparison, the counter reported zero CCN alongside a positive particle count during 3,043 of 4,643 paired seconds (66%). Its operating records are needed to interpret the discrepancy. A separate test of molecular class is available below saturation. The aircraft measured humidified and dry extinction at 664 nm. Calculating extinction from the predicted wet sizes at the instrument humidity would test the class-dependent growth in Table 8b.

## Which measurements could distinguish condensation from particle chemistry?

Extending hot-heater residence from the nominal 1.5 s to 3 s separates three explanations that fit the available inlet measurements. We fitted the intact-product and two thermal-breakup cases separately with H:C withheld. Each 3 s prediction therefore uses that case’s fitted inlet composition. The resulting aged volume fractions span 0.149–0.201 (Table 9). Resolving the smallest predicted difference would require paired fraction precision appreciably finer than 0.014. Measuring outlet sizes and gas-phase fragments alongside the fraction would help establish whether the material broke up in the heater.

*Table 9. Independently calibrated thermal-breakup cases give different predictions at longer hot residence. In the separate warm-heater test, simulating tenfold extra inlet dilution with each H:C fit held fixed changes its mass fraction by at most 0.003.*

| Predicted aged response | Reference condition | Changed condition | Fraction remaining |
| --- | --- | --- | ---: |
| Hot volume at 3 s | Intact product, 0.201 | Breakup half-life 6 s at 623 K | 0.187 |
| Hot volume at 3 s | Intact product, 0.201 | Breakup half-life 1.5 s at 623 K | 0.149 |
| Warm mass at 70 s, H:C fitted | No extra inlet dilution, 0.832 | Tenfold inlet dilution | 0.830 |
| Warm mass at 70 s, H:C fitted + particle oxidation | No extra inlet dilution, 0.855 | Tenfold inlet dilution | 0.852 |

The size spectra restrict how much vapor these fitted particles can take up. The elemental ratios also favor a hydrogen-rich source contribution and help distinguish oxidation within particles from uptake of oxidized vapor. Yet the fits underestimate fresh organic mass and miss both aged size peaks. The aircraft established that more volume survived heating at comparable organic loading. The fitted parcels explain that increase with a shift toward lower volatility. How much low-volatility material formed in flight remains uncertain because the two encounters could have sampled different source mixtures, and finite heating also leaves some larger particles partly evaporated.

A direct test would follow the same oxygenated organic families in gas and particles at matched fresh and aged crossings, with measurements of inlet loading and adjacent elemental backgrounds. An increase in particle products that exceeds the available vapor supply would favor particle conversion. Depletion of a vapor reservoir large enough to explain the particle gain would support condensation. Those measurements would constrain the atmospheric mass transfer that both heaters record only indirectly.

## Reproduce the comparison

The fit scores were replayed at Particula revision `aa63a33466` with Python 3.12. The nonlinear optimizer ran on CPU. For the 64-draw ensemble with H:C withheld, 16 of 208 optimizations used GPU vapor exchange. All 22,504 final parcel conditions used double-precision vapor exchange on an NVIDIA GeForce RTX 5060. The H:C fits and chemistry controls used 223 nonlinear fits and 20,136 final GPU parcel conditions, including the heater-dilution test. The resampling quantifies variability within this fire episode.

The worked comparison redraws the measured and modeled size spectra, the six calibration bands and the composition and heater figure from compact tables. The replay download includes those tables, the fitted settings, the atmospheric and instrument calculations, and instructions for retrieving the flight data. [Worked comparison](compare.py) · [Methods and source-to-result guide](methods.md) · [Study data and replay instructions](../../../../website/public/study-data/williams-flats-smoke/replay.zip) · [FIREX-AQ flight data](https://doi.org/10.5067/ASDC/FIREXAQ_Aerosol_AircraftInSitu_DC8_Data_1)
