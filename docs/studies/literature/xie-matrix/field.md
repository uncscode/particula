# Why smoke transects leave the partitioning uncertain

Would the thermal contrast survive in real smoke? We reconstructed a published aircraft observation and then checked other plume crossings. One descent agrees with the liquid reference for levoglucosan. In the crossings, a shift in instrument timing can reverse the model ranking. No aircraft sample has a matched measurement by Xie's heated-deposit method.

## Five temperature bins reproduce the Sheridan decline

[Pagonis et al. (2023), Figure 3B](https://par.nsf.gov/servlets/purl/10484209) show smoke sampled at different altitudes during FIREX-AQ. We used the [NASA one-second DC-8 merge](https://doi.org/10.5067/ASDC/FIREXAQ_Merge_Data_2) for the flight starting August 15, 2019. The descent ran from 01:40 to 01:46 UTC on August 16. The [aerosol instrument file](https://doi.org/10.5067/ASDC/FIREXAQ_Aerosol_AircraftInSitu_DC8_Data_1) and merge agree on all 756 coincident valid readings in the extracted C₆H₁₀O₅ series. The instrument reports particulate anhydrosugars. We use that signal as a levoglucosan proxy.

We interpolated backgrounds from the 60 seconds before and after the entire interval of fire ID 13. For each 4 K bin we divided summed excess particle tracer by summed excess carbon monoxide (CO). We required valid organic aerosol, tracer and positive excess CO, retaining 297 of 298 eligible seconds. Both tracer and CO use standard air volumes. For partitioning, total organic aerosol uses ambient volume. We multiplied the reported mass by $(p/1013)(273/T)$ with pressure in hPa and temperature in kelvin.

| Bin center (K) | Valid seconds | Organic aerosol (µg/m³) | Tracer per CO (mg/g) | Read from Figure 3B (mg/g) |
|---:|---:|---:|---:|---:|
| 285 | 59 | 50.2 | 30.88 | 30.81 |
| 289 | 59 | 42.0 | 29.36 | 29.40 |
| 293 | 61 | 34.4 | 26.89 | 26.98 |
| 297 | 60 | 34.4 | 22.25 | 22.55 |
| 301 | 58 | 36.1 | 21.13 | 21.14 |

To recover the 301 K row, open [`sheridan_bins.csv`](replay.md) and divide `signal_excess_ug_sm3` by `co_excess_ug_sm3`. Both means cover the same 58 seconds, so their ratio equals the ratio of sums. The standard volumes cancel. Multiplying 5.51176 / 260.81271 by 1,000 converts the result from g/g to **21.13 mg/g**. The ambient organic aerosol concentration of 36.1 µg/m³ enters the partition calculation below.

Dividing the warm ratio by the cold ratio gives 21.13 / 30.88 ≈ 0.684, a **31.6% decline in particle tracer per CO**. To interpret that decline as evaporation would require knowing that the total gas and particle tracer per CO stayed constant along the flight path. The aircraft could have crossed smoke of different composition.

![The Sheridan tracer signal falls near the liquid prediction. For separate warm crossings, spreading the modeled response over neighboring seconds changes which model has the smallest error.](../../../images/xie-matrix/flight.webp)

*Left, aircraft measurements and equilibrium calculations anchored to the cold bin. Scaled W11 applies the smallest downward shift from the pure heated standard among the 13 samples. Right, prediction error on 52 warm crossings with valid neighboring seconds. The two adjacent seconds share the indicated weight equally.*

## Both the liquid reference and a fitted diffusion model match the decline

We model the effective saturation concentration ($C^*$, in µg/m³) at temperature $T$ as $K(T)$ for a fully accessible host. We use the measured organic aerosol concentration $M$ as the dry absorbing mass per volume of air. At fixed $M$, a lower $K(T)$ raises the equilibrium particle fraction $f=M/(M+K(T))$.

For each bin we multiplied the cold observation by $f/f_{\rm cold}$. We assumed conserved total tracer per CO and used the temperature dependence from the [thermal reconstruction](measurement.md). With $K_{298}=13$ µg/m³ and $H=101$ kJ/mol, the predicted warm-to-cold ratio is 0.683. Holding that enthalpy fixed, 29 changes to backgrounds, timing, bin edges, averaging and omitted intervals give inferred $K_{298}$ values of about 12.5–16.2 µg/m³. This range describes analysis choices.

Alternatively, preserve each mixture's difference from the pure heated reference and multiply the liquid value by $10^{\log_{10} C^*_{\rm mix}-4.07}$. All 13 mixtures then predict ratios of at least 0.984. Using the full spread of pure repeats, liquid values of 11–15, a ±38% organic mass scale change and enthalpies from 62 to 125 kJ/mol still gives ratios of at least 0.907. This rules out an explanation of the whole decline by that particular partitioning rule **if** source composition and relative instrument response are constant. Using the thermal values directly, or dividing the relative values by the signal fraction as a hypothetical dilution correction, changes which samples agree. All three transfer conventions are assumptions we introduced. None of the heated deposits came from this flight.

Several observations weaken the equilibrium interpretation.

* On seconds shared with all controls the warm-to-cold ratios per CO are 0.684 for the tracer, 0.961 for black carbon, 0.851 for acetonitrile and 1.002 for ethane. Dividing by acetonitrile instead of CO gives 0.804 for the tracer. The fire, atmospheric history and instruments can all affect these ratios.
* Pagonis and colleagues also report a thermodenuder estimate below 1 µg/m³ for levoglucosan. Their [supplement](https://doi.org/10.1021/acs.est.3c05017.s001) discusses the limitations of the trajectory reconstruction. The temperature bins differ in humidity, altitude, sample time and smoke age.
* In a synthetic one-hour passage through the five measured states, the liquid scenario gives 0.685. A higher reference of 63.1 µg/m³ inspired by [spruce-smoke measurements](https://doi.org/10.1021/acs.estlett.4c00608) also gives 0.684 if we fit a bulk diffusivity of $7.14\times10^{-20}$ m²/s. That fit uses the endpoint itself. Neither transit time nor diffusivity was measured for this trajectory.

The aerosol instrument file reports 47% accuracy at two standard deviations. A uniform multiplicative calibration factor cancels in the ratio. Changes in response with loading or composition do not. The [instrument study](https://doi.org/10.5194/amt-14-1545-2021) reports matrix effects of order 14–28%. We cannot assign them a particular sign in this pass.

## Timing changes the model ranking on five warm flights

We selected August 21, 29, 30, 31 and September 3 for warm smoke and instrument coverage. Before viewing the tracer values we fixed a screen using CO, temperature, smoke flags and organic aerosol. The objective was to predict the dilute part of each crossing from the concentrated part.

We required a continuous flagged crossing, at least 12 valid seconds with excess CO of at least 50 ppbv, and at least 15 background seconds on each side. We compared the lowest and highest thirds by excess CO. Their means had to differ by at least a factor of two in excess CO and 1.5 in organic aerosol. Both mean temperatures had to reach 293 K and agree within 2 K. Background drift could be at most one quarter of the dilute excess. Each third needed tracer measurements for at least half its assigned seconds and at least three seconds. There was no positive tracer cutoff.

Of 65 candidate crossings, 53 from 28 fire IDs passed the tracer coverage rule. We predicted the dilute tracer-to-CO signal by multiplying the concentrated value by the ratio of CO-weighted mean particle fractions. We averaged absolute errors within fire ID, then equally over IDs. The median observed dilute-to-concentrated ratio was 1.11. The liquid prediction had a median of 0.75. The liquid and spruce references are 13 and 63.1 µg/m³ at 298 K.

| Prediction | Mean absolute error (mg/g) |
|---|---:|
| Scaled W11 | 17.31 |
| Constant tracer per CO | 17.37 |
| Liquid reference | 19.20 |
| Spruce reference | 25.11 |

For the liquid-minus-W11 error the 95% percentile interval from 10,000 fire-ID resamples runs from −0.98 to +4.58 mg/g. The interval describes variation across sampled fires. It excludes systematic instrument errors. On the same scoring rule the control tracers also favor nearly constant ratios. The observed median ratios are 1.29 for black carbon (44 crossings), 1.07 for acetonitrile (57) and 1.38 for ethane (57). Each control has its own coverage mask. Source variation and timing can overwhelm the contrast we hoped to measure.

In a follow-up check we spread the predicted concentration across the adjacent seconds, using the same valid seconds at every weight. A total weight of 0.27 on the neighbors moves the liquid error below the scaled W11 error. Separately, we estimated three nonnegative response weights from plume edges while leaving the tested fire ID out. Re-selecting the crossings gives a tracer median of 0.923 and now favors the liquid rule. Black carbon still gives 1.092, outside our diagnostic range of 0.93–1.07. Real gradients can bias those fitted weights. Our preselected rule required the ranking to withstand timing changes and control comparisons. It fails both checks. The fitted response weights are an exploratory diagnostic.

## An independent phase measurement is preferable

[Liang et al. (2023), Table 1 and Figure S12](https://doi.org/10.5194/acp-23-12441-2023) provide an urban comparison with both phases sampled. We read a median particle fraction near 0.86 in the lowest biomass-burning category. Three category medians exceed one. Differences in sample coverage, calibration and aerosol water complicate comparisons to a dry equilibrium fraction. The data support measuring both phases and reporting recovery. They cannot validate a dry transfer rule for either quartz filter.

[Read the chamber proposal](experiment.md) · [Reproduce the flight screens](replay.md)
