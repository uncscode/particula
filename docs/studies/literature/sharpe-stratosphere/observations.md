# What the six DCOTSS samples contain

[Sharpe, Li et al.](https://doi.org/10.1039/D5EA00127G) found elemental carbon (EC) in 135 of 2,865 particles imaged by scanning transmission X-ray microscopy (STXM). We recover a strong size dependence in their Figure 3A. The most defensible comparison is between size ranges within each collected sample. Different flight targets and uncertainties in collection and sizing make comparison between air masses harder.

## Which particles carried EC?

[NASA’s ER-2](https://espo.nasa.gov/sites/default/files/pages/Homeyer-Overview-and-Data_DCOTSS_ODW2022_Presentation.pdf#page=2) sampled over North America in June and July 2022. Each research flight (RF) supplied one integrated collection. Table 1 of the article classifies 91–100% of particles sampled during those intervals as stratospheric. Even the flights targeting convection included background stratospheric air. The maps label regions as EC above a graphite-normalized response of 0.35. A diffuse soot domain could fall below that threshold. A [comparison with reference spectra](audit.md) tests the opposite error as well.

| Flight | Target | EC carriers / imaged | Reconstructed carriers | 100–316 nm | 316–866 nm |
| --- | --- | ---: | ---: | ---: | ---: |
| RF15 | Survey | 6 / 421 | 5.73 | 0.34% | 4.23% |
| RF17 | Convection | 45 / 972 | 42.79 | 2.89% | 16.92% |
| RF18 | Survey | 8 / 247 | 8.01 | 0.56% | 17.64% |
| RF19 | Convection | 48 / 608 | 50.19 | 4.18% | 35.57% |
| RF21 | Survey | 5 / 228 | 4.82 | 1.38% | 4.14% |
| RF23 | Convection | 23 / 389 | 22.90 | 1.54% | 37.15% |

*Counts come from [Table S1](https://www.rsc.org/suppdata/d5/ea/d5ea00127g/d5ea00127g1.pdf). The last three columns use the size and composition bars in [Figure 3A](https://www.osti.gov/servlets/purl/3017296). Percentages are the numbers carrying EC divided by all imaged particles in that size range, estimated within each flight.*

Convection-targeted collections had the higher EC fraction under either weighting. Pooling the imaged particles gives 116 carriers in 1,969 particles (5.89%) for those flights and 19 in 896 (2.12%) for surveys. RF17 alone contributes nearly half the particles in the first group.

To compare flights, divide the EC count by the imaged count in each row first, then average the three fractions for each target. This gives RF17 the same weight as RF23 and yields 6.15% for convection and 2.29% for surveys. Two of 20 possible allocations of three flights per group give at least this large an absolute difference. The flights were deliberately targeted, so this is a descriptive comparison. Counting thousands of particles as independent encounters with convection would overstate the evidence. Soot alone cannot identify a fire or establish the age of smoke. The [wider DCOTSS composition study](https://doi.org/10.1038/s41561-025-01821-1) shares samples with this one.

### Reading a size bar

We placed boundaries at $10^{j/16}$ µm and used geometric midpoints. For a bar of height $h_j$ in pixels, the estimated number is $N h_j/\sum h_j$, with $N$ from S1. We multiplied by the fraction of the corresponding composition inset occupied by organic particles containing EC, with or without inorganic material. This gives fractional counts. We used one pixel for occupied bars obscured at the axis and zero for empty bins. The six panels recover 134.44 carriers before correcting to the six known totals. Using the separately drawn pooled Figure 3C instead gives 125.20. Small EC stripes are difficult to resolve.

The size split at 316 nm was fixed after examining four individual panels and the pooled data. For RF21 and RF23 we required a positive difference and total counts within two particles or 20% of S1, whichever was larger. Both passed. Changing visible heights and EC boundaries by one pixel and obscured heights to zero or three pixels preserves the sign in all six. Across those four perturbations the large fraction on RF23 ranges from 35.9% to 38.5%. Shifting the split by one size bin in either direction also preserves all six signs. These are reading checks. A few particles can still dominate the larger bins.

## What happened below 100 nm?

The caption shades particles below 100 nm because shattering on impact can create debris. We excluded these bins from the size comparison and optical calculation. To scale the bars, however, we needed to know whether the published totals included them.

We fitted nonnegative integer counts in four classes per occupied bar, with one unknown counts-per-pixel factor per flight. Heights and cumulative class boundaries could move three pixels. Every occupied bar had at least one particle. We assigned zero EC to bars with no visible EC color. We required each class total to match S1. Including the shaded bars admits solutions for all six flights, with **316–446 particles** in those bars across the six collections. Applying S1 only to the unshaded bars fails in five flights even with fractional counts. At four pixels it fails in four.

Figure 4A provides a second rendering of these samples. Its organic volume fraction (OVF) histograms agree more closely with Table S2 for all six flights when the shaded bins enter the denominator. Requiring the two figures to share whole counts per size and reproduce rounded S2 percentages gives solutions for four flights with four pixels of OVF boundary tolerance and for all six with eight. The particle-weighted mean of the rounded flight OVFs is 0.376, close to the reported 0.37.

The published all-particle carrier fraction is 4.71%. If S1 includes the shaded bars **and** all 135 carriers survive the cut, the integer reconstruction gives 5.30–5.58% above it. An unresolved EC stripe in the shaded region would invalidate that assumption. The optical comparison conditions on the reconstructed distribution above the cut. Individual classifications and the precise processing order remain unknown.

## The optical counter sees more small particles

The Mini-MOUDI impactor operated at 2 L/min on a stage reported as nominally 1.8–3.2 µm aerodynamic diameter. Collection opened at 100–160 hPa. A nominal inertial cut cannot be applied directly to a dry microscopy size. The flow convention, pressure-dependent slip, inlet losses, particle density, shattering and recovery on the substrate all matter. The grids and windows were stored dry.

The paper normalized the imaged distributions to the DCOTSS Portable Optical Particle Spectrometer (DPOPS) near 0.3 µm. We compared **ratios within instruments** over the common readable bins in [Figure 1](index.md#larger-particles-more-often-carry-an-ec-label). DPOPS gave 1.17–3.19 times the microscopy ratio of small to large particles. A one-bin shift between instruments, retaining only their overlap, leaves all ratios above one.

Gray axis lettering contaminated the initial trace. Masking it after visual inspection makes this check exploratory. With six samples, a rank correlation of −0.79 between opening pressure and the ratio discrepancy cannot isolate a collection law.

Collection within a bin also matters. Suppose the airborne EC odds were equal in both size groups. The ratio of the large and small sample odds would then measure how much more strongly collection favors EC over other particles in the large group. Under the [conservative count ranges](audit.md#budget-before-the-original-counts-are-known), this relative enrichment would need to reach at least 2.51 on RF21 and at least 3.38 on every other flight. DPOPS counts particles without assigning this chemical label, so it cannot exclude that explanation. A separate [test of detection area](selection.md) asks whether the image itself could generate the size pattern.

Organic mass fraction also depends on how it was measured. The rank correlation of the fractions from Table S4 with those from the online PALMS-NG mass spectrometer in Table 1 is −0.029 across six flights. The paper gives 0.59 in the discussion and 0.57 in the table for RF23. Either gives the same ranks. The instruments differ in size response, composition proxies and sampling. This comparison cannot identify a storage effect. We used the published overlap summaries. The [NASA DCOTSS archive](https://doi.org/10.5067/ASDC/DCOTSS-Aircraft-Data_1) files inspected requested investigator contact before use, so no flight time series entered this analysis.

## How should the flight compositions be weighted?

Table S4 reports an average mass fraction per flight. Supplementary Note 4 describes both individual fractions and a total mass calculation. The distinction matters when large particles carry different compositions. The all-flight row reports 0.5% EC, while the article describes roughly 1%. We did not treat either as a precise bulk measurement.

The plotted data give two reasons to test a particle average. In Figure S7 the green organic area across the particle columns agrees with the S4 organic fraction to within one percentage point on each flight. Conversely, on RF19 the S4 composition of 27.1% organic, 1.0% EC and 71.9% inorganic would give bulk diversity $D_\gamma=\exp(-\sum_i f_i\ln f_i)=1.891$ if these were bulk fractions $f_i$. The point read from Figure 7 is about 1.658. Holding its within-particle diversity $D_\alpha=1.413$ fixed gives a mixing index $(D_\alpha-1)/(D_\gamma-1)$ of 0.464 from S4 versus 0.628 from the plotted point. Pixel rounding alone cannot explain that difference. The figures do not identify every step of the calculation.

Our main calculation treats each S4 row as a mean of individual mass fractions. With noncarriers set to zero, the number-weighted mean EC fraction among carriers would be 0.149 from the six rounded rows. We also tested a bulk reading and omitted S4 altogether. [How these choices affect absorption](optics.md)

## What can a projected position establish?

In Figure 6 the displacement of the optical-density-weighted EC centroid from the particle center is divided by the maximum distance from that center to the edge. Several EC domains may contribute to one centroid. We counted 9, 14, 17, 29, 21, 25, 12, 8, 1 and 0 marks in successive tenths. This gives 136 marks, one more than S1. We normalized each source separately. The midpoint mean is 0.403, close to the authors’ 0.40 ± 0.02. Deleting one mark gives 0.400–0.406.

For a model core-to-host radius ratio $q$, the largest normalized displacement is $L=1-q$. At projected offset $s$ between zero and $L$, the cumulative fraction is

$$
F(s\mid q)=1-[1-(s/L)^2]^a .
$$

A center uniform in accessible volume gives $a=3/2$ by integrating the sphere along the viewing axis. A center on the outermost sphere gives $a=1/2$ by uniform viewing cosine. Above $L$ the fraction is one. The mean offsets are $3\pi L/16$ and $\pi L/4$. Their second moments are $2L^2/5$ and $2L^2/3$. The simple model equates the measured maximum radius with a spherical host radius. It omits flattening and fragmented inclusions.

For each placement rule we minimized the largest absolute cumulative discrepancy at the nine interior edges, varying core sizes over the [optical grid](optics.md) with zero extra clearance. Under the particle-average reading of S4, volume and rim give 0.087 and 0.020. Under the bulk reading they give 0.013 and 0.074. Both pairs fit inside 0.116, the 95% Dvoretzky–Kiefer–Wolfowitz scale $\sqrt{\log(40)/(2\times136)}$ for independent observations. That scale leaves systematic errors and flight clustering unaccounted for.

Even a moment test is sensitive to binning. Under uniform volume, treating the midpoints as population values gives $E[q]=0.316$ and $E[q^2]=0.129$. Expanding $E[(1-q)(q-z)^2]\ge0$ at $z=E[q-q^2]/E[1-q]$ bounds $E[q^3]$ above by 0.0784. With EC and matrix densities of 1.8 and 1.65 g/cm³, the mean individual EC mass fraction cannot exceed $(1.8/1.65)E[q^3]$, or 0.0855. Allowing each offset to move within its bin weakens this bound to 0.175. The wider bound includes the 0.149 mean EC fraction among carriers even before accounting for sampling error.

[Return to the study](index.md) · [Test known positions](experiment.md) · [Find the source tables](data.md)
