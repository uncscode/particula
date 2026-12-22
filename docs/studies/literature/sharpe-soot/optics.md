# How size and refractive index change the optical test

If assigning a little soot makes a particle absorb more light, how precisely must we know the rest of the particle to detect it? Here we change one assumption at a time for [object 7 from Richland](imaging.md). Then we allow size, composition and optical constants to vary together. All cross sections below are calculations for dry particles in air, with medium index one.

This is an application to a measured particle outline. It differs from the [known-core calculation](core.md). We assigned 20% of the carbon edge jump on 73 marked rays to soot, which gives 2.27 fg and 4.04% of the particle volume under one density and volume convention. Neither a positive Soot Index map nor an optical measurement supports treating this assignment as the particle's actual soot mass. We use it to measure the consequences of that choice.

## Soot changes the near-infrared prediction most when the organic host absorbs weakly

We held the volume-equivalent diameter at 390.53 nm and the carbon, oxygen and hydrogen totals at 27.62, 13.33 and 2.32 fg per particle. Transferring 2.27 fg of carbon from the organic material to soot gives a soot volume fraction $f=0.04044$. The corresponding organic density changes from 1.39 to 1.37 g/cm³. Holding the optical constants of the residual organic material fixed isolates the effect of the assignment. The chemistry could change those constants too.

We used $m=n+ik$ and $k(\lambda)=k_{550}(550\,\mathrm{nm}/\lambda)^w$. The local host uses $(n,k_{550},w)=(1.49,0.056,0.49)$ from [Cheng et al.](https://doi.org/10.1038/s41467-024-54506-5). They measured separate, selected 50–200 nm particles by electron energy-loss spectroscopy (EELS). The extrapolation to this larger object is an assumption. A direct trace of their Figure 2 gives $k=0.0503$ at 870 nm versus 0.0447 from the power law. Soot uses $1.95+0.79i$ from the high end of [Bond and Bergstrom's compilation](https://doi.org/10.1080/02786820500421521). We also tested $1.76+0.63i$ as in [Fu et al.](https://doi.org/10.1029/2022JD037169).

Each ratio compares absorption with the assignment to absorption with the same host alone. For an external mixture the inventories apply to the ensemble mean. In the other three rows they apply to each sphere.

| Location of the soot | Local host, 450 nm | Local host, 870 nm | Lower soot index, 870 nm | Nanochar host, 870 nm |
|---|---:|---:|---:|---:|
| Separate particles of the same diameter | 1.06 | 1.27 | 1.26 | 1.07 |
| Dispersed inclusions | 1.28 | 1.55 | 1.47 | 1.16 |
| Central core | 1.28 | 1.69 | 1.55 | 1.19 |
| Outer layer | 1.26 | 1.58 | 1.43 | 1.15 |

The nanochar case uses $(1.60,0.26,1.50)$ from [Corbin et al., Figure 2](https://doi.org/10.1126/sciadv.aei7816) for material heated to 450 °C. We used the figure's fit throughout this comparison. The Methods give a different fit of 0.28 and 1.8. This dark host is an optical stress test. We have no nanochar identification in Richland.

For two positive predictions $a,b$, allow an error of ±10% relative to each. Their intervals can overlap when

$$
\frac{|a-b|}{a+b}\leq0.10,\qquad \frac{9}{11}\leq\frac{a}{b}\leq\frac{11}{9}.
$$

The 10% is a design choice. With the central constants, all four local-host cases separate at 870 nm and none of the nanochar cases do. At 450 nm the external mixture with the local host also fails to separate. We then let $k$ vary independently under the two assignments, widening the range in 0.5% steps. At 870 nm the largest tested ranges that still separated were ±2.5%, ±16%, ±23.5% and ±17.5% in table order. With unknown mixing the weakest of those margins matters.

We repeated the comparison using the shapes of 30 ambient mobility distributions in the [Cheng archive](https://doi.org/10.5281/zenodo.13798865). We treated mobility diameter as sphere diameter, normalized each scan by number and averaged the weights. Every size received the same assigned volume fraction. The four ratios spanned 1.30–1.66 at 870 nm for the local host and 1.09–1.18 for nanochar. These evening scans provide size weights. They do not pair the imaged particles with optical measurements.

## The assumed amount of host material can reverse the result

We also tested the two [archived thickness products](imaging.md) directly on all eight masks in field 093. For each object we applied either product's inferred soot fraction to the same volume from A. Giving each object equal weight in a nominal population of 100 cm⁻³, A gave 1.33–1.54 times B's absorption at 450 nm and 2.05–2.32 times at 870 nm across the four layouts.

Replacing only A's soot volume with B's before calculating the fraction lowered the 870 nm prediction by 8–10%. Replacing only the host volume lowered it by 48–53%. Allowing B to supply its own larger particle diameters reversed the comparison. B then gave 1.64–1.67 times A's absorption at 870 nm. These products change the total mass implied by the image. The fixed elemental budgets above avoid attributing that difference to a classification.

## Changing the depth of the absorber has a smaller effect than changing its identity

The two-dimensional map leaves freedom along the beam. We imposed the elemental inventory on the particle as a whole. We did not assume that the host had a separately measured density or composition in each column. We distributed the fixed total volume over 216 columns in proportion to each positive carbon jump. In each of the 73 marked columns we assigned 20% of that jump to soot. Placing those same volumes in the middle or at the surfaces leaves both material projections unchanged. Compare the dark layers on the left with the calculated absorption on the right.

![In a vertical section the same soot volume occupies the middle, one face or both faces. Moving it to the faces lowers the modeled 870 nm cross section from 0.0407 to 0.0366 square micrometers.](../../../images/sharpe-soot/layers.webp)

*One section through the reconstruction at 8.75 nm cell spacing. Bars give whole-particle cross sections averaged over 14 directions. The surface layers can be as thin as one cell.*

At the middle placement, adding soot raised absorption by 33.7%, 42.7%, 52.5% and 67.3% at 450, 550, 660 and 870 nm. Moving it toward the surfaces reduced absorption by up to 10.0% at 870 nm and 4.0% at 450 nm. The fraction of total loss deposited in soot fell from 44.4% to 36.9% at 870 nm. The increase relative to the host alone is a different quantity because the field in the host also changes.

A second test changed the projected distribution. We concentrated the assigned carbon into the [23-ray patch](imaging.md) and centered it in depth. The projected soot centroid moved from 0.001 to 0.492 maximum projected radii from the silhouette center. Absorption fell by 2.4% at 870 nm. At 17.5 nm spacing this change had the opposite sign. We cannot resolve a reliable effect of that lateral move.

This distinction matters when interpreting other smoke images. [Sharpe, Li et al., Figure 6](https://doi.org/10.1039/D5EA00127G) report a pooled normalized offset of $0.40\pm0.02$ in a separate high-altitude sample. Our example shows why the projection alone leaves both depth and optical material open. It supplies no error bound for those flights. Such a bound would require the joint distribution of inclusion size, position and material within each particle size class.

## Two independent optical calculations check the size and coating conventions

[Particula's sphere calculation](../../../guide/optics/sphere-scattering.md) uses radius and vacuum wavelength in meters. We multiplied the Mie efficiencies by the geometric area. In an external mixture, $f$ is the soot number fraction at the same size. For dispersed spheres we used the Maxwell–Garnett dielectric constant $\epsilon_h(1+2p)/(1-p)$ with $p=f(\epsilon_s-\epsilon_h)/(\epsilon_s+2\epsilon_h)$ and $\epsilon=m^2$. Subscripts $h,s$ denote host and soot. A homogeneous particle with this effective index reproduces the dispersed sphere exactly at any size. At 550 nm the index is $1.5115+0.0815i$. No optical measurement of such ideal spheres can distinguish the two descriptions without a material constraint.

For a core or outer layer our [separate two-layer solver](../../../../studies/sharpe-soot/optics.py) matches electromagnetic fields at both spherical boundaries. We used core-to-total radius ratios of $f^{1/3}$ or $(1-f)^{1/3}$. We checked equal materials and zero or full core against Particula over 15–1,000 nm. Increasing the series cutoff by six terms changed cross sections by less than one part in $10^8$ in the tested cases.

As an external check, we reconstructed the eight rows of [Cheng et al., Supplementary Table S1](https://doi.org/10.1038/s41467-024-54506-5). We integrated a lognormal core population with 200 nm median, geometric standard deviation 1.1 and number concentration 1 cm⁻³ at 550 nm. The two coating indices were 1.33 and $1.55+0.01i$. Using 48 or 80 Gauss–Hermite nodes reproduced **32 of 32** printed values for extinction, single-scattering albedo, asymmetry and percent change at their displayed precision.

Two conventions were necessary. For a listed thickness $h$ in nm, the outer diameter was the sampled core diameter times $1+h/200$. Treating $h$ as a radial addition to the median matched none of the 32 values. With absorption and scattering coefficients $A,S$ and scattering-weighted asymmetry $g$, the forcing expression in Equation S2 is proportional to $F=3.2A-0.04S(1-g)$. The table follows $100(F_{\rm coated}/F_{\rm bare}-1)$. For the first clear coating this gives 31.0%, while the reciprocal in Equation S4 gives 76.4% when expressed as a percent. We use the table as a numerical check only.

For the irregular particle we ran the [ADDA discrete dipole solver](https://github.com/adda-team/adda/releases/tag/v1.4.0) in free space. We subdivided each 35 nm pixel into a square grid, rounded the total voxel counts by largest remainder and shared the heights as evenly as possible. We verified the integer totals of both materials on every ray. The support film and the deposited particle's unknown deformation are absent from this model.

We averaged two transverse polarizations for each incident direction. Our 14-point rule uses six axes with weight $1/15$ each and eight cube diagonals with weight $3/40$ each. Expanding to 26 directions on the 17.5 nm grid changed middle-layer absorption by 0.74% at 450 nm and 0.03% at 870 nm. With radiative-reaction polarizability we integrated $(2\pi/\lambda)\operatorname{Im}(m^2)|E|^2$ over cells for a unit incident field. The code checks the result against the solver's absorption to relative tolerance $2\times10^{-6}$. That agreement checks the accounting. Accuracy needs a separate test. For homogeneous spheres 36 cells across, absorption differed from Mie theory by at most 2.01%.

The finer grids matter for the comparison with darker organic material. We used one intact imaginary-index spectrum, C3_16, described below. The last column divides its absorption by that of the middle-layer soot assignment. Both cross sections are in µm² at 870 nm.

| Cell edge (nm) | With soot | Darker host alone | Ratio |
|---:|---:|---:|---:|
| 17.50 | 0.03850 | 0.03664 | 0.952 |
| 11.67 | 0.04009 | 0.03675 | 0.917 |
| 8.75 | 0.04067 | 0.03679 | 0.905 |
| 7.00 | 0.04095 | 0.03681 | 0.899 |
| 5.83 | 0.04109 | 0.03683 | 0.896 |

The difference exceeds 10% of the soot prediction on the two finest grids. The shaded band in the [worked example](absorption.py) shows a 10% difference relative to the soot prediction. Our two ±10% measurement intervals still overlap because the symmetric criterion above admits ratios down to $9/11$. The 8.75 nm grid is the finest with all four bands. Smaller cells refine the assumed geometry within a 35 nm image pixel. They do not resolve new structure in the particle.

![Adding soot increases calculated absorption at all four wavelengths. A darker organic material alone nearly follows the mixture in absorption but lies well below it in scattering.](../../../images/sharpe-soot/cross-sections.webp)

*Every curve uses the same three-dimensional shape. Each point is a discrete dipole calculation averaged over 14 directions on an 8.75 nm grid. The darker material uses spectrum C3_16 from FIREX-AQ and the campaign's mean real refractive index.*

On the common grid, assigning soot to a middle layer raised absorption by 34% at 450 nm and 67% at 870 nm relative to an all-organic particle with the same local host. The darker alternative scattered 57–63% less than that mixture. We next test how much of that difference comes from choosing the material.

## A darker host can fit absorption alone

First we let the imaginary index vary freely. With $n=1.49$, fitting a homogeneous sphere to the 450 and 870 nm absorption of each layout and interpolating $k$ with a power law reproduced 550 and 660 nm absorption within 3%. The required $k_{550}$ values of 0.064–0.086 exceed the nominal Richland range of $0.056\pm0.003$.

We then tested actual curves from another campaign. [Chakrabarty et al.](https://doi.org/10.1038/s41561-023-01237-9) report a mean $n=1.31\pm0.03$ for dark brown carbon in wildfire smoke. We interpolated 16 whole spectra from [Shetty's archived workbook, version 2](https://doi.org/10.17632/97n9gxp5hz.2). We retained each spectrum's four $k$ values together and assigned the campaign mean $n$. This does not establish the composition or real index of any one particle.

At 390.53 nm diameter, two of the spectra, C3_16 and C5_21, came within 10% of both dispersed and outer-layer absorption at every band. With $n=1.49$ none did so for any layout. For C3_16 the four $k$ values are 0.1173, 0.1102, 0.0964 and 0.0766 in order of increasing wavelength. Reducing the diameter to 150 nm raised the maximum absorption difference from the dispersed case from 8.4% to 35.6%. C5_21 missed the 870 nm test by 11.7% on the irregular reconstruction at 11.67 nm spacing. We kept C3_16 for finer grids. On the 8.75 nm grid it scattered 42.6%, 38.8%, 37.4% and 36.6% as much light as the middle-layer mixture across the four wavelengths. Because we selected the spectrum, the agreement is an example and gives no estimate of prevalence.

## Scattering separates populations only with independent size and material information

Instead of selecting spectra, we let every curve contribute a nonnegative number fraction. Each member retained one diameter, composition and index spectrum across wavelengths. Diameters varied in 1% steps about 390.53 nm. We used real-index offsets of −0.03, 0 and +0.03 on each side. For particles with assigned soot, we crossed the four layouts, two soot indices, $k_{550}$ of 0.053, 0.056 and 0.059 and slopes of −0.01, 0.49 and 0.99. We held the soot fraction at 4.04%. For the competing population we used the 16 organic curves. These extreme mixtures can combine different fires.

We required equal total numbers and overlapping ±10% intervals for all four absorption cross sections. To maximize the competing population's 550 nm scattering divided by the soot population's scattering, we scaled both sets of weights so the latter scattering was one. The constraints are homogeneous, so this is a linear program. We normalized the weights again and checked both feasibility and the dual bound for each successful optimization. The results apply only to these finite grids.

| Constraint on size within ±5% | Largest 550 nm scattering ratio |
|---|---:|
| Same number at every diameter | 0.615 |
| Separate size weights, same mean volume | 0.615 |
| Separate weights, volume estimates each allowed ±10% | 0.792 |
| Separate weights, no volume constraint | 0.897 |

A ratio below $9/11=0.818$ rules out overlapping 550 nm readings. With separate weights and no volume constraint we also found an example with all four scattering intervals overlapping. At matched sizes an overlap required changing the permitted materials. For example, adding local organic spheres without soot to the alternative required at least 28.3% of that population by number. Raising the center of the alternative real-index range from 1.31 to 1.37 at fixed $k$ allowed a 550 nm overlap. All eight channels first overlapped at 1.39 in 0.01 steps. Adding the same test at 150 nm with unchanged composition, weights and relative size errors gave the same crossing.

![The maximum scattering ratio remains below 65 percent for matched size distributions. Separate diameter distributions within 5 percent or an increase in the alternative real index can bring it into the overlap range.](../../../images/sharpe-soot/limits.webp)

*The ratio divides scattering from organic particles alone by scattering from particles with assigned soot. The shaded band allows agreement. Panel B keeps matched size distributions within 5% of 390.5 nm. Each point tests three real indices around the indicated center.*

## A shared path error preserves the contrast at matched sizes

Changing $n$ alone ignores how both parts of the index were retrieved. Both studies approximated the electron path by the projected diameter of a particle. If the beam misses the center, the path can be shorter. In the bulk term of [Chakrabarty et al., Equations 2 and 4](https://repository.library.noaa.gov/view/noaa/58573/noaa_58573_DS1.pdf), the loss function scales inversely with the assumed path and its Kramers–Kronig integral is linear. Holding surface and multiple-scattering corrections fixed gives a sensitivity calculation for a new path divided by the original path, $r$,

$$
m_r=\left[1-\frac{1-m^{-2}}{r}\right]^{-1/2}.
$$

We tested this approximation on a third study before applying it to our comparison. [Mathai et al., Supplementary Figures S7–S8](https://doi.org/10.1021/acs.est.3c03498.s001) show how index estimates change when the analyst changes the path through a tar ball. Panel A compares predictions from the shortest path with the other six digitized pairs. Panel B shows the consequences of a path change in one campaign or both.

![The real and imaginary indices both decrease as assumed path increases. Only unequal changes in the two campaigns raise the maximum scattering ratio above 82 percent.](../../../images/sharpe-soot/path-length.webp)

*Left, points are readings of Figure S8 normalized by their first values. Lines apply the equation above. Right, the shaded band allows 550 nm scattering overlap after matching four absorption bands. The curves show which optical constants were recalculated. Particle sizes stayed matched within a ±5% range.*

At 131.5 nm the digitized index was $1.3422+0.02952i$. Increasing the path to 186 nm gave $1.2093+0.01560i$ in the plot and $1.2080+0.01521i$ by calculation. Across the six comparisons the errors were at most 0.0013 in $n$ and 2.6% in $k$. Even opposing one-pixel vertical shifts kept these below 0.0023 and 3.8%. We followed the decreasing trend in the plotted points and supplementary text. A sentence in the [article manuscript](https://doi.org/10.1021/acs.est.3c03498) describes the opposite trend. Figure S7 contains examples with electron paths appreciably shorter than projected diameters. This separate sample cannot quantify either campaign's errors.

Running the test backwards also worked. Starting at 186 nm and predicting the six shorter paths kept the largest absolute error in $n$ below 0.0025 and the relative error in $k$ below 2.9%. The calculation assumes the absolute loss scale comes from the path length. A retrieval normalized to a separately known static index could suppress this dependence. We could verify the published method, but could not inspect raw low-loss spectra and calibration settings for both campaigns.

On a grid from 0.75 to 1.25 in steps of 0.025, applying the same multiplier to both campaigns never allowed a 550 nm overlap. Changing only the FIREX-AQ path first allowed it at 0.90 and all eight channels at 0.875. Changing only the Richland path first allowed it at 1.125 and all eight channels at 1.15. Those longer paths are stress tests for a deposit of unknown thickness. An off-center beam through a sphere would shorten the path.

We removed the freedom to mix populations and fixed both diameters exactly. A single FIREX-AQ spectrum had to match one internal arrangement at 390.53 and 150 nm, eight channels at each size. We varied the two path multipliers between 0.75 and 1 in 0.025 steps. With central optical constants, the smallest difference between the two multipliers that admitted a match was 0.225. For example, C5_19_b at 0.775 against an outer soot layer at the original Richland path gave a largest symmetric discrepancy of 9.22% over all 16 readings. The wider material grid reduced the smallest difference to 0.125. It allowed the three real indices for each material, the three host loss indices, the three slopes and the two soot indices used in the population test above. These are selected matches, with no independent evidence for either correction.

We transferred the C5_19_b choice at 0.775 to the irregular shape without changing its optical constants again. We compared it with the middle-layer case used throughout the main analysis. At 8.75 nm spacing the four symmetric differences were 3.1%, 5.6%, 4.8% and 3.0% for absorption and 7.1%, 5.4%, 6.8% and 8.4% for scattering. The maximum across all eight channels was 9.3% at 17.5 nm spacing and 8.6% at 11.67 nm. In ordinary ratios the adjusted alternative scattered 86.8%, 89.8%, 87.2% and 84.6% as much as the mixture on the 8.75 nm grid. The two predictions overlap because each has its own error allowance. That overlap is conditional on one selected path change and the optical model. No paired optical observations establish that this alternative occurs in the sampled air.

## Four more wavelengths preserve a narrow match

We fixed the sphere pair above before trying the next four bands. These extra wavelengths sample the same spectra, so they provide a test of interpolation and spectral shape. They are not independent observations. We compared absorption and scattering at both diameters, so each wavelength added four tests. The table gives the largest symmetric difference at each wavelength. The last column replaces the power law with a direct reading of Cheng's Figure 2, including the wavelength dependence of $n$.

| Added wavelength | Power law | Digitized curve |
|---|---:|---:|
| 405 nm | 7.8% | 5.8% |
| 532 nm | 7.4% | 7.0% |
| 781 nm | 7.6% | 7.3% |
| 950 nm | 7.7% | 7.6% |

Counting the 16 earlier readings, all 32 comparisons still allowed overlap. Only **three of 5,808** central pairings passed the full test on the original grid of 11 paths on each side, 16 alternative spectra and three internal layouts. All three used C5_19_b at 0.775 and the Richland host at 1. They differ only in the placement of soot. With these central optical constants and fixed diameters, shortening both paths equally never worked. An extended grid from 0.675 to 1.125 admitted 22 pairings, some with Richland paths longer than the diameter. These counts depend on grid spacing.

At 1064 nm the selected pair separated in absorption by a symmetric 17–18%. None of the central pairings survived. But that wavelength requires extrapolating the local fit beyond the measured range. Even on the original path grid, 342 pairings survived all nine bands when the wider index choices were permitted. Directly measuring the near-infrared indices would make this a stronger test.

## Albedo would separate the selected models at 150 nm diameter

The calculation so far lets errors vary separately at each reading. A common error in particle count cannot raise absorption and lower scattering. Single-scattering albedo, $S/(S+A)$, removes that common factor. An independent calibration of the ratio can therefore add information. Computing it again from the same uncertain cross sections adds none.

At 450 nm the adjusted organic sphere and the outer soot layer give albedos of 0.676 and 0.732 at 390.53 nm diameter. An absolute uncertainty below 0.027 on each would separate this pair. For a soot core the gap narrows to 0.030. At 150 nm diameter the comparison improves. The organic sphere gives 0.419 against 0.488–0.498 for the three arrangements with soot. Even the closest pair has a gap of 0.069.

Whether that difference is useful depends on calibration. [Weber et al.](https://amt.copernicus.org/articles/15/3279/2022/) report uncertainty estimates of 5% for extinction and 8% for scattering in a cavity instrument. Treating those values as separately adjustable bounds would multiply each albedo by factors from $0.92/1.05$ to $1.08/0.95$. For the closest pair the resulting ranges of 0.367–0.476 and 0.428–0.555 overlap. This is a stress test. Common calibration errors could cancel in the ratio.

Size matters too. We allowed the nominal 150 nm diameters to vary separately by ±5% in 0.15 nm steps. For the outer layer the smallest albedo gap fell to 0.021. Requiring the same choices of diameter to satisfy the eight absorption and eight scattering comparisons raised it to 0.061. The larger sphere remained fixed.

## Two uncertain diameters can outweigh the benefit of a ninth wavelength

We then varied both diameters within ±5% in 1% steps. Each pair of optical models had to use the same materials and paths across all sizes and bands. In the matched case the two models shared the diameter at each size. In the separate case each could select its own value. We counted each material and path pairing once, regardless of how many diameters worked.

The table uses the wider material choices, with 940,896 pairings before the optical tests. The first numeric column counts pairs with overlapping ±10% intervals for every absorption and scattering cross section. The other columns also require overlapping albedo intervals at every wavelength and both sizes. The listed albedo tolerances are absolute, per prediction.

| Bands | Diameters | Cross sections alone | Also albedo ±0.02 | Also albedo ±0.03 |
|---:|---|---:|---:|---:|
| 8 | Fixed | 760 | 99 | 435 |
| 8 | Matched | 836 | 110 | 465 |
| 8 | Separate | 8,093 | 998 | 4,111 |
| 9 | Fixed | 342 | 2 | 127 |
| 9 | Matched | 393 | 3 | 143 |
| 9 | Separate | 4,587 | 203 | 1,816 |

At ±0.02 the extra band left only two pairs at fixed sizes. Allowing separate diameters left 203 even with that extra band. With wider material choices and separate diameters, four pairs matched the eight bands of cross sections with the same path multiplier on both materials. None of those four passed the albedo check. These are counts of allowed cases on one grid. The grid carries no information on how often any pairing occurs in smoke. We checked all counts by a second method that compared log cross sections with a maximum distance of $\log(11/9)$ and intersected the passing pairs across sizes.

A useful test would select two narrow size ranges, measure the full distribution reaching each instrument and calibrate the scattering-to-extinction ratio on the same flow. Check the deposited thickness independently in both samples. Even perfect optical agreement cannot establish a flame history. A check for graphitic structure within the mapped regions addresses that separate question.

## A polarization difference for spheres disappears in the reconstructed particle

We also tried collecting scattered light in rings centered at 90° and 135°, each 10° wide. For unpolarized incident light we computed perpendicular minus parallel intensity divided by their sum, integrating before division. We used four Gauss nodes in the cosine of the scattering angle and 16 evenly spaced azimuths for the dipole calculation. The [angular calculation](../../../../studies/sharpe-soot/rings.py) compares a discretized sphere with Particula and checks that the spherical angular integral reproduces total scattering.

At 450 nm and 390.53 nm diameter the adjusted organic sphere and outer soot layer gave 0.887 and 0.790 in the 135° ring. The 0.097 difference exceeds the 0.06 required for nonoverlap at ±0.03 each. Merely varying their shared diameter by up to 5% brought the gap below 0.001. For the irregular particle with a middle layer the two predictions were 0.258 and 0.248 on the 8.75 nm grid. Neither ring separated the two cases at 450 or 870 nm. We changed the outer shape and the internal arrangement together. The calculation cannot assign this change to one of them alone.

The scattering cross section in the 90° ring was more promising. At 450 nm it was 0.00207 µm² for the adjusted organic particle and 0.00270 µm² for the middle layer. That ratio of 0.766 falls outside the overlap range. We noticed it after inspecting polarization. At 11.67 nm resolution the corresponding ratio was 0.758 when the column centers shared a plane and 0.753 when the bases did. But an organic particle with coplanar bases against a soot mixture with centered columns gave 0.814. Moving soot to both surfaces in the latter case raised the ratio to 0.849, inside the overlap range. Either arrangement preserves the projected material amounts for its composition. A side-scattering test therefore needs a check on depth as well as diameter.

[Return to the study](index.md) · [Heating and instrument controls](controls.md) · [Tables and replay](data.md)
