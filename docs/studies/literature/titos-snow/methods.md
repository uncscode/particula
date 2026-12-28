# Reproducing the Arctic aerosol and snow comparison

The calculations separate three questions. Does the green-light estimate retain its sign over snow? Does changing the directions of reflected light matter at fixed spectral albedo? Can measurements distinguish the two surfaces? The [main article](index.md) connects the first two tests. The [observation comparison](observations.md) describes the third.

## Nine March days reproduced the published cooling sign

We used Barrow aerosol measurements from 7, 9, 10, 20, 21, 24, 27, 28 and 30 March 2013. For these dates the archive supplied paired green scattering and hemispheric backscattering enhancements and the dry optical coefficients. We matched the [dry medians](https://doi.org/10.21336/c4dy-yw57) to the [NOAA hourly record](https://gml.noaa.gov/aftp/data/aer/brw/2013/). The midnight label identified the end of the UTC day. Treating that label as the start would pair the wrong aerosol and snow observations.

Following [Titos et al., equations 7–9](https://doi.org/10.5194/acp-21-13031-2021), we multiplied dry scattering and backscattering by their respective [humidogram enhancements](https://doi.org/10.1038/s41597-019-0158-7). At 550 nm let $S$ denote the resulting scattering coefficient and $b$ the fraction scattered into the backward hemisphere. We kept absorption $A$ fixed on humidification and converted its wavelength from 530 to 550 nm using the measured absorption exponent. The two coefficients have the same inverse-length units. The estimated fraction scattered upward is

$$
\beta = 0.0817 + 1.8495 b - 2.9682 b^2.
$$

The sign changes at the physical root of $S\beta(1-a)^2=2aA$, where $a$ is surface albedo. With $r=A/(S\beta)$ this root is

$$
a_* = \frac{1}{1+r+\sqrt{r(r+2)}}.
$$

The nine thresholds at 85% relative humidity spanned 0.688–0.857. The annual Arctic value of 0.65 fell below all nine. For a daily brightness proxy we used the ratio of summed upward to summed downward daylight shortwave flux from [Long’s Barrow record](https://doi.org/10.1594/PANGAEA.881395). The tower measures a broad wavelength range. This proxy explores the consequence of bright snow and cannot supply an observed green albedo.

To reproduce 28 March, take the row dated `2013-03-28` in `figures/daily.csv` from the [analysis archive](#data-and-replay). Scattering and backscattering grow by different factors. Multiplying `BsG0` by `f85dry_G` gives 89.69 Mm⁻¹, while `BbsG0` times `fb85dry_G` gives 5.485 Mm⁻¹. Their ratio, backscattering divided by scattering, gives $b = 0.06115$ and hence $\beta = 0.1837$.

The intermediate `wet_critical` in `extract.py` uses `BaG0` at 530 nm. For the published 550 nm comparison, apply the absorption exponent `expA_bg0` first. This gives $A = 0.2055(550/530)^{-1.2944} = 0.1959$ Mm⁻¹. Substituting in the root above gives $a_* = 0.8572$, just below the tower ratio of 0.8647.

## The two columns shared a spectrum before aerosol removal

For the beam test we searched within one hour of 22:30 UTC for the nearest stable ten-minute interval with complete radiation data. The direct-normal beam had to vary by at most 1% relative to its mean, with within-minute standard deviations at most 7 W m⁻². Direct and global readings had to reach 100 W m⁻² and diffuse light had to contribute less than 40% of global irradiance. Only 21 and 28 March supplied the selected windows. Thin cloud remains possible.

On 28 March, the [nearby balloon sounding](https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por/USM00070026-data.txt.zip) gave mean relative humidity of 81% over liquid water in the lowest kilometre. We applied the fitted scattering enhancements at individual levels up to 85% humidity before averaging with layer thickness. The dry aerosol concentration was uniform with height in the selected layer. Visible scattering and absorption slopes extended the optics across the solar spectrum. We matched a Henyey–Greenstein phase function to the hemispheric backscatter fraction. The near-infrared particle optics remain uncertain.

We fitted the 704.5 W m⁻² direct-normal mean in a subarctic winter atmosphere. The resulting 550 nm aerosol optical depth was about 0.11. [AERONET](https://aeronet.gsfc.nasa.gov/) supplied no coincident quality-assured Barrow optical depth. The first April Level 2 observations were on 26 April, after the tower test. Gas absorption, aerosol and cloud attenuation therefore remain partly confounded.

We matched snow brightness by mixing the station cell’s angular reflection law about 36–37% toward a perfectly white diffuse reflector. For the control we assigned an isotropic surface the aerosol-present ratio of upward to downward surface flux at each wavelength. Removing aerosol changed the illumination in both columns. We held the surface laws fixed through that removal. We calculated net downward shortwave flux at the top of the atmosphere for each state and subtracted the aerosol-free value.

At standard resolution, changing how we estimated incoming light moved the near-zero result across the cooling threshold. The table varies the ratio used to set snow brightness while keeping the same Barrow atmospheric column.

| March 28 calibration | Albedo | Angular effect, 78° / 85° | Isotropic effect, 78° / 85° |
| --- | ---: | ---: | ---: |
| Barrow global | 0.8580 | +0.008 / −0.153 | −0.464 / −0.469 |
| Barrow components | 0.8541 | −0.027 / −0.192 | −0.514 / −0.519 |
| ARM C1 global | 0.8662 | +0.078 / −0.074 | −0.364 / −0.368 |
| ARM C1 components | 0.8121 | −0.423 / −0.632 | −1.072 / −1.082 |

*Effects in W m⁻² at 217 spectral nodes and 12 angular streams per hemisphere. The main ten-minute result uses 4,082 nodes and 16 streams. The 78° and 85° limits apply to rays entering and leaving the reflection calculation. The Sun itself was 68.03° from vertical.*

## Four of nine satellite cells had complete spectra

We extracted the station and adjacent cells on the MODIS sinusoidal grid, tile h12v01, centered on zero-based row 2082 and column 2363. The [MCD43A1 kernels](https://doi.org/10.5067/MODIS/MCD43A1.061), [A2 quality flags](https://doi.org/10.5067/MODIS/MCD43A2.061) and [A3 albedos](https://doi.org/10.5067/MODIS/MCD43A3.061) share a 16-day retrieval window. All four complete cells used magnitude inversions. These rely on an assumed angular shape and sparse observations. We excluded cells missing any of seven bands and averaged the four remaining coefficient sets before brightness calibration.

We used the measured shape of a [Summit, Greenland snow spectrum from 19 May 2011](https://doi.org/10.5194/tc-7-1139-2013) between the seven wavelength anchors. We limited both incident and outgoing zenith angles in the kernels, removed negative reflectance and applied a symmetric normalization to preserve reciprocity and bound reflected energy. The two angle limits probe uncertainty in that treatment. They leave the illumination angle in the atmospheric calculation unchanged.

The spatial mismatch matters. An ideal downward-looking cosine sensor at 2 m over uniformly bright, level snow receives 90% of its light from within 6 m. The MODIS grid spacing is 463 m, and the station cell includes shoreline. Barrow and C1 fall in the same cell based on the reported coordinates. Differences between towers can reflect sensor behavior as well as changes in snow.

For the angle sweep, we held the March 28 atmosphere fixed and changed the solar cosine. The isotropic control kept its 68.03° spectrum. We also reset that control to the angular spectrum at every new angle. At 75°, the shift toward warming was 1.46–1.53 W m⁻² against the fixed control and 1.22–1.31 W m⁻² against the updated one. At 82° the two angular calculations themselves ranged from −0.29 to +0.56 W m⁻². Near the horizon the plane-parallel assumption adds uncertainty.

The nine daily simulations used a separate common loading equivalent to a 550 nm optical depth of 0.05 at uniform 85% humidity. Each day’s sounding was held fixed. We matched the isotropic spectrum at 22:30 UTC, used the 78° limit and averaged 48 half-hour midpoints, counting nighttime solar flux as zero. These are controlled scenarios, not estimates of measured daily forcing.

## Data and replay

The [analysis archive](../../../../website/public/study-data/titos-snow/analysis.zip) contains six compact tables, the digitized 19 May Summit snow spectrum and the scripts for retrieving observations and rerunning the calculations. To redraw all three figures offline, use the complete ZIP in the [article’s study resources](index.md). Extract it and keep `example.py` beside `analysis.zip`. With NumPy, pandas and Matplotlib installed, run

```sh
python example.py --output plots
```

For the full calculation, unpack `analysis.zip` in a separate directory and follow its README. The replay downloads the station records and NASA granules, rebuilds the model inputs, runs the radiation calculations and checks the six tables. It needs a NASA Earthdata account and libRadtran 2.0.6. Please follow the [BSRN data conditions](https://bsrn.awi.de/data/conditions-of-data-release/) when obtaining the station files.

We used Particula 0.4.1 source at revision 52cdcb26b9 with Python 3.12, SciPy, Warp 1.11.1 and a host NVIDIA GeForce RTX 5060 on cuda:0. The study-specific surface adapter supplies the azimuth-averaged reflection matrix to the native shortwave solver. The original beam comparison ran at fddb9f7fd7. Its reported values reproduced on the later revision.

Increasing the standard calculation from 12 to 16 streams per hemisphere changed the matched forcing difference by at most 0.0161 W m⁻² across 80 checks. This is small relative to the 0.31–0.48 W m⁻² shift in the station cell and comparable with the smallest shift in a neighboring cell. The sign of that small neighbor effect merits little weight.

Analysis by Kyle Gorkowski. [Return to the article](index.md) · [Aircraft, satellite and tower checks](observations.md)
