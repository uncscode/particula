# When does the speed of ascent change the droplet gain?

The timing of ascent can put the same [ragweed population](index.md) on either side of a 5% increase in droplets. But the assumed supply and background air usually mattered more. With 46,000 fragments per ruptured grain, even the largest simulated increase was only 2.25%. At 170,000 fragments, only the clean background crossed 5%.

## Vary the timing at fixed height and duration

We supplied 100 grain equivalents/m³ and counted droplets at least 2 µm in wet radius after 100 m of ascent. Each case had a control with the same motion and background but no fragments. We used mean speeds of 0.2, 0.4, 0.6, 1 and 2 m/s. We divided the time into thirds and multiplied the mean speed by the factors below. Each triplet has the same mean. The air kept its particles, water and temperature history through every change in speed.

At a mean of 0.4 m/s, each third lasts about 83.3 s. The pause case rises at 0.6 m/s to 50 m, stays there for 83.3 s and then climbs to 100 m. The descent case reaches 66.7 m, drops to 33.3 m and climbs back through 66.7 m on the way to 100 m. Both parcels spend time near 50 m, but only the second passes through that height three times. Pair each with a fragment-free control that follows its entire path.

In clean air, bringing the fast stage forward increased the droplet gain for A by nearly 5/cm³. Adding a brief descent to that early burst barely changed the final result. The table uses the CUDA sweep at 0.4 m/s and 170,000 fragments per grain.

| Motion | Speed factors | A gain (cm⁻³) | B gain (cm⁻³) |
|---|---|---:|---:|
| Steady | 1, 1, 1 | 3.20 | 6.96 |
| Fastest early | 2, 0.5, 0.5 | 7.55 | 8.61 |
| Fastest late | 0.5, 0.5, 2 | 2.86 | 5.35 |
| Pause | 1.5, 0, 1.5 | 5.40 | 8.04 |
| Descent | 2, −1, 2 | 7.55 | 8.61 |

*In the [refined Particula runs](index.md#the-same-mean-speed-gave-three-answers), the late gains were 2.58 and 5.22/cm³. The change in A is the largest discrepancy among the six paired checks of steady, early and late motion.*

Each CUDA case also let fragments grow under the temperature and humidity history of the unsupplied parcel. Under that prescribed history, B added 8.72 droplets/cm³ during steady ascent. Sharing water reduced its contribution to 8.53/cm³ and displaced 1.56 background droplets/cm³. Counting all the fragments that grow in isolation would overstate the gain.

## A larger background limits the relative change

The clean parcel starts with 200 particles/cm³. For comparison we constructed three continental backgrounds from [Perkins et al. (2022), Fig. 3](https://acp.copernicus.org/articles/22/6197/2022/). We call the red, blue and black curves C1, C2 and C3. We also used the autumn distribution (SON) from [Marinescu et al. (2019), Table 1](https://acp.copernicus.org/articles/19/11985/2019/) with an assumed κ of 0.14. Both records describe the Southern Great Plains. Neither sampled the chamber release.

The table shows how many of 50 runs in each cell reached 5%. The percentages in parentheses give the largest increase in that cell. Each cell combines two populations, five speeds and five histories.

| Background | 46,000 per grain | 170,000 per grain | 480,000 per grain |
|---|---:|---:|---:|
| Clean | 0 (2.25%) | 38 (8.30%) | 49 (23.36%) |
| C1 | 0 (0.95%) | 0 (1.89%) | 7 (5.36%) |
| C2 | 0 (0.18%) | 0 (0.68%) | 0 (1.93%) |
| C3 | 0 (0.31%) | 0 (1.18%) | 0 (3.28%) |
| Autumn | 0 (0.28%) | 0 (1.07%) | 0 (2.97%) |

*The endpoints come from [Table S5](https://ndownloader.figshare.com/files/40340702). Changing the count per grain changes the division of dry volume between the microscopy sizes and fine modes. All runs preserve one grain volume per equivalent.*

Holding everything except motion history fixed gave 150 groups of five runs. Eight groups spanned the 5% line. Five still spanned it when we required results below 4.75% and above 5.25%. That margin is a sensitivity test. These counts describe a designed grid, so they cannot tell us how often clouds cross the line.

## A narrow band of fragment sizes makes the answer sensitive to speed

We tested a different population to understand an abrupt change in C1. All fragments now have κ = 0.16. The extra particles start at exactly 100 nm or follow a lognormal distribution rescaled to keep their mean cubed diameter fixed. We retained the microscopy sizes and the same central supply. We tested 35 mean speeds from 0.300 to 0.470 m/s at 0.005 m/s spacing during steady ascent and during an ascent with a pause.

In the central background, all the 100 nm particles pass the radius threshold together. Spreading their sizes makes the rise more gradual. We also changed how we estimated the background. For the central estimate we inverted the CCN spectrum with the size-dependent κ from the same figure. In the second estimate we used the measured size distribution below 220 nm and kept the same tail. The two estimates share observations and are alternative readings of the same air.

![During a pause, identical 100 nm particles give a sharp rise in droplet gain around 0.39 m/s. A wider size distribution smooths it. Using the size panel to estimate the background shifts the rise toward lower speeds.](../../../images/ragweed-ccn/velocity.webp)

*Left, the legend gives the geometric standard deviation for each ascent. Right, two estimates of the C1 background during a pause. Lines connect the sampled speeds in the 7,200-step sweep. The dashed horizontal line marks 5% and the vertical line marks 0.4 m/s.*

None of the 840 steady runs reached 5%. Among the 840 runs with a pause, 65 did. All 65 had a geometric standard deviation at or below 1.010. The speed intervals below describe the sampled grid before refinement.

| Background | Largest steady gain | Speeds reaching 5% with a pause, GSD 1.000 | GSD 1.005 | GSD 1.010 |
|---|---:|---:|---:|---:|
| C1 from CCN | 1.40% | 0.395–0.425 | 0.405–0.425 | None |
| C1 from size panel | 1.48% | 0.385–0.440 | 0.395–0.440 | 0.410–0.440 |
| CCN with κ = 0.07 | 1.40% | 0.395–0.425 | 0.405–0.425 | None |
| CCN with κ = 0.28 | 1.40% | 0.395–0.425 | 0.405–0.425 | None |

*Speeds in m/s. Each background uses six geometric standard deviations (GSD), including 1.030, 1.080 and 1.250. The largest steady gain is the maximum across all widths and speeds in that row.*

The pause case at 0.4 m/s illustrates how a small change in size spread can shift the result. With all the extra particles at 100 nm, the refined Particula run gave 16.66 more droplets/cm³. Introducing a geometric standard deviation of only 1.005 lowered the gain to 15.54/cm³. The control had 321.09 droplets/cm³, so this change put the gain below 5%.

| Geometric standard deviation | CUDA, 7,200 steps | CUDA, 28,800 steps | Refined Particula |
|---|---:|---:|---:|
| 1.000 | 5.20% | 5.19% | 5.19% |
| 1.005 | 4.70% | 4.81% | 4.84% |
| 1.010 | 3.83% | 3.95% | 3.99% |
| 1.250 | 1.70% | 1.71% | 1.71% |

*All three calculations use the same central C1 background reconstruction and 384 fine quantiles. Each column compares the supplied parcel with its own control.*

Changing the background can reverse the answer near the line. At 0.4 m/s and a geometric standard deviation of 1.005, using the size panel raised the CUDA gain from 4.70% to 5.28%. Inverting the same CCN panel with constant κ values of 0.07 and 0.28 gave 4.67% and 4.71%. In those tests changing κ also changes the inferred background sizes.

## A speed step of 0.005 m/s can change the answer

For a single size, the onset shifted by one sampled speed when we shortened the time step. At 0.390 m/s the coarse calculation missed almost the entire response. Once the 100 nm particles passed the counting radius, the control count continued to grow with speed. The same added number then represented a smaller percentage.

| Mean speed (m/s) | CUDA, 7,200 steps | CUDA, 28,800 steps | Refined Particula |
|---|---:|---:|---:|
| 0.385 | −0.01% | −0.01% | −0.01% |
| 0.390 | −0.01% | 5.27% | 5.27% |
| 0.395 | 5.24% | 5.23% | 5.23% |
| 0.420 | 5.05% | 5.04% | 5.04% |
| 0.425 | 5.01% | 5.00% | 4.99% |

*The C1 pause case uses one fine diameter of 100 nm. At 0.425 m/s the shorter CUDA step gives 4.998% before rounding. Tiny negative changes are within the numerical sensitivity of the background count.*

The upper crossing also depends on size resolution. At 0.425 m/s the native grid concentrated near the 0.4 m/s cutoff gave 5.09%. Moving the refinement to cover the smaller cutoff diameters at higher speeds gave 4.99%. We therefore report a band of speeds where a large gain is possible. A universal cutoff at either end would imply more precision than these calculations support.

## How well do the numerical tests agree?

The CUDA solver advances pressure, temperature, vapor and squared wet radius using 7,200 steps. It shares the water budget across each parcel and solves growth implicitly. It follows additional particles with zero weight near the wet-radius threshold to estimate how much of a background bin to count. It counts the supplied fragments directly. We used 384 background bins, 147 microscopy sizes and either 193 diameters per fine material or 384 fine quantiles.

We repeated the ten clean cases in the first table and the four C1 cases above with steps four times shorter. In clean air the largest change was below 0.003 percentage points. The C1 change reached 0.12 points. The independent Particula calculation refines the background grid near the cutoff and uses adaptive time steps. Differences in size resolution and how we count a partly activated bin remain even after shortening the CUDA time step. Use the comparisons as tests of sensitivity, especially near 5%.

[Download the curves and rerun the sweeps](data.md) or return to the [chamber and cloud comparison](index.md).
