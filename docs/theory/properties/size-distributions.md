---
theorySection: true
theorySymbols:
  D: diameter@theory-3.1.1-p2
  r: radius@theory-3.1.1-p5
  a: lower-edge@theory-3.1.1-p1
  b: upper-edge@theory-3.1.1-p1
  N: number-concentration@theory-3.1-p2
  i: bin-index@theory-3.1-p2
  n: number-spectrum@theory-3.1.1-p1
  u: natural-log-size@theory-3.1.2-p1
  x: decade-size@theory-3.1.2-p1
  q: size-coordinate@theory-3.1.3-p2
description: See why a peak can move without particle growth and recover the same number concentration from linear and logarithmic size distributions.
---

# 3.1 Size distributions and coordinate transformations

<a id="theory-3.1"></a>
<a id="theory-3.1-fig1"></a>
![For the same sample, density per nanometre peaks at 10 nm and density per decade peaks at 50 nm. Both curves mark the same 20–80 nm interval.](../../images/size-measure/toc.svg)

<a id="theory-3.1-p1"></a>
How can a peak move from 10 to 50 nm without a single particle growing? Both curves describe the same synthetic air sample. The first shows concentration per nanometre of diameter. The second shows concentration per decade, a tenfold increase in diameter. Equal steps along the second curve’s horizontal axis span more nanometres at larger sizes. Converting the heights to concentration per decade gives larger diameters more weight. Between 20 and 80 nm, both curves still give 300 particles per cubic centimetre.

## Knowledge graph

<a id="theory-3.1-fig2"></a>
![Five particles in one cubic centimetre fall into two size bins. The ring marks a particle of radius 25 nm. Changing the ruler preserves each bar’s area and reverses which bar is taller. Moving the boundary from 40 to 60 nm puts the 50 nm particle in the first bin.](../../images/size-measure/graph.svg)

<a id="theory-3.1-p4"></a>
Follow the gold ring in a separate sample of five particles in 1 cm³ of air. It marks a particle 50 nm across, with a radius of 25 nm. Two particles fall in the 20–40 nm bin and three in the 40–80 nm bin. Which bar stands taller? Per nanometre, the first bar is taller because the second spreads its three particles over twice the width. On a logarithmic ruler each bin spans one doubling, so the bar with three particles is taller. To change the counts, slide the boundary from 40 to 60 nm. The first bin gains the ringed particle. Its count rises from two to three, while the sample still contains five.

<a id="theory-3.1-p5"></a>
The bars show averages over whole bins. We’ll use those averages to recover concentration from unequal bins. To see why a logarithmic ruler can shift a smooth curve’s peak, try a simpler change first. What happens if we halve every width by switching from diameter to radius?

<a id="theory-3.1.1"></a>
## 3.1.1 Radius halves the width and doubles the density

<a id="theory-3.1.1-p2"></a>
A particle 20 nm across has a radius of 10 nm. Back in the original sample, the particles with diameters from 20 to 80 nm have radii from 10 to 40 nm. We now have the same 300 particles per cubic centimetre in half the width, just 30 nm. The average height doubles from 5 to 10 particles per cubic centimetre per nanometre.

<a id="theory-3.1-p2"></a>
There are two divisions behind that height. Dividing the particle count in bin $i$ by the volume of air gives the bin’s number concentration $N_i$ in cm⁻³ [[1]](#hz "Hinds & Zhu (2022) · §1.3, p. 10 · Number per air volume."). Dividing $N_i$ by the width of the bin gives the average density in cm⁻³ nm⁻¹. Switching to radius changed only the bin width.

<a id="theory-3.1-p3"></a>
We keep the actual sampled air volume fixed. To compare measurements, first put ambient and standard air volumes on the [same basis (§1.1)](../thermodynamics/air-composition.md#theory-1.1.3-p8). On either basis, 1 cm⁻³ equals $10^6$ m⁻³.

<a id="theory-3.1.1-p1"></a>
We can recover the same 300 cm⁻³ by counting particles below 80 nm in one cubic centimetre and subtracting those below 20 nm. Let $N(D)$ be the cumulative number concentration of particles with diameter less than $D$. Subtracting the two cumulative values includes particles at the lower edge and excludes those at the upper edge. For a smooth curve the slope $n_D=dN/dD$ gives the density per unit diameter [[2]](#sp "Seinfeld & Pandis (2016) · p. 328, Eqs. 8.1–3 · Cumulative concentration and its derivative."). For diameters $0<a<b$, the increase in $N$ equals the area under that curve. The concentration in the bin $[a,b)$ is therefore

<a id="theory-3.1.1-eq1"></a>
[Equation 3.1.1.1](#theory-3.1.1-eq1)

$$
N_i=N(b)-N(a)=\int_a^b n_D(D)\,dD .
$$

<a id="theory-3.1.1-p5"></a>
Now draw a narrow strip under the curve. Its area must stay the same when we express both edges as radii [[2]](#sp "Seinfeld & Pandis (2016) · p. 334, Eqs. 8.24–25 · Change of variable at fixed particle number."). Even the narrowest strip halves in width. So the density per unit radius $n_r(r)=dN(2r)/dr$ doubles at every matching size. For a radius $r$ and its matching diameter $2r$, the densities satisfy

<a id="theory-3.1.1-eq2"></a>
[Equation 3.1.1.2](#theory-3.1.1-eq2)

$$
n_r(r)=2n_D(2r).
$$

<details class="theory-proof">
<summary>Show full derivation · Radius and diameter</summary>

<a id="theory-3.1.1-p3"></a>
With $r=D/2$, the diameter interval $[a,b)$ becomes $[a/2,b/2)$ in radius. Invert the relation to obtain $D=2r$ and differentiate to get $dD=2\,dr$. Write the concentration once as the integral of $n_r$ and once by substituting into [Equation 3.1.1.1](#theory-3.1.1-eq1).

<a id="theory-3.1.1-eq3" tabindex="-1"></a>
[Equation 3.1.1.3](#theory-3.1.1-eq3) · Transforming both limits

$$
\int_{a/2}^{b/2} n_r(r)\,dr
=\int_{a/2}^{b/2} n_D(2r)\,2\,dr .
$$

<a id="theory-3.1.1-p4"></a>
The integrals agree on every interval, so their integrands agree wherever both are continuous. This gives [Equation 3.1.1.2](#theory-3.1.1-eq2). To reverse it, evaluate the radius density at $D/2$ and halve it.

</details>

<a id="theory-3.1.1-p7"></a>
For individual particles like the five in the graph, simply add their concentration weights inside the matching edges [[2]](#sp "Seinfeld & Pandis (2016) · p. 334, Eq. 8.26 and §13.1.1, p. 537 · Summing discrete classes.").

<a id="theory-3.1.1-p6"></a>
For our smooth curve, doubling every height leaves the peak at the same physical size. A peak at 10 nm in diameter would simply read 5 nm in radius. How could the peak shift to a different physical size?

<a id="theory-3.1.2"></a>
## 3.1.2 Why a logarithmic density can shift the peak

<a id="theory-3.1.2-p10"></a>
Split the original 20–80 nm interval at 40 nm. From 20 to 40 nm we cover 20 nm. From 40 to 80 nm we cover 40 nm. Each step doubles the diameter, so the two steps take up equal space on a logarithmic ruler. A small step along this ruler spans twice as many nanometres near 80 nm as it does near 40 nm. The height adjustment now depends on where we stand.

<a id="theory-3.1.2-p1"></a>
To measure a step by its ratio, use a logarithm. For positive diameters $D$, choose a positive reference diameter $D_0$ in the same units so the ratio is dimensionless [[2]](#sp "Seinfeld & Pandis (2016) · §8.1.3, p. 331, text before Eq. 8.9 · The reference size for logarithmic diameter."). Write $u=\ln(D/D_0)$ for natural logs and $x=\log_{10}(D/D_0)$ for decades. Changing $D_0$ shifts the origin and leaves every width unchanged.

<a id="theory-3.1.2-p2"></a>
How many nanometres does a small step cover? For either coordinate $q$, the derivative $dD/dq$ gives the local number of nanometres per unit of $q$. This conversion factor is the Jacobian. Multiply the density per nanometre by it to get $n_u=dN/du$ per natural-log unit or $n_x=dN/dx$ per decade, both per cm³ of air [[2]](#sp "Seinfeld & Pandis (2016) · pp. 333–334, Eqs. 8.13, 8.17–18, 8.21 · Number densities per natural-log unit and per decade.").

<a id="theory-3.1.2-eq1"></a>
[Equation 3.1.2.1](#theory-3.1.2-eq1) · Densities at the same diameter

$$
\begin{aligned}
n_u(u)&=D\,n_D(D),\\
n_x(x)&=(\ln 10)\,D\,n_D(D).
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · Natural logs and decades</summary>

<a id="theory-3.1.2-p3"></a>
To keep the area in [Equation 3.1.1.1](#theory-3.1.1-eq1), move the limits to $q(a)$ and $q(b)$ and replace $dD$ by $(dD/dq)\,dq$. Solve for $D$ in each coordinate and differentiate to find the two factors.

<a id="theory-3.1.2-eq2" tabindex="-1"></a>
[Equation 3.1.2.2](#theory-3.1.2-eq2) · Inverse derivatives

$$
\begin{aligned}
D&=D_0e^u,& dD/du&=D,\\
D&=D_0\,10^x,& dD/dx&=D\ln 10 .
\end{aligned}
$$

<a id="theory-3.1.2-p11"></a>
Substitute each expression for $D$ into the density and use its derivative to convert the width of each strip.

<a id="theory-3.1.2-eq3" tabindex="-1"></a>
[Equation 3.1.2.3](#theory-3.1.2-eq3) · The same $N_i$ in both coordinates

$$
\begin{aligned}
N_i &= \int_{\ln(a/D_0)}^{\ln(b/D_0)}
 n_D(D_0 e^u)\,D_0 e^u\,du\\
 &= \int_{\log_{10}(a/D_0)}^{\log_{10}(b/D_0)}
 n_D(D_0\,10^x)\,D_0\,10^x\ln 10\,dx .
\end{aligned}
$$

<a id="theory-3.1.2-p4"></a>
The factors multiplying $du$ and $dx$ give the densities in [Equation 3.1.2.1](#theory-3.1.2-eq1). The length cancels the inverse nanometre. For log radius the factor of two cancels too, since $r n_r(r)=2r n_D(2r)=D n_D(D)$. As a check, $du=(\ln 10)\,dx$. Dropping $\ln 10$ from the density per decade would give only $300/\ln 10\approx130.3$ cm⁻³ between 20 and 80 nm.

</details>

<a id="theory-3.1.2-p6"></a>
The factor $D$ explains the moving peak. For the synthetic curves in [Figure 3.1.2.1](#theory-3.1.2-fig1), set $D_0=10$ nm and write $z=D/\mathrm{nm}$. From 10 to 100 nm we chose a straight line for panel A, with $n_D=(100-z)/10$ cm⁻³ nm⁻¹. Its highest point lies at the left edge, 10 nm. In panel B the height is proportional to $z(100-z)=2500-(z-50)^2$. It reaches its maximum at 50 nm. The constant $\ln 10$ scales every height equally.

<a id="theory-3.1.2-fig1"></a>
![The linear density falls from its maximum at 10 nm. The density per decade peaks at 50 nm. Both shaded intervals from 20 to 80 nm contain 300 particles per cubic centimetre.](../../images/size-measure/spectrum.svg)

[Figure 3.1.2.1](#theory-3.1.2-fig1) · Compare the orange peaks, then the shaded areas. Both vertical scales are linear. The full plotting rectangle represents 900 cm⁻³ in each panel, $90\times10$ in A and $1\times900$ in B. The same [300 cm⁻³](#theory-3.1.3-p4) fills one third of each rectangle.

<a id="theory-3.1.2-p12"></a>
Suppose we gave the two doublings equal space on the page and kept the heights from A. The peak would stay at 10 nm. To read concentration from area, the density must change along with the horizontal scale [[2]](#sp "Seinfeld & Pandis (2016) · p. 331, Fig. 8.5 and Eq. 8.9 · How axis spacing affects the area interpretation.").

<a id="theory-3.1.2-p5"></a>
Two more details matter when reading a published spectrum. First check the vertical scale. Wallace and Hobbs plot density on a logarithmic vertical axis [[3]](#wh "Wallace & Hobbs (2006) · §5.4.5, p. 174 n. 22 and p. 175, Fig. 5.9 · Reading area requires a linear ordinate."). On that graph you have to read off the numerical densities before integrating. The printed area no longer gives the concentration.

<a id="theory-3.1.2-p9"></a>
Then check what “per log unit” means. Imagine a constant density of 100 cm⁻³ per log unit from 10 to 100 nm. The width is one decade or $\ln 10$ natural-log units. The two interpretations give 100 cm⁻³ and $100\ln 10\approx230.3$ cm⁻³ respectively. Decade ticks alone cannot settle the choice. In the Wallace and Hobbs figure, the base is unspecified [[3]](#wh "Wallace & Hobbs (2006) · p. 175, Fig. 5.9 · The density label leaves the log base open."). An absolute concentration requires independent confirmation of that base.

<a id="theory-3.1.2-p7"></a>
Can the choice of length unit also change the result? Converting nanometres to metres divides the numerical diameter by $10^9$ and multiplies the numerical density per unit length by $10^9$. The product $D n_D$ stays fixed, so neither log density changes.

<a id="theory-3.1.2-p8"></a>
In all these conversions we can trace a size on one ruler to a unique size on the other. The derivative rule here assumes a smooth one-to-one relation with positive derivative. Check that assumption when [comparing instruments](equivalent-diameters.md#theory-3.4.2). Particles of one geometric diameter can have different aerodynamic diameters. In that case, geometric diameter alone cannot supply the conversion.

<a id="theory-3.1.2-p13"></a>
Even with perfectly matched rulers, [Equation 3.1.2.1](#theory-3.1.2-eq1) tells us the height at just one diameter. Suppose an instrument reports a single value for the entire shaded interval. Which height would represent all 300 particles per cubic centimetre?

<a id="theory-3.1.3"></a>
## 3.1.3 Recovering concentration from unequal bins

<a id="theory-3.1.3-p1"></a>
Imagine replacing the shaded part of the curve with a rectangle of the same area. Its height is the mean density across the bin. To find that mean, integrate the density in the chosen coordinate [[4]](#tb "Topping & Bane, eds. (2022) · §1.3.2, p. 23, Eq. 1.13 · Integration in natural-log diameter."). Then divide the result by the width in that coordinate [[2]](#sp "Seinfeld & Pandis (2016) · p. 328, before Eq. 8.1 and p. 333, Eq. 8.17 · Concentration per interval width and the change to log diameter."). In panel B the height is the mean per decade $\bar n_{x,i}$ and the width in decades is $\log_{10}(b/a)$. Multiplying the height by the width gives the exact bin concentration

<a id="theory-3.1.3-eq1"></a>
[Equation 3.1.3.1](#theory-3.1.3-eq1)

$$
N_i=\bar n_{x,i}\,\log_{10}(b/a).
$$

<details class="theory-proof">
<summary>Show full derivation · From a density to a bin</summary>

<a id="theory-3.1.3-p2"></a>
Choose any of our four coordinates $q=D,r,u,x$. Express the diameter edges $a,b$ in that coordinate to obtain the width $\Delta q=q(b)-q(a)>0$. In each case the integral of $n_q$ gives the same $N_i$, as the two logarithmic examples in [Equation 3.1.2.3](#theory-3.1.2-eq3) show. Divide by $\Delta q$ to find the rectangle’s height.

<a id="theory-3.1.3-eq2" tabindex="-1"></a>
[Equation 3.1.3.2](#theory-3.1.3-eq2) · Definition of a bin average

$$
\bar n_{q,i}=\frac{1}{\Delta q}
\int_{q(a)}^{q(b)}n_q(q)\,dq
=\frac{N_i}{\Delta q}.
$$

<a id="theory-3.1.3-p3"></a>
In decades, $\Delta x=\log_{10}(b/D_0)-\log_{10}(a/D_0)=\log_{10}(b/a)$. Multiplying both sides by this width gives [Equation 3.1.3.1](#theory-3.1.3-eq1). For diameter, radius and natural log the widths are $b-a$, $(b-a)/2$ and $\ln(b/a)$ respectively. As the bin shrinks to a point of continuity, its mean approaches the local density. A bin of zero width has no defined mean.

</details>

<a id="theory-3.1.3-p4"></a>
Try the rectangle in each panel. Between 20 and 80 nm the straight line in A falls from 8 to 2 cm⁻³ nm⁻¹. Its mean is 5 cm⁻³ nm⁻¹. Multiplying by 60 nm gives 300 cm⁻³. In B the same interval spans $\log_{10}4\approx0.6021$ decades. Dividing 300 cm⁻³ by this width gives a mean of about 498.3 cm⁻³ per decade.

<a id="theory-3.1.3-fig1"></a>
![For a fixed sample and matched size interval, multiplying each mean height by its width gives the same bin concentration. Dividing by the new width recovers the new mean.](../../images/size-measure/map.svg)

[Figure 3.1.3.1](#theory-3.1.3-fig1) · Follow the arrows from the mean per nanometre to the [bin concentration](#theory-3.1.3-eq1), then back to the mean per decade. The rectangles show equal areas schematically. Many curves can fit the same area.

<a id="theory-3.1.3-p5"></a>
Could we just read the height at the midpoint? That works for the straight line in A. In B, halfway means 40 nm, one doubling from each edge. The curve there reaches 552.6 cm⁻³ per decade. Using that height for the entire rectangle gives 332.7 cm⁻³, about 11% too high.

<a id="theory-3.1.3-p11"></a>
The error can also go the other way. Keep the same edges and concentration, but change the shape of the curve. With $z=D/\mathrm{nm}$, try $n_D=8000/z^2$ cm⁻³ nm⁻¹. Integrating gives $8000(1/20-1/80)=300$ cm⁻³. The density per decade is now $8000(\ln 10)/z$ cm⁻³ per decade. It falls steeply at first, then more slowly. Using its height at 40 nm gives only $(8000/40)\ln 4\approx277.3$ cm⁻³. The bin mean works for both shapes. The same distinction between a bin integral and a point estimate arises in linear diameter [[4]](#tb "Topping & Bane, eds. (2022) · pp. 23–24, Eqs. 1.14, 1.16 · Finite-bin approximations in linear diameter.").

### When the width is already included

<a id="theory-3.1.3-p6"></a>
Even a perfectly flat curve can fool us if the bins have different widths. Try a new population with a constant 100 cm⁻³ per decade from 10 to 10,000 nm. Split it at 100 nm. The two bars have equal heights. Which bin holds more particles?

| Diameter (nm) | Width (decades) | Bin concentration (cm⁻³) |
| --- | ---: | ---: |
| 10–100 | 1 | 100 |
| 100–10,000 | 2 | 200 |

<a id="theory-3.1.3-p7"></a>
The second bin spans two decades, so it holds twice as many. Adding the two heights gives 200 cm⁻³ per decade, still a density. Add the concentrations of the disjoint bins directly [[2]](#sp "Seinfeld & Pandis (2016) · p. 334, Eq. 8.26 · Total number concentration from discrete classes.") [[4]](#tb "Topping & Bane, eds. (2022) · p. 24, Eq. 1.15 · Sum of bin concentrations."). The total is 300 cm⁻³. Applying the widths a second time gives the spurious $100\times1+200\times2=500$. A grid of one-decade bins would hide this error.

<a id="theory-3.1.3-p8"></a>
To check the table with [Particula’s diameter spectra](../../guide/data-model/index.md#diameter-spectra), supply finite, positive, strictly increasing edges in metres and one finite, nonnegative mean per bin in m⁻³ per decade. Keep bins on the last axis. With edges $10^{-8},10^{-7},10^{-5}$ m and two means of $10^8$ m⁻³ per decade, `get_bin_number_density` returns $10^8$ and $2\times10^8$ m⁻³. Each value is already a bin concentration $N_i$. Applying `get_number_per_decade` recovers both means.

### What if the boundary moves?

<a id="theory-3.1.3-p12"></a>
Move the interior edge of the table to 1,000 nm. The concentrations swap because the density is constant per decade. For an unknown curve, the old bin total alone cannot tell us how many particles lie on either side of a new edge. Particula’s `get_rebinned_number_spectrum` assumes a constant density per decade within each source bin. That assumption can preserve the total yet put too many particles in one bin. A related problem arises when particles themselves grow across size boundaries [[4]](#tb "Topping & Bane, eds. (2022) · §7.2.1, p. 265, Fig. 7.3 and Eqs. 7.1–2 · Redistribution after particle growth.").

<a id="theory-3.1.3-p13"></a>
With individual sizes in hand, we can count again, just as we did with the [five particles](#theory-3.1-fig2). A particle exactly on an interior edge goes into the bin to its right in `get_binned_number_spectrum`. By default the last bin includes its upper edge too. Set `include_upper_edge=False` for $[a,b)$ throughout. The fields `below_range` and `above_range` report the weights outside the grid. With a continuous radius density, integrate between the new radius limits as in [Equation 3.1.1.3](#theory-3.1.1-eq3).

### What the peak tells us

<a id="theory-3.1.3-p14"></a>
Return to the [two peaks](#theory-3.1.2-fig1). At 10 nm the concentration per nanometre is greatest. At 50 nm the concentration per decade is greatest. A shift in the peak alone cannot establish growth. To test for a change in number, compare concentrations over matching physical intervals on the same air-volume basis. Agreement at 300 cm⁻³ in one interval still leaves room for different distributions inside it.

> Multiply each bin’s mean density by its width in the same coordinate. If you already have concentrations for disjoint bins, add them directly.

<a id="theory-3.1.3-p9"></a>
Once we know how many particles each bin contains, we can ask how much each contributes to a physical effect. For extinction at a fixed wavelength, assume independent scattering. Multiply each occupied bin’s concentration in m⁻³ by its number-weighted mean extinction cross section in m², then sum to get the extinction coefficient in m⁻¹ (planned §8.3.2). A single diameter can miss variation within a bin. The [layer extinction equation](../optics/spectral-transport.md#from-one-parcel-to-a-vertical-profile) uses $n_i$ for the bin concentration in this calculation.

<a id="theory-3.1.3-p10"></a>
In the number spectrum, each particle counts once. Which sizes contribute most when we count surface area or volume instead? [Section 3.2](modes-moments.md) compares the two weights on the same particles. To see a peak move because the particles themselves grow, follow the [flow through size bins](../dynamics/general-dynamic-equation.md#theory-5.3.1).

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="hz"></a>
[1] William C. Hinds and Yifang Zhu (2022). *Aerosol Technology*, 3rd ed. ISBN 9781119494041. [§1.3, p. 10](https://catalogimages.wiley.com/images/db/pdf/9781119494041.excerpt.pdf#page=10). [Return to number concentration](#theory-3.1-p2).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781119221166](https://books.google.com/books?vid=ISBN9781119221166). §8.1, pp. 328, 331–334, Eqs. 8.1–3, 8.9, 8.13, 8.17–18, 8.21, 8.24–26 and Fig. 8.5. §13.1.1, p. 537. Return to [the cumulative definition](#theory-3.1.1-p1), [interval](#theory-3.1.1-eq1), [radius](#theory-3.1.1-p5), [discrete classes](#theory-3.1.1-p7), [reference diameter](#theory-3.1.2-p1), [log densities](#theory-3.1.2-p2), [axis spacing](#theory-3.1.2-p12), [mean density](#theory-3.1.3-p1), [bin weighting](#theory-3.1.3-eq1) or [sum](#theory-3.1.3-p7).

<a id="wh"></a>
[3] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science*, 2nd ed. ISBN 9780127329512. §5.4.5, p. 174 n. 22 and Fig. 5.9, p. 175. Return to [vertical scale](#theory-3.1.2-p5) or [log base](#theory-3.1.2-p9).

<a id="tb"></a>
[4] David Topping and Michael Bane, eds. (2022). *Introduction to Aerosol Modelling*. [ISBN 9781119625667](https://books.google.com/books?vid=ISBN9781119625667). §1.3.2, pp. 23–24, Eqs. 1.13–16 and §7.2.1, p. 265, Fig. 7.3 and Eqs. 7.1–2. Return to [the integral](#theory-3.1.3-p1), [finite-bin approximations](#theory-3.1.3-p11), [summation](#theory-3.1.3-p7) or [redistribution](#theory-3.1.3-p12).
