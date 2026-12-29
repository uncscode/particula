---
theorySection: true
theorySymbols:
  M: local-dust-mass-in-annulus@theory-23.3.1-p2
  π: local-circle-constant@theory-23.3.1-p1
  r: local-orbital-radius@theory-23.3.1-p1
  Σ: local-mass-per-disk-area@theory-23.3.1-p1
  v: local-speed@theory-23.3.1-p10
  D: local-radial-dust-diffusivity@theory-23.3.1-p10
  t: local-time@theory-23.3.1-p2
  S: local-planetesimal-conversion-rate@theory-23.3.1-p2
  ψ: local-conversion-rate-per-area@theory-23.3.1-p3
  a: local-grain-radius@theory-23.3.2-p1
  Z: local-growth-rate-multiplier@theory-23.3.2-p2
  Ω: local-orbital-angular-frequency@theory-23.3.2-p35
  ρ: local-density@theory-23.3.2-p1
  c: local-sound-speed@theory-23.3.2-p35
  s: local-pressure-slope@theory-23.3.2-p35
  w: local-collision-speed@theory-23.3.2-p7
  α: local-turbulence-strength@theory-23.3.2-p36
  H: local-scale-height@theory-23.3.2-p38
  x: local-distance-in-au@theory-23.3.2-p11
  A: local-fractional-gas-excess@theory-23.3.2-p11
  B: local-gas-column-multiplier@theory-23.3.2-p11
  P: local-midplane-gas-pressure@theory-23.3.2-p35
description: Tag the dust in a ring, follow it for 15,000 years, and see how nine packets can remain when ten of the original twelve leave.
---

# 23.3 Growth barriers and radial drift

<a id="theory-23.3"></a>
<a id="theory-23.3-fig1"></a>
![At a fragmentation threshold of 10 m/s, the smooth disk model has 9 equal mass units in the 24–36 au ring after 15,000 years (2 original and 7 arrivals). The pressure bump model has 19 (11 original and 8 arrivals). Dark dots count original mass and pale outlined dots count arrivals from beyond the outer edge.](../../images/growth-barriers-and-drift/toc.svg)

<a id="theory-23.3-p1"></a>
Imagine a ring of dust around a young star, from 24 to 36 astronomical units (au). One au is about the Earth–Sun distance. Tag 12 equal masses of dust inside the ring and another 12 farther out. Each tag follows a *packet* of fixed mass. When grains stick together, fewer, larger grains carry that mass. After 15,000 years the ring holds nine packets. Did three leave? Ten left, seven others drifted in from farther out, and only two of the original 12 remain. Now run the same dust again with a *pressure bump*, a local rise above the smooth gas pressure profile. This time the ring holds 19 packets, and 11 of them are originals.

<a id="theory-23.3-p2"></a>
In both runs the gas profile stays fixed, with no gas flow toward or away from the star. Gas drag can still change a grain’s orbit, making it drift toward or away from the star. We switch off radial mixing, the random spreading of dust in those directions. We allow grains to grow up to a breakup (fragmentation) threshold of 10 m s⁻¹ in collision speed. None reaches it in the time allowed. Lower that threshold to 3 m s⁻¹ and breakup stops growth sooner. The smooth ring then keeps *more* of its own dust, eight originals instead of two. Beside the bump the same 11 originals remain at either threshold. Why does earlier breakup save six originals in the smooth disk and none extra beside the bump?

## Knowledge graph

<a id="theory-23.3-fig2"></a>
<img src="../../images/growth-barriers-and-drift/map.svg" width="400" alt="A causal map in three linked scenes. At the top, a curve shows drift speed against increasing Stokes number. Small grains are held by the gas and drift slowly, drift is fastest at intermediate coupling, and much larger grains are barely gripped and drift slowly again. Dashed circles mark the fastest drift and the weakly coupled grains beyond it. Breakup can prevent a grain from reaching either regime. Below, a schematic pressure profile has a crest and a shallow trough near the inner edge of a ring. Grains climb toward higher pressure, so those outside the crest move inward, those between trough and crest move outward, and those inside the trough leave inward. A dashed profile without a bump sends every grain inward. Denser gas tightens its grip on a grain of the same size. At the bottom, inward drift supplies the ring across its outer edge and removes grains across its inner edge. The inventory combines grains that stayed with grains that arrived.">

<a id="theory-23.3-p3"></a>
The top curve shows how fast dust drifts at a fixed, nonzero pressure slope. A small *Stokes number* means the gas grips the grain tightly. Growth in the same gas takes the grain to the right, toward faster drift until the peak at a Stokes number of one. The dashed circles mark that peak and the larger grains beyond it that barely feel the gas. Breakup can cut growth short before either stage. Our bump adds gas. Follow the short blue arrow above the equal-sized grains to see how the same small grain moves to a lower Stokes number in denser gas. The tighter grip slows its drift if the slope and temperature stay the same.

<a id="theory-23.3-p5"></a>
The middle sketch runs from near the star to far away. Grains drift toward higher pressure, faster on steeper slopes when all else is equal. Without a bump they all drift inward. With a bump, grains between the trough and crest drift outward. Those just inside the trough still head inward. We exaggerated the trough so you can see the change of direction.

<a id="theory-23.3-p4"></a>
At the bottom, drift feeds the ring at one edge and drains it at the other. Solid blue dots mark packets that started inside, orange outlines those that started outside. Their counts here are schematic. The inventory adds what stayed to the arrivals still inside. The total alone cannot separate the two. We begin at the edges.

<a id="theory-23.3.1"></a>
## 23.3.1 Radial solids flux

### How much dust crosses a circle?

<a id="theory-23.3.1-p1"></a>
In [Section 23.2](collision-outcomes.md#theory-23.2.2-p21) we counted bodies. Here we count the mass crossing an edge, whether by drift or by mixing. Suppose the disk looks the same at every angle around the star. Draw a circle of radius $r$, in metres, around the star. Its circumference is $2\pi r$, with $\pi$ the circle constant. Let $\Sigma_\text{dust}$ and $\Sigma_\text{gas}$ be the masses of dust and gas per area of the disk, in kg m⁻², added up through its full thickness. We call these quantities the dust and gas *columns*.

<a id="theory-23.3.1-p10"></a>
Let $v_r$ be the radial velocity of the dust averaged by mass, in m s⁻¹ and positive *outward*. Turbulence can also mix dust radially, with diffusivity $D_\text{dust}$ in m² s⁻¹. As with [vertical mixing](coupling-to-orbiting-gas.md#theory-23.1.2-p5), it evens out the ratio of dust to gas. The outward mass flow $\dot M(r)$, in kg s⁻¹, is the flux per metre of edge times the length of the edge [[1]](#birnstiel2012 "Birnstiel, Klahr & Ercolano (2012) · preprint p. 5, Eq. 23 · Advection and mixing of dust, written there with gas diffusivity for St below 1. We use the effective dust diffusivity and multiply the flux by the circumference.").

<a id="theory-23.3.1-eq1"></a>
[Equation 23.3.1.1](#theory-23.3.1-eq1) · Outward dust flow through a circle

$$
\dot M(r)=2\pi r\left[\Sigma_\text{dust}\,v_r
-D_\text{dust}\,\Sigma_\text{gas}\frac{d}{dr}
\left(\frac{\Sigma_\text{dust}}{\Sigma_\text{gas}}\right)\right].
$$

<a id="theory-23.3.1-p2"></a>
A negative $\dot M$ means dust is moving toward the star. Now take the ring between $r_\text{in}$ and $r_\text{out}$. Let $M$ be its dust mass in kg, $t$ the time in seconds, and $S$ the rate, in kg s⁻¹, at which dust inside the ring becomes *planetesimals*, bodies held together by their own gravity.

<a id="theory-23.3.1-eq2"></a>
[Equation 23.3.1.2](#theory-23.3.1-eq2) · Dust budget of the ring

$$
\frac{dM}{dt}=\dot M(r_\text{in})-\dot M(r_\text{out})-S.
$$

<details class="theory-proof">
<summary>Show full derivation · From a thin ring to the whole annulus</summary>

<a id="theory-23.3.1-p3"></a>
A thin ring between $r$ and $r+dr$ has area $2\pi r\,dr$. Let $\psi$ be the dust converted to planetesimals per area and time, in kg m⁻² s⁻¹. The thin ring gains what crosses its inner circle, loses what crosses its outer circle and loses what converts. Divide by $dr$ and let it shrink.

<a id="theory-23.3.1-eq3" tabindex="-1"></a>
[Equation 23.3.1.3](#theory-23.3.1-eq3)

$$
\begin{aligned}
2\pi r\,\frac{\partial\Sigma_\text{dust}}{\partial t}
&=-\frac{\partial\dot M}{\partial r}-2\pi r\,\psi,\\
\frac{d}{dt}\int_{r_\text{in}}^{r_\text{out}}2\pi r\,\Sigma_\text{dust}\,dr
&=-\left[\dot M\right]_{r_\text{in}}^{r_\text{out}}
-\int_{r_\text{in}}^{r_\text{out}}2\pi r\,\psi\,dr.
\end{aligned}
$$

<a id="theory-23.3.1-p4"></a>
The integral on the left is $M$, and the last integral is $S$. The two edges are fixed, so the time derivative can move outside the integral. Collisions that join or break dust move mass between sizes at one place. Summed over all dust sizes they cancel, so growth has no term of its own here.

</details>

<a id="theory-23.3.1-p5"></a>
When the net flow at each edge is inward, both flows are negative. Then $-\dot M(r_\text{out})$ is the supply and $-\dot M(r_\text{in})$ is the loss. Count in packets instead of kilograms and the opening result follows. The smooth ring had $12+7-10=9$.

### Can a ring fill while everything drifts inward?

<a id="theory-23.3.1-p6"></a>
Yes, even when the fluxes per metre agree to three significant figures. Take grains of 1 mm radius in the [smooth disk defined below](#theory-23.3.2-p11). For this estimate only, suppose the dust column is 0.005 of the gas column. Ignore mixing and set the conversion rate $S=0$. Use the [speed for one grain size](#theory-23.3.2-p35) at each edge.

| Edge | Dust column (kg m⁻²) | $v_r$ (m s⁻¹) | Flux per metre of edge (kg m⁻¹ s⁻¹) | $\dot M$ (kg s⁻¹) |
| --- | ---: | ---: | ---: | ---: |
| 24 au | 2.08 | −0.520 | −1.08 | $-2.44\times10^{13}$ |
| 36 au | 1.39 | −0.780 | −1.08 | $-3.66\times10^{13}$ |

<a id="theory-23.3.1-p7"></a>
The outer circle is 1.5 times as long, so it supplies almost 1.5 times as much dust per second as the inner circle loses. At that instant the ring gains $1.22\times10^{13}$ kg each second, though every grain in it is heading for the star. The packet calculation below shows the same direction of change. With growth switched off, three arrive and two leave in 15,000 years. A budget that compared only the fluxes per metre would miss the gain.

### Has the dust left, or changed its name?

<a id="theory-23.3.1-p8"></a>
The last term, $S$, removes dust without moving it across either edge. Growing pebbles does not by itself make planetesimals. In the *streaming instability*, one proposed mechanism, drifting pebbles gather into clumps dense enough to collapse under their own gravity. In one model the pebbles must couple loosely enough to the gas and the dust density near the midplane must approach the gas density [[2]](#drazkowska "Drążkowska et al. (2023) · p. 727, §3.1.3 · Collapse of pebble clumps, with a Stokes number of at least about 0.001 and a midplane dust-to-gas ratio of order unity."). If four of the final nine packets then converted, a dust count would find five. Nothing extra would have crossed an edge.

<a id="theory-23.3.1-p9"></a>
We set $S=0$ and leave out radial mixing, so in our packet runs only drift moves dust across an edge. Collisions that join or break grains conserve dust mass here, but they can change how fast it reaches an edge.

<a id="theory-23.3.2"></a>
## 23.3.2 Drift, fragmentation and trapping

### Can a grain grow before leaving the ring?

<a id="theory-23.3.2-p1"></a>
In a given gas, the size of a compact grain affects its drift speed. Let $a$ be the radius of a compact spherical grain, in metres, and $\rho=1500$ kg m⁻³ its density. Under Epstein drag, its orbital Stokes number at the midplane is $\mathrm{St}=\pi\rho a/(2\Sigma_\text{gas})$, from [Section 23.1](coupling-to-orbiting-gas.md#theory-23.1.1-eq3). The stopping time measures how quickly drag damps motion relative to the gas. Multiply it by the orbital angular frequency to get the Stokes number. Small values mean the gas holds the grain tightly.

<a id="theory-23.3.2-p35"></a>
Let $\Omega$ be the Kepler angular frequency in s⁻¹, $c$ the sound speed in m s⁻¹, and $s=d\ln P/d\ln r$ the logarithmic slope of the midplane pressure $P$. With no radial gas flow and little dust, the [drift law](coupling-to-orbiting-gas.md#theory-23.1.1-eq5) becomes $v_r=[s\,c^2/(\Omega r)]\,\mathrm{St}/(1+\mathrm{St}^2)$. The sign of $s$ gives the direction. Each packet moves at the midplane velocity $v_r$ for its grain size. The mass budget uses the average of those velocities weighted by dust mass.

<a id="theory-23.3.2-p2"></a>
Growth has a clock too. A standard estimate for turbulent collisions between grains of similar size makes the radius grow at a rate proportional to itself [[1]](#birnstiel2012 "Birnstiel, Klahr & Ercolano (2012) · preprint p. 5, Eqs. 9–13 · Growth time as radius over its growth rate, for turbulent collisions in a settled Epstein layer, with an order-one factor dropped.") [[3]](#birnstiel2024 "Birnstiel (2024) · preprint pp. 24–25, §4.1 and Eq. 32 · Growth time for an e-folding of particle size, with its assumptions."). At fixed conditions with perfect sticking, one growth time multiplies the radius by $e$, about 2.72. Let $Z$ set the growth rate per unit orbital frequency. For an inward-moving grain, compare this *uncapped growth time* $t_\text{grow}$ with the *exit time* $t_\text{exit}$, how long the grain would take to reach the inner edge at its present speed.

<a id="theory-23.3.2-eq1"></a>
[Equation 23.3.2.1](#theory-23.3.2-eq1) · Uncapped radius growth and inward travel

$$
t_\text{grow}=\frac{a}{da/dt}=\frac{1}{Z\,\Omega},
\qquad
t_\text{exit}=\frac{r-r_\text{in}}{|v_r|}\quad (v_r<0).
$$

<a id="theory-23.3.2-p6"></a>
Try a grain of radius 1 mm at 30 au in the [smooth disk](#theory-23.3.2-p11). With $Z=0.005$ its growth time is 5,200 years. At its present 0.65 m s⁻¹, it would need 219,000 years to cover all 30 au to the star and 44,000 years to cover the 6 au to our inner edge. Growth seems to win easily. Now follow a single test grain from 30 au. At the 10 m s⁻¹ threshold it leaves the ring after just 11,700 years. Growth itself changed the race. By 8,500 years the grain has a radius of 5.6 mm and has reached 27.1 au. Its exit time has dropped to its growth time, about 4,500 years.

<a id="theory-23.3.2-p29"></a>
At zero or outward velocity the grain cannot reach the inner edge by continuing at that velocity. For example, at 26 au in the pressure bump defined below the grain moves outward. There is no finite inward exit time to compare with growth.

<a id="theory-23.3.2-p36"></a>
The usual estimate takes $Z$ from the dust-to-gas column ratio and assumes a settled layer with $\alpha\ll\mathrm{St}\ll1$, where $\alpha=0.001$ sets the strength of vertical mixing and turbulent collisions. We still omit radial mixing. We fix $Z=0.005$ so grains at the same distance have the same uncapped growth time in both disks, even where $\mathrm{St}$ is only a few times $\alpha$.

<details class="theory-proof">
<summary>Show full derivation · Why the growth time does not depend on size</summary>

<a id="theory-23.3.2-p3"></a>
Two grains of radius $a$ touch when their centres come within $2a$. With perfect sticking, a grain moving through dust of mass density $\rho_\text{dust}$ at relative speed $w$ gains mass at rate $4\pi a^2\rho_\text{dust}w$. For a compact sphere of mass $m$, $dm/da=4\pi a^2\rho$. Dividing cancels the area and gives $da/dt=\rho_\text{dust}w/\rho$. Take the turbulent speed $w=\sqrt{3\alpha\,\mathrm{St}}\,c$, explained with [Equation 23.3.2.3](#theory-23.3.2-eq3) below.

<a id="theory-23.3.2-p4"></a>
For $\alpha\ll\mathrm{St}\ll1$ the dust settles into a layer of scale height $H_\text{dust}=H_\text{gas}\sqrt{\alpha/\mathrm{St}}$, where $H_\text{gas}=c/\Omega$. This assumes that eddies mix dust vertically with the same strength $\alpha$ that sets the collision speed. For this derivation $Z$ is the actual column ratio, so $Z\Sigma_\text{gas}$ gives the dust column. The packet example borrows the resulting clock but holds its multiplier fixed. For a Gaussian vertical profile the midplane dust density is $Z\Sigma_\text{gas}/(\sqrt{2\pi}H_\text{dust})$. Substitute, with $a=2\Sigma_\text{gas}\mathrm{St}/(\pi\rho)$.

<a id="theory-23.3.2-eq2" tabindex="-1"></a>
[Equation 23.3.2.2](#theory-23.3.2-eq2)

$$
\begin{aligned}
\frac{1}{a}\frac{da}{dt}
&=\frac{\pi\rho}{2\Sigma_\text{gas}\mathrm{St}}\;
\frac{1}{\rho}\;
\frac{Z\,\Sigma_\text{gas}\,\Omega}{\sqrt{2\pi}\,c}\sqrt{\frac{\mathrm{St}}{\alpha}}\;
\sqrt{3\alpha\,\mathrm{St}}\;c\\
&=\sqrt{\frac{3\pi}{8}}\;Z\,\Omega\approx1.09\,Z\,\Omega.
\end{aligned}
$$

<a id="theory-23.3.2-p5"></a>
$\mathrm{St}$, $\alpha$ and $c$ all cancel. Following the sources, we drop the factor 1.09, which is smaller than the uncertainty of the estimate. This is a clock for *radius*. For a compact sphere, mass scales as radius cubed. It gains a factor $e$ in *mass* in a third of that time.

</details>

<a id="theory-23.3.2-p19"></a>
The choice of distance matters too. Hold the grain at 30 au and imagine it growing without breakup. The time to cover the 6 au first falls below the growth time near $\mathrm{St}=0.06$. The usual comparison, $r/|v_r|$ against $t_\text{grow}$, would first switch near $\mathrm{St}=0.33$. These crossings depend on how far the grain has to go. Neither is the speed peak at $\mathrm{St}=1$. When drift removes grains faster than growth can enlarge them, astronomers call it the *radial drift barrier* [[2]](#drazkowska "Drążkowska et al. (2023) · p. 725, §3.1.1 · Growth is effectively halted where drift takes less time than growth."). It does not stop collisions. It takes the grain away [[3]](#birnstiel2024 "Birnstiel (2024) · preprint p. 26, §4.2 · The drift barrier limits size by transport and does not directly limit growth.").

### Where does breakup stop growth?

<a id="theory-23.3.2-p7"></a>
Turbulence throws similar grains together at a typical speed $w\approx\sqrt{3\alpha\,\mathrm{St}}\,c$ [[1]](#birnstiel2012 "Birnstiel, Klahr & Ercolano (2012) · preprint p. 5, Eq. 11 · Turbulent speed between grains of comparable size."). As grains grow, $\mathrm{St}$ rises and so does the impact speed. Suppose collisions stop producing net growth when $w$ reaches a threshold $v_\text{frag}$. That fixes a ceiling [[3]](#birnstiel2024 "Birnstiel (2024) · preprint p. 25, Eqs. 36–37 · Turbulent fragmentation limit in Stokes number and size, for Epstein drag at the midplane.").

<a id="theory-23.3.2-eq3"></a>
[Equation 23.3.2.3](#theory-23.3.2-eq3) · Fragmentation ceiling

$$
\mathrm{St}_\text{frag}=\frac{v_\text{frag}^2}{3\alpha c^2},
\qquad
a_\text{frag}=\frac{2\,\Sigma_\text{gas}}{\pi\rho}\,\mathrm{St}_\text{frag}.
$$

<details class="theory-proof">
<summary>Show full derivation · From impact speed to grain size</summary>

<a id="theory-23.3.2-p8"></a>
Set the typical impact speed equal to the threshold, square it, and use the Epstein relation to turn $\mathrm{St}$ into a radius.

<a id="theory-23.3.2-eq4" tabindex="-1"></a>
[Equation 23.3.2.4](#theory-23.3.2-eq4)

$$
\begin{aligned}
v_\text{frag}^2&=w^2=3\alpha\,\mathrm{St}_\text{frag}\,c^2,\\
\mathrm{St}_\text{frag}&=\frac{v_\text{frag}^2}{3\alpha c^2}
=\frac{\pi\rho\,a_\text{frag}}{2\,\Sigma_\text{gas}}.
\end{aligned}
$$

<a id="theory-23.3.2-p9"></a>
At 30 au, $c^2=1.83\times10^5$ m² s⁻². A threshold of 3 m s⁻¹ gives $\mathrm{St}_\text{frag}=9/(0.003\times1.83\times10^5)=0.0164$ and, with $\Sigma_\text{gas}=333$ kg m⁻², $a_\text{frag}=2.3$ mm.

</details>

<a id="theory-23.3.2-p37"></a>
In the smooth disk at 30 au the ceiling is 2.3 mm for 3 m s⁻¹ and 26 mm for 10 m s⁻¹. The test grain starting there reaches the lower ceiling after about 4,400 years. In this smooth disk the ceiling rises inward because the gas column increases faster than $c^2$. As the grain travels inward, its capped radius rises from 2.36 mm at year 4,400 to 2.51 mm at year 15,000. At 30 au the lower ceiling gives a drift speed of 1.5 m s⁻¹. At that speed, crossing 6 au would take almost 19,000 years. In both 15,000-year runs at 10 m s⁻¹, none of the 24 packets reaches its local ceiling. Raising the threshold further leaves those tracks unchanged. A higher ceiling does not make grains grow faster. It lets them keep growing into faster drift while $\mathrm{St}<1$ at fixed gas conditions.

<a id="theory-23.3.2-p20"></a>
Real collisions give no sharp ceiling. In the laboratory, [sticking fades gradually](collision-outcomes.md#theory-23.2.1-p16) and [the threshold depends on what it marks and on the material](collision-outcomes.md#theory-23.2.1-p7). One review compares estimates from about 1 m s⁻¹ for silicate to 80 m s⁻¹ for ice, and different studies disagree even for one material [[2]](#drazkowska "Drążkowska et al. (2023) · p. 726, §3.1.1 · Silicate near 1 or 30 m/s and ice about 10 times the lower silicate value or 80 m/s, depending on the study."). Our 3 and 10 m s⁻¹ are test values, not measurements.

<a id="theory-23.3.2-p10"></a>
This limit includes only turbulent collisions. It omits collisions due to different drift speeds. The speed estimate for small $\mathrm{St}$ cannot be extrapolated to find the fastest collisions. The estimated peak collision speed for equal grains is $c\sqrt{3\alpha/2}$ [[3]](#birnstiel2024 "Birnstiel (2024) · preprint p. 25, text below Eq. 37 · The maximum turbulent relative velocity can fall below the breakup threshold."). At 30 au that is about 16.5 m s⁻¹. Both test thresholds lie below it. Even 20 m s⁻¹ would exceed that peak, although the formula would give $\mathrm{St}_\text{frag}<1$. At 80 m s⁻¹ turbulence alone likewise gives no breakup ceiling here. The code declines thresholds at or above the estimated peak. Below it, the formula remains an approximation for small $\mathrm{St}$.

### What does a pressure bump change?

<a id="theory-23.3.2-p11"></a>
Let $x$ be the distance from the star in au. In both disks $c=1000\,x^{-1/4}$ m s⁻¹ and $\Omega=2\times10^{-7}x^{-3/2}$ s⁻¹. The gas column is $10{,}000\,B/x$ kg m⁻², where $B$ is a multiplier. Write $B=1+A\exp[-(x-30)^2/18]$. The amplitude $A$ is the fractional excess in gas column at 30 au. We use $A=0$ for the smooth disk and $A=1$ to double the gas column there.

<a id="theory-23.3.2-p38"></a>
The gas scale height is $H_\text{gas}=c/\Omega$. Midplane pressure scales as $P\propto (\Sigma_\text{gas}/H_\text{gas})c^2=\Sigma_\text{gas}\Omega c\propto x^{-11/4}B$. Taking the logarithmic derivative gives the pressure slope $s$.

<a id="theory-23.3.2-eq5"></a>
[Equation 23.3.2.5](#theory-23.3.2-eq5) · Pressure slope with a gas bump

$$
s=-\frac{11}{4}-\frac{x\,(x-30)}{9}\,\frac{B-1}{B}.
$$

<details class="theory-proof">
<summary>Show full derivation · Two places where the slope vanishes</summary>

<a id="theory-23.3.2-p12"></a>
Take the logarithm of the pressure and differentiate. The Gaussian gives $dB/dx=-(x-30)(B-1)/9$.

<a id="theory-23.3.2-eq6" tabindex="-1"></a>
[Equation 23.3.2.6](#theory-23.3.2-eq6)

$$
\begin{aligned}
\ln P&=\text{constant}-\frac{11}{4}\ln x+\ln B,\\
s&=x\,\frac{d\ln P}{dx}=-\frac{11}{4}+\frac{x}{B}\frac{dB}{dx}.
\end{aligned}
$$

<a id="theory-23.3.2-p13"></a>
Beyond 30 au both terms are negative, so $s$ can vanish only closer in. For $A=1$, solving $s=0$ numerically gives two roots to two decimal places, $x=24.97$ and $x=28.02$. Going outward, $s$ changes from negative to positive at the first, a pressure *minimum*. It changes back at the second, a pressure *maximum*. Grains on either side of the maximum drift toward it. Grains on either side of the minimum drift away from it.

</details>

<a id="theory-23.3.2-p30"></a>
With the full bump ($A=1$) the slope vanishes twice in the ring. The pressure has a minimum near 24.97 au and a maximum near 28.02 au. The zeros in the table refer to the extrema themselves. Their positions are rounded. Pressure at the maximum is just 5.5% higher than at the minimum.

| Distance (au) | Slope $s$ | Drift |
| ---: | ---: | --- |
| 24.5 | −0.40 | Inward |
| 24.97 (minimum) | 0 | None |
| 26 | +0.62 | Outward |
| 28.02 (maximum) | 0 | None |
| 30 | −2.75 | Inward |
| 33 | −6.90 | Inward |

<a id="theory-23.3.2-p14"></a>
The *multiplier* peaks at 30 au, but the crest of the *pressure* is at 28.02 au. At 30 au the multiplier has zero slope and the background slope is untouched, so a grain there still drifts inward. The bump does more than reverse the slope between 24.97 and 28.02 au. It steepens the slope outside 30 au, which speeds up inward drift at fixed Stokes number. It also adds gas, which tightens the grip on a grain of given size and raises the size at which it breaks. Our two disks therefore differ in more than one way.

### Who stays, who leaves and who arrives?

<a id="theory-23.3.2-p15"></a>
Now follow 24 packets of equal mass, one starting at the middle of each au from 24 to 48. There is no supply beyond 48 au. The test grain at 30 au falls between two starts and is counted separately. Each packet begins with grains of 1 mm radius. Equal dust mass per au puts less dust per unit gas in the bump. We keep the growth multiplier fixed so neither that difference nor later dust accumulation changes the prescribed clock.

<a id="theory-23.3.2-p34"></a>
Before each 5-year drift and growth step we cap the radius at the local breakup limit. We cap it again at the final position. Near the bump, a grain drifting inward from 30 au can lose the extra gas column as it approaches the crest. Its ceiling can then fall and reduce its radius. More grains then carry the same packet mass. All starting radii are below both limits. We count the ring as 24 au up to but not including 36 au, and stop following a packet that passes inside 24 au. Drift points inward at both edges in these runs, so each packet crosses each edge at most once. That lets us count crossings from the start and end positions. Before running the code, predict which way the packet at 24.5 au moves. The code uses only the Python standard library.

```python
from math import exp, pi

au = 1.496e11  # m
year = 31557600  # s
step = 5 * year


def disk(distance, bump, threshold):
    # distance in au, threshold in m/s
    excess = bump * exp(-(distance - 30)**2 / 18)
    column = 10000 * (1 + excess) / distance
    slope = -2.75 - distance * (distance - 30) * excess / (9 * (1 + excess))
    frequency = 2e-7 * distance**-1.5
    sound = 1000 * distance**-0.25
    length = 2 * column / (pi * 1500)  # radius in m for St = 1
    alpha = 0.001
    peak = sound * (3 * alpha / 2)**0.5
    if not 0 < threshold < peak:
        raise ValueError("Choose a positive threshold below the turbulent peak")
    limit = length * (threshold / sound)**2 / (3 * alpha)
    return frequency, sound, slope, length, limit


def follow(distance, bump, threshold):
    radius = 0.001
    for _ in range(round(15000 * year / step)):
        frequency, sound, slope, length, limit = disk(distance, bump, threshold)
        radius = min(radius, limit)
        coupling = radius / length
        velocity = slope * sound**2 / (frequency * distance * au)
        velocity *= coupling / (1 + coupling**2)
        # Both velocity and growth frequency use the old position.
        distance += velocity * step / au
        radius *= exp(0.005 * frequency * step)
        if distance < 24:
            break
    return distance, min(radius, disk(distance, bump, threshold)[-1])


shares = 1  # equal parts per original packet
for bump in (0, 1):
    for threshold in (3, 10):
        entered = exited = remaining = original = 0
        for index in range(24 * shares):
            start = 24 + (index + 0.5) / shares
            end, radius = follow(start, bump, threshold)
            entered += start >= 36 and end < 36
            exited += end < 24
            remaining += 24 <= end < 36
            original += start < 36 and 24 <= end < 36
        assert remaining == 12 * shares + entered - exited
        counts = (entered, exited, remaining, original)
        print(bump, threshold, *(f"{n / shares:g}" for n in counts))
```

<a id="theory-23.3.2-p16"></a>
Each row gives the amplitude $A$ (called `bump` in the code), the threshold, entries, exits, final inventory and originals still inside. The table puts the surviving originals beside the final inventory. The “In” and “Out” columns count entries and exits. Start each experiment below from the original listing unless stated otherwise. For the two controls marked “No growth”, set the growth multiplier in the exponential to zero. Thresholds are in m s⁻¹.

| Disk | Threshold | Originals | Total | In | Out |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smooth | No growth | 10 | 13 | 3 | 2 |
| Smooth | 3 | 8 | 13 | 5 | 4 |
| Smooth | 10 | 2 | 9 | 7 | 10 |
| Bump | No growth | 12 | 16 | 4 | 0 |
| Bump | 3 | 11 | 17 | 6 | 1 |
| Bump | 10 | 11 | 19 | 8 | 1 |

<a id="theory-23.3.2-p17"></a>
Compare the first two rows. Both rings end with 13 packets, but growth has replaced two more of the originals. At 10 m s⁻¹ faster drift brings in two more packets than at 3 m s⁻¹ and removes six more, so the total falls. Beside the bump the same change brings in two more without increasing the loss of one original. Of the ten extra packets that the bump gives us at 10 m s⁻¹, nine are originals that stayed and one is an arrival.

<a id="theory-23.3.2-p39"></a>
Here every packet that left was an original. Extend the smooth 10 m s⁻¹ run to 20,000 years and all 12 outside packets enter, but four of them also leave. Only eight arrivals remain.

<a id="theory-23.3.2-fig1"></a>
<img src="../../images/growth-barriers-and-drift/tracks.svg" width="400" alt="Two panels of distance from the star against time for 24 packets at a threshold of 10 m/s. The smooth disk retains 2 original packets and gains 7 arrivals in 15,000 years. With a pressure bump, tracks converge toward 28.02 au and the annulus holds 11 originals and 8 arrivals. The original starting inside the pressure minimum at 24.97 au escapes.">

<a id="theory-23.3.2-p18"></a>
**Figure 23.3.2.1.** The same 24 equal-mass packets at a threshold of 10 m s⁻¹, without and with the bump. Solid blue tracks begin in the shaded ring and dashed orange tracks begin outside it. Circles mark entries and triangles mark exits, where tracking ends. The purple dotted line marks the pressure minimum. The green dashed line marks the maximum. Tracks overlap at the maximum, so read the final inventory from the counts above each panel.

<a id="theory-23.3.2-p21"></a>
Earlier breakup saves six originals in the smooth disk by slowing their inward drift. Why does it save none extra beside the bump? Follow the lowest track in the lower panel. It starts at 24.5 au, inside the pressure minimum. It heads inward at either threshold, but when does it leave? At 10 m s⁻¹ the first step outside the ring ends at year 7,635. In the separate 3 m s⁻¹ run, the same packet crosses by year 9,780. Count at year 8,500 and the slower run still has all 12 originals. Count at year 15,000 and both have lost one. The other 11 start beyond the minimum and drift toward the crest. The exact tie depends on where we put the packets and when we count them. To check the exit years, name the loop counter in `follow` `i` instead of `_`. Print `(i + 1) * step / year` just before `break`. Run `follow(24.5, 1, 10)` and then `follow(24.5, 1, 3)` on their own.

### Do the counts survive a closer look?

<a id="theory-23.3.2-p22"></a>
Two questions matter here. Does a finer calculation give the same answer? How much depends on our choice of growth clock and deadline?

- **Time step.** Steps of 1.25, 2.5, 5 and 10 years give the same counts. At 5 years, an independent adaptive solution differs by at most 0.007 au in final position and 3.4 years in crossing time. The code returns the first position past the inner edge for packets that leave. For the accuracy check we instead stop tracks at the edge and interpolate crossing times within a step. Halving the step roughly halves those differences.
- **Packet size.** Set `shares = 100` to spread each packet over 100 equally spaced midpoints in its original 1 au span. The code still prints mass in whole-packet units. The 10 m s⁻¹ rings hold 9.65 units without the bump and 19.39 with it. The originals become 2.20 and 11.04. Beside the bump at 3 m s⁻¹, 11.33 originals remain, because some dust just inside the minimum has not left yet. The exact match at 11 is partly a result of counting whole packets.
- **Growth clock.** At 10 m s⁻¹, halving $Z$ in the exponential leaves seven originals in the smooth ring. Doubling it leaves none. Restoring the factor $\sqrt{3\pi/8}$ from the derivation leaves one. The bump keeps 11 in all three tests. The contrast survives, but the exact counts depend on the clock.
- **Duration.** Run to 30,000 years at 10 m s⁻¹ and the smooth ring is empty. The bump ring holds 23 of the 24 packets. All 23 have now reached the ceiling at least once. Nothing starts beyond 48 au, so the supply has run out in both.

### Can slow drift look like trapping?

<a id="theory-23.3.2-p31"></a>
Two weaker gas enhancements give the same census. Change the outer loop to `for bump in (0.65, 0.75):`. At 10 m s⁻¹ both rings hold ten originals and eight arrivals. Which one has a pressure maximum?

<a id="theory-23.3.2-p40"></a>
Pressure falls everywhere for $A=0.65$. For $A=0.75$ it rises by just 0.28% from a minimum near 26.08 au to a crest near 27.25 au. Check how grains move on either side of that crest. Inside the outer loop, run `print(follow(26.5, bump, 10)[0], follow(28.5, bump, 10)[0])` to get their final positions in au.

| Gas excess $A$ | From 26.5 au | From 28.5 au |
| ---: | ---: | ---: |
| 0.65 | 24.37 | 27.06 |
| 0.75 | 26.88 | 27.50 |

<a id="theory-23.3.2-p42"></a>
Both grains drift inward in the first disk. In the second they approach the crest from opposite sides. To choose test grains, check the slope across the ring first. Two inward tracks alone can miss a narrow trap. At $A=0.716$ the outward drift lies between 26.61 and 26.77 au. Both our grains miss it, but a grain at 26.69 au moves outward. Try sampling the slope `disk(x, 0.716, 10)[2]` every 0.01 au across this interval and just beyond both ends. Refine the spacing wherever the sign changes.

<a id="theory-23.3.2-p41"></a>
Even waiting longer can leave the two disks hard to tell apart. In `follow`, change `15000` to `30000`, then keep that duration and halve `0.005` to `0.0025`. Here are the originals still inside at 10 m s⁻¹ without radial mixing.

| Years | Growth multiplier | $A=0.65$ | $A=0.75$ |
| ---: | ---: | ---: | ---: |
| 15,000 | 0.005 | 10 | 10 |
| 30,000 | 0.005 | 0 | 10 |
| 30,000 | 0.0025 | 9 | 10 |

### Can a pressure trap leak?

<a id="theory-23.3.2-p23"></a>
What if turbulence also mixes dust radially? At the pressure maximum, drift vanishes but a gradient in the dust-to-gas ratio can still drive a flux through [Equation 23.3.1.1](#theory-23.3.1-eq1). Mixing can carry small grains away from the crest [[3]](#birnstiel2024 "Birnstiel (2024) · preprint p. 12, §2.4 · Mixing competes with drift near a pressure maximum. Grains tightly coupled to the gas can leak through."). We deliberately turned off radial mixing while keeping turbulent collisions and the vertical mixing assumed in the growth estimate. How far might small grains spread? Suppose their radial diffusivity equals the gas mixing coefficient $D_\text{dust}=\alpha c^2/\Omega$. At 28 au that gives $1.4\times10^{11}$ m² s⁻¹. With this coefficient held constant and drift switched off, the root mean square displacement $\sqrt{2D_\text{dust}t}$ in 15,000 years is 2.4 au. That is comparable to the 3.05 au between the crest and the minimum. This estimate leaves out the drift back toward the crest, so it cannot tell us how much dust escapes.

<a id="theory-23.3.2-p33"></a>
We hold the gas profile fixed throughout each run. Real bumps may evolve, and real breakup produces small fragments that mix away more easily.

<a id="theory-23.3.2-p24"></a>
[Equation 23.3.1.2](#theory-23.3.1-eq2) tells us where this leads. If supply continues and the ring settles to a steady mass, its loss plus any conversion must equal its supply. It fills only while supply exceeds loss plus conversion. A bump can delay dust for a long time without holding it forever. As dust gathers near 28 au it could also push back on the gas, and our drift law assumes that it does not.

### What do published disk models show?

<a id="theory-23.3.2-p25"></a>
Drążkowska and coauthors followed three test particles for 0.8 million years in a smooth model disk, with $\alpha=0.001$ and a dust-to-gas ratio of 0.005 [[2]](#drazkowska "Drążkowska et al. (2023) · pp. 725–726, Fig. 4 and text · Three illustrative tracks. The text gives the thresholds, the duration and the 30 au start. We read the other radii and sizes from the figure."). In a bounce the grains separate without sticking or breaking. We keep the figure’s label “size” and read approximate values from the curves. Our own model specifies grain radii throughout.

| Particle | Threshold | Start (au) | End (au) | Largest size drawn |
| --- | ---: | ---: | ---: | ---: |
| 1, bouncing | 1 cm s⁻¹ | 30 | about 30 | about 0.0003 cm |
| 2, breaking | 1 m s⁻¹ | 100 | about 72 | below 0.01 cm |
| 3, breaking | 10 m s⁻¹ | 300 | about 6 | about 4 cm |

<a id="theory-23.3.2-p32"></a>
**Reading Figure 4.** The authors describe particles 2 and 3 reaching centimetres or even decimetres, but the plotted track for particle 2 stays below a tenth of a millimetre.

<a id="theory-23.3.2-p26"></a>
Particle 1 stays because it stays tiny. Remaining in place is not the same as growing. Particle 3 grows large and drifts far, breaking and regrowing on the way. The three particles start at different distances, so the figure cannot show what the threshold does by itself. Within each gas profile we change the threshold while keeping all 24 starting locations fixed.

<a id="theory-23.3.2-p27"></a>
Another pair of simulations follows a broad range of grain sizes with radial mixing for about three million years. In the smooth disk the dust mass keeps falling. Impose a gap at 20 au and a pressure maximum forms near 30 au. The dust mass then levels off near the amount that began outside the gap [[3]](#birnstiel2024 "Birnstiel (2024) · preprint pp. 27–30, Figs. 7–8 and §§4.3–4.4 · Paired simulations with and without an imposed gap, excluding planetesimal formation and pebble accretion."). That supports strong retention in one simulated disk. The study gives no edge flows to compare with our calculation.

> At 10 m s⁻¹ the test grain in the smooth disk grew before it left. The published bouncing grain stayed small for nearly a million years. In our 15,000-year experiment, lowering the breakup speed from 10 to 3 m s⁻¹ slows drift enough to retain eight originals instead of two in the smooth ring. Beside the bump, 11 originals drift toward the crest and the twelfth leaves before the deadline at either threshold. To tell retention from replacement, track where the mass came from and what crossed each edge. To test for trapping, look for grains approaching the same place from opposite sides.

<a id="theory-23.3.2-p28"></a>
The smooth ring ended with 13 packets both with growth switched off and with breakup at 3 m s⁻¹. Ten originals stayed in the first run and eight in the second. An astronomer cannot tag packets. A telescope records brightness, which depends on temperature and grain size as well as on the amount of dust. Can we tell from [a bright ring in two images](what-disk-images-constrain.md#theory-23.4-p1) whether the ring traps dust?

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="birnstiel2012"></a>
[1] T. Birnstiel, H. Klahr and B. Ercolano (2012). “A simple model for the evolution of the dust population in protoplanetary disks.” *Astronomy & Astrophysics* 539, A148. [doi:10.1051/0004-6361/201118136](https://doi.org/10.1051/0004-6361/201118136). Pages and equations are those of the [preprint, arXiv 1201.5781v1](https://arxiv.org/abs/1201.5781v1). p. 5, Eqs. 9–13 and 23. Return to [the flow through a circle](#theory-23.3.1-p10), [the growth time](#theory-23.3.2-p2) or [the turbulent speed](#theory-23.3.2-p7).

<a id="drazkowska"></a>
[2] Joanna Drążkowska, Bertram Bitsch, Michiel Lambrechts, Gijs D. Mulders, Daniel Harsono, Allona Vazan, Beibei Liu, Chris W. Ormel, Katherine Kretke and Alessandro Morbidelli (2023). “Planet Formation Theory in the Era of ALMA and Kepler: from Pebbles to Exoplanets.” In *Protostars and Planets VII*, ASP Conference Series 534, 717–758. [doi:10.26624/QIQF3318](https://doi.org/10.26624/QIQF3318). pp. 725–727, §§3.1.1–3.1.3 and Fig. 4. Return to [planetesimal formation](#theory-23.3.1-p8), [the drift barrier](#theory-23.3.2-p19), [the threshold speeds](#theory-23.3.2-p20) or [the three tracks](#theory-23.3.2-p25).

<a id="birnstiel2024"></a>
[3] Tilman Birnstiel (2024). “Dust Growth and Evolution in Protoplanetary Disks.” *Annual Review of Astronomy and Astrophysics* 62, 157–202. [doi:10.1146/annurev-astro-071221-052705](https://doi.org/10.1146/annurev-astro-071221-052705). Pages and equations are those of the [preprint, arXiv 2312.13287v1](https://arxiv.org/abs/2312.13287v1). pp. 12 and 24–30, Eqs. 32 and 36–37 and Figs. 7–8. Return to [the growth time](#theory-23.3.2-p2), [what the drift barrier does](#theory-23.3.2-p19), [the fragmentation ceiling](#theory-23.3.2-p7), [the peak collision speed](#theory-23.3.2-p10), [leakage through a bump](#theory-23.3.2-p23) or [the paired simulations](#theory-23.3.2-p27).
