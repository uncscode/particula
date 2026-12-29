---
theorySection: true
theorySymbols:
  m: local-dust-mass-per-ground-area@theory-21.2.1-p2
  U: local-lifted-mass-per-area@theory-21.2.1-p2
  D: local-returned-mass-per-area@theory-21.2.1-p2
  X: local-net-exported-mass-per-area@theory-21.2.1-p2
  f: local-source-area-fraction@theory-21.2.1-p5
  P: local-pulse-mass-per-source-area@theory-21.2.1-p5
  κ: local-mass-extinction-coefficient@theory-21.2.1-p5
  τ: local-vertical-optical-depth@theory-21.2.1-p5
  L: local-radiance@theory-21.2.2-p1
  E: local-direct-normal-irradiance@theory-21.2.2-p1
  μ: local-cosine-of-solar-zenith-angle@theory-21.2.2-p1
  π: local-circle-constant@theory-21.2.2-p1
  R: local-reflectance-factor@theory-21.2.2-p1
  A: local-ground-albedo@theory-21.2.2-p2
  g: local-asymmetry-parameter@theory-21.2.2-p4
  t: local-layer-transmission@theory-21.2.2-p3
  s: local-layer-reflectance-from-below@theory-21.2.2-p3
  G: local-upward-flux-leaving-ground@theory-21.2.2-p6
  y: local-scaled-ground-signal@theory-21.2.2-p7
  i: local-imaginary-unit@theory-21.2.1-p15
  e: local-natural-base@theory-21.2.2-p13
  B: local-planck-radiance@theory-21.2.2-p50
  T: local-temperature@theory-21.2.2-p50
description: Build two Martian scenes that look equally bright from above, one with more dust in the air and one with brighter ground. Find out what the direct Sun, infrared light and a later clear view can tell you about each.
---

# 21.2 Martian dust cycles

<a id="theory-21.2"></a>
<a id="theory-21.2-fig1"></a>
![Two modeled views of the same Martian site look equally bright from above. On the left, airborne dust over dark ground lets 14% of the direct sunlight through. On the right, brighter ground under less dusty air receives 68%. Beam width shows the share that gets through. Scattered light is not drawn.](../../images/martian-dust-cycles/toc.svg)

<a id="theory-21.2-p1"></a>
A dark patch of Mars looks brighter than it did last week. Is the dust above the ground or on it? One brightness reading, in one color and from one direction, cannot say. Our readings compare the whole scene, air and ground together, with a perfectly white, matte surface under the same sunlight and no atmosphere. In our example, either five times as much airborne dust of the same kind or a brighter patch of ground raises the reading from 0.128 to 0.201. A rover can tell these cases apart by measuring direct sunlight, the light that reaches it without scattering. The direct beam keeps 14% of its strength in the dusty air and 68% in the clearer air. Infrared light can help too, provided we know the ground and air temperatures and they differ by enough to reveal the dust.

## Knowledge graph

<a id="theory-21.2-fig2"></a>
<img src="../../images/martian-dust-cycles/map.svg" width="400" alt="Dust in the air and dust on the ground exchange mass by lifting and falling. Wind carries airborne dust in or out. Airborne mass per area times κ sets optical depth, and dust on the ground changes ground albedo. Both shape the reflected sunlight. Dusty air over dark ground and clearer air over brighter ground give the same reflectance factor, 0.20. The direct sunlight reaching the ground differs, 14% and 68%, because it depends on optical depth and not on the ground.">

<a id="theory-21.2-p2"></a>
Start with the pair of scenes marked 0.20, rounded from 0.201. That reading belongs to the whole view. *Ground albedo* belongs to the surface alone. It is the share of the sunlight arriving at the ground that the ground reflects, in all directions combined. Dusty air over dark ground ties with clearer air over brighter ground. Behind the scenes are two stores of dust. Lifting moves dust from ground to air, fallout returns it and wind carries airborne dust in or out.

<a id="theory-21.2-p3"></a>
Now follow the direct sunlight. Only the air store dims it, through the optical depth $\tau$. This is the airborne mass above each square metre multiplied by $\kappa$, the extinction cross section per unit mass of dust at one wavelength, in m² kg⁻¹. Brighter ground cannot change the beam, so 14% against 68% breaks the tie. The beam tests the air alone. What can a storm do to each store?

<a id="theory-21.2.1"></a>
## 21.2.1 Lifting, suspension and return

<a id="theory-21.2.1-p1"></a>
[Section 21.1](suspension.md#theory-21.1.2-p6) balanced mixing against settling with no net flux of dust. That balance leaves open how much dust the ground gives up, how much it gets back and what the wind carries sideways. High winds can strip loose, fine dust from the ground, and dust devils lift it as well. Dust devils also leave dark tracks where they remove a thin, light-colored coating [[1]](#openstax "Fraknoi, Morrison & Wolff (2022) · §10.4, PDF 357, Fig. 10.23 · Wind and dust devils strip light dust and expose darker ground."). A wind threshold measured for [sand on Earth](../dynamics/wind-erosion.md#theory-12.1.1-p9) does not carry over to Mars unchanged, so we do not predict one.

<a id="theory-21.2.1-p2"></a>
Take one square metre of ground and the column of air above it. Let $m_\text{air}$ and $m_\text{ground}$ be the dust in each, in kg m⁻². Over some interval, $U$ is the mass lifted, $D$ the mass that falls back and $X$ the net mass that winds carry out of the column sideways, all in kg m⁻². With $\Delta$ for the change over the interval,

<a id="theory-21.2.1-eq1"></a>
[Equation 21.2.1.1](#theory-21.2.1-eq1)

$$
\begin{aligned}
\Delta m_\text{air} &= U-D-X,\\
\Delta m_\text{ground} &= D-U.
\end{aligned}
$$

<a id="theory-21.2.1-p3"></a>
Add the two lines. Lifting and fallout cancel, which leaves $\Delta m_\text{air}+\Delta m_\text{ground}=-X$. **Once the airborne mass returns to its starting value, a lasting change in the mass of dust on the ground requires net transport across the column boundary.** If the air has not returned to its starting load, the ground may have changed simply because some dust is still up. We leave out new dust, burial and dust locked in ice.

<a id="theory-21.2.1-p14"></a>
This budget counts mass, not appearance. If grains clump or spread out, albedo can change while the mass stays the same.

### Can the same storm leave different ground?

<a id="theory-21.2.1-p4"></a>
Try one pulse of dust. Suppose 5% of an area supplies all of it, giving up 160 g from each square metre at the start. Spread over the whole area, that is 8 g m⁻². These invented numbers test the budget and do not describe a real storm.

<a id="theory-21.2.1-p5"></a>
How much does the pulse raise the optical depth averaged over the whole area? Here $\tau$ denotes vertical optical depth, a dimensionless number. It measures how strongly a column [removes light from a beam](../optics/radiative-transfer.md#theory-8.5.1-p2). Let $f$ be the fraction of the area that supplies dust, $P$ the mass lifted per square metre of that source and $\kappa$ the extinction per mass of dust in m² kg⁻¹. Starting from a background $\tau_0$, the area-mean depth just after lifting, before any dust settles or leaves the area, is

<a id="theory-21.2.1-eq2"></a>
[Equation 21.2.1.2](#theory-21.2.1-eq2)

$$
\bar\tau_\text{peak}=\tau_0+\kappa fP.
$$

<a id="theory-21.2.1-p6"></a>
We assume $\tau_0=0.5$ at 880 nm, in the near infrared, and hold $\kappa$ at 500 m² kg⁻¹. With $f=0.05$ and $P=0.160$ kg m⁻², the mean depth rises from 0.5 to 4.5. At first, the depth is 80.5 above the source and still 0.5 everywhere else. Now let all the added dust fall out by two routes.

| Route home | Peak mean $\tau$, 880 nm | Source change (g m⁻²) | Elsewhere (g m⁻²) |
| --- | ---: | ---: | ---: |
| Falls where it rose | 4.5 | 0 | 0 |
| Spreads evenly, then falls | 4.5 | −152 | +8 |

<a id="theory-21.2.1-p7"></a>
We averaged optical depths across the area. Averaging the direct sunlight first can give a different answer because the beam fades exponentially with depth. The mean column rose and fell equally in both rows, yet only the second changed the mass of dust left on each patch of ground. Each square metre of source lost 160 g and received 8 g back. Each square metre elsewhere gained 8 g. In [Equation 21.2.1.1](#theory-21.2.1-eq1), the net export $X$ is therefore 152 g m⁻² at the source and −8 g m⁻² elsewhere.

<a id="theory-21.2.1-p13"></a>
The pulse assumed that the source had 160 g m⁻² to give. Supply can cap the storm sooner. If the source held only 50 g m⁻² and no dust blew in from outside the area, lifting it all once would raise the mean depth to only 1.75.

<details class="theory-proof">
<summary>Show full derivation · Equation 21.2.1.3 · Where the pulse ends up</summary>

<a id="theory-21.2.1-p8"></a>
Here the subscripts “source” and “other” distinguish the ground dust on two parts of the area. Count only the dust added above an unchanged background. Lifting removes $P$ from each square metre of source, so the mean added column is $fP$. After even spreading, every square metre receives $fP$ when the dust falls.

<a id="theory-21.2.1-eq3" tabindex="-1"></a>
[Equation 21.2.1.3](#theory-21.2.1-eq3) · Net change of each ground

$$
\begin{aligned}
\Delta m_\text{source} &= -P+fP=-(1-f)P,\\
\Delta m_\text{other} &= fP.
\end{aligned}
$$

<a id="theory-21.2.1-p9"></a>
For $P=160$ g m⁻² and $f=0.05$, these are −152 and +8 g m⁻². Weight them by area to check that no dust was lost, $0.05(-152)+0.95(8)=0$. If each column drops its own dust, the source gets back the full $P$ and both changes are zero.

<a id="theory-21.2.1-p10"></a>
A single $\kappa$ makes optical depth proportional to mass, so the mean depth follows from the mean mass at every stage of spreading.

</details>

### What does optical depth leave out?

<a id="theory-21.2.1-p11"></a>
Mass. At 880 nm, 2.00 g m⁻² of dust with an effective radius of 1.5 µm gives an optical depth of about 1. Dust with an effective radius of 4 µm needs 5.95 g m⁻² to do the same. **The larger grains need about three times the mass to dim the beam equally.** If grain size changes, optical depth can return to its old value while airborne mass does not.

<a id="theory-21.2.1-p15"></a>
Both sizes occur on Mars. Studies outside large storms commonly find effective radii of 1–1.5 µm, while at Gale crater the 2018 global storm raised the value above 4 µm [[2]](#bertrand "Bertrand et al. (2022) · Accepted manuscript, PDF 4 · Review of retrieved dust sizes in quiet periods and at Gale in 2018."). For our comparison we took lognormal populations of spheres with effective variance 0.2, a density of 2,500 kg m⁻³ and refractive index $1.5+0.003i$, where $i$ is the imaginary unit. The effective radius is the mean radius weighted by grain area. The effective variance uses the same weights and divides the variance of radius by the square of that mean. The smaller grains then have $\kappa=499$ m² kg⁻¹ and the larger ones 168 m² kg⁻¹.

<a id="theory-21.2.1-p12"></a>
A steady column can also hide motion, with lifting and fallout large and equal. **Optical depth tells us how strongly the air dims sunlight now. To find out whether the ground changed, we need a view of the ground.** From orbit, though, we see the ground through whatever dust is still overhead. Can we separate the two?

<a id="theory-21.2.2"></a>
## 21.2.2 Surface and atmospheric contrast

<a id="theory-21.2.2-p1"></a>
Hold the viewing and lighting angles fixed while we vary the dust overhead and the brightness of the ground. The Sun stands 40° from the vertical, a camera looks straight down and we use red light at 650 nm, so the 880 nm depths above do not apply. How bright is the view compared with a perfectly white, matte surface under the same Sun without air? That ratio is the *reflectance factor* $R$, a dimensionless number. The camera records the scene’s radiance $L$ in W m⁻² sr⁻¹ nm⁻¹. For the white surface, let $E_0$ be the irradiance on a plane facing the Sun above the atmosphere, in W m⁻² nm⁻¹. Level ground without air would receive $\mu_0E_0$, with $\mu_0=\cos40^\circ=0.766$. The white surface would send all of that back, equally bright in every direction, with radiance $\mu_0E_0/\pi$, where $\pi$ is the circle constant.

<a id="theory-21.2.2-eq1"></a>
[Equation 21.2.2.1](#theory-21.2.2-eq1)

$$
R=\frac{\pi L}{\mu_0E_0}.
$$

<a id="theory-21.2.2-p2"></a>
Our ground is matte too, but it reflects only a fraction $A$ of the 650 nm light that reaches it. This is its ground albedo at that wavelength, and it must lie between 0 and 1. The camera looks in just one direction. If the scene sends more light that way than the matte white reference does, its reflectance factor $R$ can exceed 1.

<a id="theory-21.2.2-p3"></a>
Dust does two things to the view. It scatters some sunlight straight back to the camera, and it dims the light going down to the ground and up again. The reading is therefore an air term plus a ground term. The air term, $R_\text{dust}$, is what the camera would read over ground that reflects nothing. In the ground term, a fraction $t_\downarrow$ of the incoming sunlight reaches the ground before any bounce there, and the layer multiplies the ground’s brightness by $t_\uparrow$ on the way up. Both transmissions include scattered light as well as the direct beam. The dust also sends a fraction $s$ of the light leaving the ground back down, and the denominator below adds up those returns.

<a id="theory-21.2.2-eq2"></a>
[Equation 21.2.2.2](#theory-21.2.2-eq2)

$$
R=R_\text{dust}+\frac{A\,t_\downarrow t_\uparrow}{1-As}.
$$

<a id="theory-21.2.2-p4"></a>
We calculated the four layer properties by scalar *adding-doubling*, which builds a thick layer from very thin ones, follows light scattered any number of times and ignores polarization. We used 32 angular nodes over each hemisphere. At each encounter the grains scatter 97.5% of the light they intercept and absorb the rest. This scattered fraction is the *single-scattering albedo*. Their *asymmetry parameter* $g$, [the mean cosine of the scattering angle](../optics/phase-functions.md#theory-8.4.2-p2), is 0.673, so they scatter mostly forward. Both values come from work on Martian dust at 650 nm [[3]](#chen "Chen-Chen et al. (2019) · Accepted manuscript, PDF 1 and 6 · Asymmetry parameter 0.673, and the fixed single-scattering albedo 0.975 taken from Wolff et al. (2009)."), where the 97.5% was itself an assumed input. We add a smooth, single-peaked scattering pattern, the Henyey–Greenstein form, and a uniform layer without gas or ice.

<details class="theory-proof">
<summary>Show full derivation · Equation 21.2.2.3 · Bounce light between ground and dust</summary>

<a id="theory-21.2.2-p5"></a>
Sunlight first reaches the ground with flux $\mu_0E_0t_\downarrow$, before any reflection there. The ground reflects a fraction $A$ of it. The dust returns a fraction $s$ of that light, the ground reflects a fraction $A$ again, and so on.

<a id="theory-21.2.2-p6"></a>
Let $G$ be the total upward flux leaving the ground, in W m⁻² nm⁻¹. Each round trip multiplies the light by $As$, which is less than one, so the bounces form a geometric series.

<a id="theory-21.2.2-eq3" tabindex="-1"></a>
[Equation 21.2.2.3](#theory-21.2.2-eq3) · Add up every bounce

$$
\begin{aligned}
G &= A\,\mu_0E_0t_\downarrow\left[1+As+(As)^2+\cdots\right]\\
&= \frac{A\,\mu_0E_0t_\downarrow}{1-As}.
\end{aligned}
$$

<a id="theory-21.2.2-p18"></a>
A matte surface with this flux has radiance $G/\pi$ in every direction. The camera receives $t_\uparrow G/\pi$ from it, including light that left the ground in another direction and was scattered into the view. Swapping source and camera does not change how well a layer connects them. This reciprocity makes $t_\uparrow$ equal to the total transmission, direct plus scattered, of a beam that enters the uniform layer straight down. Multiply $t_\uparrow G/\pi$ by $\pi/(\mu_0E_0)$ and add $R_\text{dust}$ to recover [Equation 21.2.2.2](#theory-21.2.2-eq2).

</details>

### From a reading back to the ground

<a id="theory-21.2.2-p37"></a>
Before calculating the ground albedo, check which readings the model can produce. In this layer both transmissions are positive and $0\le s<1$. As $A$ rises from 0 to 1, the numerator of $A/(1-As)$ grows, while the denominator never grows and stays positive. The ground term therefore rises continuously from zero. The lowest reading, over black ground, is $R_\text{dust}$. The highest, over perfectly reflecting matte ground, is $R_\text{white}=R_\text{dust}+t_\downarrow t_\uparrow/(1-s)$. **Each reading from $R_\text{dust}$ to $R_\text{white}$ fits exactly one ground albedo. A reading outside that range fits none, for this dust at this depth.**

<a id="theory-21.2.2-p7"></a>
Inside the range, subtract the dust term and divide by the two transmissions. Call the result $y$, so that $y=A/(1-As)$, and solve for $A$.

<a id="theory-21.2.2-eq4"></a>
[Equation 21.2.2.4](#theory-21.2.2-eq4)

$$
y=\frac{R-R_\text{dust}}{t_\downarrow t_\uparrow},
\qquad
A=\frac{y}{1+ys}.
$$

<a id="theory-21.2.2-p48"></a>
Inside the range, $y$ cannot be negative, so $1+ys$ is at least 1. Above the range, the denominator stays positive and the formula gives $A>1$. Below the range, $y$ is negative. If $s>0$, the denominator can reach zero or turn negative, so even a positive answer can be unphysical. Check the range first.

<a id="theory-21.2.2-p8"></a>
These are the layer properties for our two scenes. Neither transmission is the direct beam. At a depth of 1.50, 72% of the sunlight reaches the ground before any ground reflection, but only 14% arrives unscattered.

| Case | $\tau$, 650 nm | $R_\text{dust}$ | $t_\downarrow$ | $t_\uparrow$ | $s$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clearer scene | 0.30 | 0.01845 | 0.93930 | 0.96236 | 0.08951 |
| Dusty scene | 1.50 | 0.12928 | 0.71866 | 0.79909 | 0.27169 |

### Two histories, one reading

<a id="theory-21.2.2-p9"></a>
Begin with dark ground, $A=0.120$, under thin dust, $\tau=0.30$. In the first history the ground stays the same and the depth grows to 1.50. In the second the air stays the same and we solve for the ground albedo that gives the same final reading.

| Scene | Optical depth at 650 nm | Ground albedo | Reading | Direct beam left |
| --- | ---: | ---: | ---: | ---: |
| Before | 0.30 | 0.120 | 0.128 | 0.676 |
| Dust in the air | 1.50 | 0.120 | 0.201 | 0.141 |
| Brighter ground | 0.30 | 0.198 | 0.201 | 0.676 |

<a id="theory-21.2.2-p19"></a>
For $A=0.120$, [Equation 21.2.2.2](#theory-21.2.2-eq2) gives 0.1281 at $\tau=0.30$ and 0.2005 at $\tau=1.50$. Put $R=0.2005$ and the clearer layer’s properties into [Equation 21.2.2.4](#theory-21.2.2-eq4) to find $A\approx0.198$. We checked all three scenes by tracing individual photons. We used the same inputs in both calculations, rounding the brighter ground’s albedo to 0.1978 for this check. The two methods agreed within about two standard errors.

<a id="theory-21.2.2-p10"></a>
The match shows what is possible, not how often Mars produces such a pair. Between them lie endless mixtures. At $\tau=1.00$, for example, a ground albedo of 0.166 gives the same reading. In Figure 21.2.2.1, follow the arrows from the same starting point to the same curve.

<a id="theory-21.2.2-fig1"></a>
<img src="../../images/martian-dust-cycles/match.svg" width="340" alt="Two charts share a horizontal axis of dust optical depth from 0 to 1.8. In the top chart, a falling curve shows combinations of optical depth and ground albedo that give a reflectance factor of 0.201. From a start at optical depth 0.3 and albedo 0.12, where the reflectance factor is 0.128, more dust in the air leads to the curve at 1.5 and 0.12, and brighter ground leads to it at 0.3 and 0.198. In the bottom chart, the fraction of direct sunlight reaching the ground is 0.14 with dust in the air and 0.68 with brighter ground.">

**Figure 21.2.2.1.** Every point on the upper curve looks equally bright from straight above. Depth increases to the right, so the dusty scene from the left of the map now sits on the right. Adding dust to the air or brightening the ground reaches the same curve. Measuring the direct beam picks out one depth, and the curve then gives one ground albedo for the grains we assumed. Both charts are our calculations for 650 nm with the Sun 40° from vertical, not observations. The albedo axis starts at 0.08.

<a id="theory-21.2.2-p35"></a>
A second color or viewing angle may separate these two scenes. We still need a model of both dust and ground. [Section 8.5](../optics/radiative-transfer.md#theory-8.5.3-p20) shows how two different scenes can agree even at two angles.

### Does more dust always brighten the scene?

<a id="theory-21.2.2-p11"></a>
No. Look at the two terms in [Equation 21.2.2.2](#theory-21.2.2-eq2). Over our dark ground, thickening the dust from 0.30 to 1.50 raises its own share of the reading from 0.018 to 0.129 and cuts the ground’s share from 0.110 to 0.071. The gain wins. Over ground with $A=0.50$ the loss is larger, and the reading *falls* from 0.492 to 0.462. The two effects balance at $A\approx0.374$ for this pair of depths, this geometry and these grains.

<a id="theory-21.2.2-p49"></a>
Even over the same ground, the size of the step matters. Over ground with $A=0.30$, increasing optical depth from 0.30 to 1.50 raises the reading from 0.297 to 0.317, yet the first small step, to 0.31, lowers it by about 0.00004. At three decimal places both readings are 0.297.

<a id="theory-21.2.2-p38"></a>
Now let the air clear from 1.50 back to 0.30, and each change reverses. The dark scene dims from 0.201 to 0.128. The bright one, with $A=0.50$, gains from 0.462 to 0.492. **A scene can brighten because dust has left the air.** In both cases the direct beam strengthens, from 0.141 to 0.676.

<a id="theory-21.2.2-p12"></a>
Vincendon and colleagues found the same ambiguity in orbital data at 1 µm. Near a visible optical depth of 0.4, a change of only 0.1 raises the reflectance of dark regions by about 0.01 and slightly lowers that of the brightest. This looks like dust moving from bright to dark ground [[4]](#vincendon09 "Vincendon et al. (2009) · Accepted manuscript, PDF 13–14, §4.3 · A small change in airborne dust imitates dust moving between bright and dark regions.").

### Measure the direct solar beam

<a id="theory-21.2.2-p13"></a>
With a calibrated sensor facing the Sun on the ground, compare the direct irradiance $E_\text{direct}$ with its value above the air. Count only sunlight that arrives without being scattered. The slanted beam crosses a depth of $\tau/\mu_0$. With $e$ the base of natural logarithms, apply [Equation 8.5.1.1](../optics/radiative-transfer.md#theory-8.5.1-eq1), then take the logarithm to recover the depth.

<a id="theory-21.2.2-eq5"></a>
[Equation 21.2.2.5](#theory-21.2.2-eq5)

$$
\begin{aligned}
\frac{E_\text{direct}}{E_0}&=e^{-\tau/\mu_0},\\
\tau&=-\mu_0\ln\frac{E_\text{direct}}{E_0}.
\end{aligned}
$$

<a id="theory-21.2.2-p14"></a>
Ground albedo appears in neither line. Landers on Mars have measured this extinction of sunlight and used it to check the dust record [[5]](#haberle "Haberle et al. (2017) · Excerpt, PDF 10, §2.4 · Upward views of the extinction of sunlight as ground truth for opacity."). Particula’s `get_column_optics` multiplies extinction by path length for each layer and returns the transmitted fraction of the direct beam, not the total transmissions in the layer table. Give it the slanted path.

```python
from math import cos, radians

from particula.optics import get_column_optics

height = 10_000.0  # m, uniform layer
path = height / cos(radians(40))
for depth in (0.30, 1.50):
    column = get_column_optics([depth / height], [path])
    print(f"{depth:.2f}  {float(column.transmission):.3f}")
```

<a id="theory-21.2.2-p15"></a>
It prints 0.676 for the clearer air and 0.141 for the dusty air, so the clearer scene transmits 4.8 times as much direct sunlight. The 10 km height cancels. A real instrument also collects some light scattered close to the Sun. Remove that extra light before taking the logarithm or the air will look too clear. Now run the calculation backward. A corrected beam of 0.141 gives $\tau=-0.766\ln0.141=1.50$.

<a id="theory-21.2.2-p16"></a>
Match the wavelength, place and time of the view from above. Check that the slant path to the Sun samples dust typical of the whole camera footprint. If the rover sits under one clear part of a patchy sky, the camera can see more dust than the beam suggests. From the total optical depth, subtract independent estimates of other contributions, such as ice clouds. Without them, the beam alone cannot tell how much of the extinction comes from dust.

### Combine the beam and camera measurements

<a id="theory-21.2.2-p39"></a>
Before combining the measurements, check the camera view for ice too. Subtracting ice from the beam’s optical depth leaves its effect on reflected light untouched. If ice or gas matters, model it in the reflected light or set that observation aside. The beam gives the optical depth. Use a table row only if the depth, angles and grains match. Otherwise, repeat the adding-doubling calculation for those conditions to get the four layer properties. Those set the [range of readings](#theory-21.2.2-p37) that some ground can explain. A camera reading of 0.201 lies inside the range for both of our scenes, so [Equation 21.2.2.4](#theory-21.2.2-eq4) applies. A beam of 0.676 gives $A=0.198$. A beam of 0.141 gives $A=0.121$, slightly above the original 0.120 because we rounded both readings.

### What if no ground fits?

<a id="theory-21.2.2-p52"></a>
Keep the camera reading at 0.201. Try a beam that has only 4% of its original strength, then an even thicker layer with an optical depth of 8.

| Case | $\tau$, 650 nm | $R_\text{dust}$ | $t_\downarrow$ | $t_\uparrow$ | $s$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trial, 4% beam | 2.4658 | 0.2139 | 0.5862 | 0.6778 | 0.3519 |
| Trial, very thick | 8.00 | 0.4196 | 0.2192 | 0.2656 | 0.5060 |

<a id="theory-21.2.2-p40"></a>
The 4% beam gives a depth of 2.47. Dust over black ground would read 0.214, and perfectly reflecting ground would raise that to 0.827. The reading lies below the whole range. **Even black ground would look too bright under this dust layer.** At a trial depth of 8, only about 0.003% of the direct beam remains. This extreme case gives a range of 0.420–0.537, so 0.201 fails again. In either case, stop before solving for $A$. Check the correction for scattered light, the calibration and whether both instruments saw the same place at the same time. Then check the assumed grains. For example, changing the mean scattering cosine $g$ from 0.673 to 0.754 lets the 4% case fit a ground albedo of about 0.09.

### Does a fit settle what the ground did?

<a id="theory-21.2.2-p41"></a>
A reading inside the range shows that the model can fit, not that it is right. Take two visits to one place. The camera reads 0.1281 and then 0.2005, and the beam gives optical depths of 0.30 and then 1.50. Keep these four values fixed. Change only the assumed $g$, the same for both visits, and solve again for the ground. We chose 0.630 and 0.754 as illustrative trials, not measured limits for Mars. The calculations keep the unrounded model readings.

| Assumed $g$ | Ground albedo, first visit | Second visit | Inferred change |
| ---: | ---: | ---: | ---: |
| 0.630 | 0.1173 | 0.0906 | −0.0267 |
| 0.673 | 0.1200 | 0.1200 | 0 |
| 0.754 | 0.1241 | 0.1652 | +0.0411 |

<a id="theory-21.2.2-p42"></a>
From the same observations we infer ground that darkened, stayed the same or brightened. **The beam settles the change in optical depth. The sign of the change on the ground still depends on how we think the grains scatter.** Different scattering patterns can share the same mean cosine. Measuring how much light goes into each direction would narrow the choice. So would a later view through clearer air. At a depth of 0.30, the same trial values of $g$ move the albedo only from 0.117 to 0.124.

<a id="theory-21.2.2-p43"></a>
Return to the two alternative endings in Figure 21.2.2.1. Could these equally bright scenes have the same ground albedo? Look for overlapping ranges in each row. Both scenes give the same camera reading, about 0.2005. Keep its unrounded value and allow a 20% error either way in each scene’s optical depth. Each row below uses the same grains for both scenes and gives the lowest and highest ground albedo found at 61 evenly spaced depths. The first two columns give the fraction scattered at each encounter and the mean cosine $g$. The changed values are illustrative trials.

| Scattered | Mean cosine | Dusty scene $A$, $\tau=1.50\pm20\%$ | Clearer scene $A$, $\tau=0.30\pm20\%$ |
| ---: | ---: | ---: | ---: |
| 97.5% | 0.673 | 0.0823–0.1500 | 0.1966–0.1989 |
| 97.5% | 0.754 | 0.1467–0.1797 | 0.2001–0.2007 |
| 94% | 0.754 | 0.2059–0.2122 | 0.2051–0.2071 |

<a id="theory-21.2.2-p44"></a>
In the first row, the same percentage error in depth gives a much wider range of albedos under thick dust than under thin dust. Even so, the ranges stay apart in both of the first two rows. **Only the last row allows the same ground under both skies.** Here the grains absorb more light and scatter more strongly forward than in the first row. At the stated depths of 0.30 and 1.50 we still infer different albedos, 0.2062 and 0.2101. But if the thicker layer’s depth is really 1.79, within the allowed error, both estimates round to 0.206. The extra light from the dust then almost exactly balances the loss of light from the ground. The beam still distinguishes the depths, yet the same ground could lie beneath both scenes.

### When does infrared light help?

<a id="theory-21.2.2-p17"></a>
Many places have no lander. An orbiter can still measure the infrared light that Mars emits. Dust replaces part of the ground’s glow with its own. When the dust is cooler than the ground, the scene looks colder through the dust.

<a id="theory-21.2.2-p50"></a>
Let $B(T)$ be the Planck radiance of a *blackbody*, a perfect emitter, at temperature $T$ in K. We give infrared radiance per unit wavenumber, in W m⁻² sr⁻¹ (cm⁻¹)⁻¹, not per nanometre as for the camera. Assume that the ground emits as a blackbody at the infrared wavelength we use. It need not be black in sunlight. The ground is at $T_\text{ground}$ and the dust above it at a single temperature $T_\text{air}$. The dust absorbs and emits but does not scatter, and its absorption optical depth is $\tau_\text{abs}$. An orbiter looking straight down receives radiance $L_\text{IR}$ in the same units as $B$. For one layer we can write the equation used for Mars Global Surveyor [[6]](#smith "Smith et al. (2000) · Preprint, PDF 3, Eq. 1 · Radiance from the surface and an absorbing, nonscattering atmosphere."),

<a id="theory-21.2.2-eq6"></a>
[Equation 21.2.2.6](#theory-21.2.2-eq6)

$$
\begin{aligned}
L_\text{IR} &= B(T_\text{ground})e^{-\tau_\text{abs}}\\
&\quad+B(T_\text{air})\left(1-e^{-\tau_\text{abs}}\right).
\end{aligned}
$$

<a id="theory-21.2.2-p20"></a>
We work at 1075 cm⁻¹, a wavelength of 9.3 µm, and divide the visible extinction depth by 2.6 to get $\tau_\text{abs}$. Montabone and colleagues use that factor for Mars and warn that it can be far off [[7]](#montabone "Montabone et al. (2015) · Accepted manuscript, PDF 11, §2.2 · Conversion from 9.3 µm absorption to visible extinction, and its uncertainty."). Applying it at 650 nm is our assumption. Our two scenes then have absorption depths of 0.115 and 0.577. The table gives each reading of the whole scene as a *brightness temperature*, the temperature of a blackbody with the same radiance.

| Ground temperature (K) | Air temperature (K) | Reading, clearer scene (K) | Reading, dusty scene (K) | Dusty minus clearer (K) |
| ---: | ---: | ---: | ---: | ---: |
| 270 | 210 | 265.75 | 250.96 | −14.79 |
| 215 | 215 | 215.00 | 215.00 | 0 |
| 200 | 215 | 201.96 | 207.31 | +5.35 |

<a id="theory-21.2.2-p21"></a>
Over warm ground, dust makes the scene look colder. Over cold ground, it makes the scene look warmer. When the two temperatures are equal, the dust emits exactly what it blocks and disappears from the reading at any absorption depth. That perfect cancellation needs blackbody ground and dust that does not scatter infrared light. Real dust can leave a small signal, but low contrast makes a poor test. Montabone’s team therefore kept only observations with the ground more than 5 K warmer than the warmest air above it [[7]](#montabone "Montabone et al. (2015) · Accepted manuscript, PDF 8–9, §2.1.1 · Screen on the contrast between surface and air temperature.").

### A cold patch can pass for dust

<a id="theory-21.2.2-p22"></a>
Contrast is not enough if we do not know the ground temperature. Return to the first row and keep the air at 210 K. Dusty air over ground at 270 K reads 250.96 K. So does the clearer air over ground at **254.34 K**. One infrared channel cannot separate them. An independent measurement of the ground can. If it gives 270 K, the cold patch is ruled out, and with the air temperature known the reading yields the absorption depth. This matters because brighter ground absorbs less sunlight and may be cooler.

<details class="theory-proof">
<summary>Show full derivation · Equations 21.2.2.7 and 21.2.2.8 · Find the ground that imitates dust</summary>

<a id="theory-21.2.2-p23"></a>
Subtract $B(T_\text{air})$ from both sides of [Equation 21.2.2.6](#theory-21.2.2-eq6).

<a id="theory-21.2.2-eq7" tabindex="-1"></a>
[Equation 21.2.2.7](#theory-21.2.2-eq7) · Contrast that survives the dust

$$
\begin{aligned}
L_\text{IR}-B(T_\text{air})
&=\left[B(T_\text{ground})-B(T_\text{air})\right]\\
&\quad\times e^{-\tau_\text{abs}}.
\end{aligned}
$$

<a id="theory-21.2.2-p24"></a>
If $T_\text{ground}=T_\text{air}$ the right side is zero for every absorption depth, which is the second row of the table. Now set the readings of the dusty and clearer scenes equal, with the same air temperature. Let $T_\text{mimic}$ be the ground temperature needed under the clearer air.

<a id="theory-21.2.2-eq8" tabindex="-1"></a>
[Equation 21.2.2.8](#theory-21.2.2-eq8) · Ground that imitates the dusty scene

$$
\begin{aligned}
B(T_\text{mimic})&=B(T_\text{air})\\
&\quad+\left[B(T_\text{ground})-B(T_\text{air})\right]\\
&\qquad\times e^{-(\tau_\text{abs,dusty}-\tau_\text{abs,clearer})}.
\end{aligned}
$$

<a id="theory-21.2.2-p25"></a>
The two absorption depths differ by $1.20/2.6=0.4615$. For ground at 270 K and air at 210 K, inverting the Planck function at 1075 cm⁻¹ gives 254.34 K.

</details>

<a id="theory-21.2.2-p26"></a>
How can we tell a cold patch from a dusty column? A second channel where the dust is more transparent can help estimate the ground temperature. Smith and colleagues used one near 1300 cm⁻¹ [[6]](#smith "Smith et al. (2000) · Preprint, PDF 4 · Surface temperature from a clearer spectral region near 1300 cm⁻¹."). We need the air temperature as well. Even then, infrared and visible depths need not move together. If the grains change size, the visible depth can change with no detectable infrared change [[4]](#vincendon09 "Vincendon et al. (2009) · Accepted manuscript, PDF 14, §4.3 · Visible optical depth can vary without a detectable thermal infrared change.").

### One storm, opposite changes on the ground

<a id="theory-21.2.2-p27"></a>
What has the ground on Mars done? Vincendon and colleagues followed a region called Alcyonius through the global storm of Mars Year 28. They corrected orbital images for airborne dust and estimated the surface albedo over all solar wavelengths [[8]](#vincendon15 "Vincendon et al. (2015) · Accepted manuscript, PDF 18–19, Figs. 11–12 · Albedo of Alcyonius before and after the Mars Year 28 storm."). These are not our 650 nm values.

| Part of Alcyonius | Surface albedo before | After | Authors’ interpretation |
| --- | ---: | ---: | --- |
| North | 0.13 | 0.18 | Dust arrived |
| South | 0.20 | about 0.20 | Little change |
| Western edge | 0.24 | 0.16 | Dust removed |

<a id="theory-21.2.2-p28"></a>
The same storm brightened one part and darkened another. Did the change last? In the north, albedo rose by 0.05, while earlier variations of about ±0.01 lay within the uncertainty of the dust correction. That brightening was still there in the next Mars year at a solar longitude of 202°, an angle that marks the season and runs through 360° each Mars year. By 336° it had gone. The gap leaves open whether the dust left suddenly or gradually [[8]](#vincendon15 "Vincendon et al. (2015) · Accepted manuscript, PDF 18–19 · Earlier variability, persistence to solar longitude 202° of Mars Year 29 and clearing by 336°.").

<a id="theory-21.2.2-p29"></a>
Persistence makes a strong case for a change on the ground, but the evidence is not free of assumptions about the air. No lander measured the optical depth at Alcyonius. The authors normally used measurements from distant rovers. They also tested optical depths from infrared maps [[8]](#vincendon15 "Vincendon et al. (2015) · Accepted manuscript, PDF 8 and 12–13 · Sources of the optical depth used in the correction, and the sensitivity of dark surfaces to that choice."). In their global comparison, the maps gave dark surfaces about 20% higher albedos than the rover correction did. At 0.13 that would mean an increase of 0.026, about half the northern rise. This comparison tells us how much the choice can matter, but it gives no local error estimate for the difference between dates. The authors inferred dust arriving and leaving from the change in albedo. Nobody weighed it.

### At Jezero, most darkening came before the air cleared

<a id="theory-21.2.2-p33"></a>
In January 2022 a regional storm crossed Jezero crater while the Perseverance rover stayed in one place. Its Mastcam-Z camera measured direct sunlight at 880 nm, which gives the optical depth of all the aerosol overhead, dust and any ice together. Near noon the value was below 0.4 on sol 312, almost 1.4 on sol 316 and 0.4 on sol 319, where a sol is a Martian solar day [[9]](#vicente "Vicente-Retortillo et al. (2023) · Print p. 8 · Near-noon optical depth at 880 nm on sols 312, 316 and 319.").

<a id="theory-21.2.2-p45"></a>
The rover’s weather station, MEDA, watched about 3 m² of ground beside it. It compared reflected light at 0.3–3 µm with sunlight arriving at 0.19–1.1 µm. The two bands differ, so the ratio is a broadband stand-in for albedo, not our $A$ at 650 nm. The storm was already underway on sol 315. From that day to sol 319 the ratio *fell* by 17%, which the authors attribute mainly to the removal of dust [[9]](#vicente "Vicente-Retortillo et al. (2023) · Print pp. 2–3 and 8 · Measurement bands, patch size and the 17% fall in surface albedo at Jezero.").

<a id="theory-21.2.2-p34"></a>
The ratio fell 11% between sols 315 and 316. A gap in sampling leaves the timing and cause of that step uncertain. The near-noon optical depth on sol 316 was almost 1.4 [[9]](#vicente "Vicente-Retortillo et al. (2023) · Print pp. 8 and 10 · Timing and limits of the surface record."). The air then cleared by sol 319. “Below 0.4” on sol 312 is only an upper bound, so we cannot say that the air had returned to its state before the storm.

<a id="theory-21.2.2-p46"></a>
If the patch lost dust, where did it go? Some may still have been in the air, and wind may have carried some away. [Equation 21.2.1.1](#theory-21.2.1-eq1) allows both, and without the mass exchanged we cannot close the budget. We found no calibrated orbital brightness to pair with these data.

### Which measurement should come next?

<a id="theory-21.2.2-p36"></a>
Suppose the scene has brightened or darkened. With a sensor on the ground, measure the direct Sun first. From orbit alone, try infrared if you know both temperatures and they differ enough. Otherwise, plan another view after the air clears.

| Measurement | Airborne dust changes | Ground alone changes | What stays open |
| --- | --- | --- | --- |
| Brightness in one color and direction | Brightens or darkens with either more dust or less, depending on the ground, the grains, the angles and the two depths | Brightens or darkens | Which cause, or both |
| Direct beam relative to sunlight above the air | At a fixed solar angle, weakens as optical depth rises and strengthens as it falls | Unchanged | Ice or other extinction, dust mass and surface change |
| Infrared, both temperatures known and far enough apart | Shifts with absorption depth | Known ground temperature accounts for it | Conversion to visible depth, grain size, scattering and surface emission |
| Infrared, ground temperature unknown | Shifts with absorption depth | A warmer or cooler patch can mimic the shift | Dust or temperature |
| Same lighting and view after clearing | Returns to its earlier brightness if the ground, optical depth and grain scattering all match the first visit | Change persists until the ground changes again | Any change in grain scattering, when the ground changed and how much mass moved |

<a id="theory-21.2.2-p30"></a>
Take a scene that has darkened. More dust over bright ground would weaken the beam, and dust clearing from above dark ground would strengthen it. The loss of a bright coating alone would leave it unchanged. Air and ground can also change together.

<a id="theory-21.2.2-p47"></a>
Dust can hang in the air, then settle and brighten the ground below. In that case the direct Sun dims first and recovers, while part of the brightening stays. For the later view, use the same wavelength and geometry, and match the earlier optical depth and grain scattering or correct for the difference. A recovered beam is not enough. At a depth of 0.30 over ground with $A=0.120$, changing $g$ from 0.630 to 0.754 lowers the reading from 0.131 to 0.124 with no change in the beam or the ground.

<a id="theory-21.2.2-p31"></a>
> A brighter scene can mean more dust over dark ground, less dust over bright ground or a change in the ground itself. Measure the direct Sun at the same place, time and wavelength to find the optical depth. Before solving for ground albedo, check whether the camera reading falls between the predictions for black and perfectly reflecting ground. Even a fit depends on how the grains scatter, so check it against a later view through clearer air.

<a id="theory-21.2.2-p32"></a>
Our visible scenes assume uniform dust over flat, matte ground, without gas or ice. The infrared test adds blackbody ground and dust at one temperature that does not scatter. No measurement here gives a deposited mass. Our budget excludes new dust, burial and trapping in ice. Under those assumptions, if the airborne mass recovers and the ground’s dust mass does not, wind must have carried dust across the boundary. A recovered optical depth alone proves neither mass recovery nor transport.

<a id="theory-21.2.2-p51"></a>
Our Martian pulse began with dust lifted from the ground. On Venus and Titan, particles can form in the atmosphere itself. If [two layers match in two colors](venus-clouds-and-titan-haze.md#theory-21.3.1-p3), how much can we tell about what formed them?

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="openstax"></a>
[1] Andrew Fraknoi, David Morrison and Sidney C. Wolff (2022). *Astronomy 2e*. OpenStax. [ISBN 9781951693503](https://openstax.org/details/books/astronomy-2e). [PDF](https://assets.openstax.org/oscms-prodcms/media/documents/astronomy-2e_-_WEB.pdf#page=357), p. 357, §10.4 and Fig. 10.23.
[Return to dust lifting](#theory-21.2.1-p1).

<a id="bertrand"></a>
[2] T. Bertrand, M. A. Kahre, R. Urata, A. Määttänen and others (2022). Impact of the coagulation of dust particles on Mars during the 2018 global dust storm. *Icarus* 388, 115239. [doi:10.1016/j.icarus.2022.115239](https://doi.org/10.1016/j.icarus.2022.115239). [Accepted manuscript](https://arxiv.org/abs/2208.12374v2), PDF 4. The sizes are the authors’ review of earlier studies. The two masses compared in the text are our calculation.
[Return to grain size](#theory-21.2.1-p15).

<a id="chen"></a>
[3] H. Chen-Chen, S. Pérez-Hoyos and A. Sánchez-Lavega (2019). Characterisation of Martian dust aerosol phase function from sky radiance measurements by MSL engineering cameras. *Icarus* 330, 16–29. [doi:10.1016/j.icarus.2019.04.004](https://doi.org/10.1016/j.icarus.2019.04.004). [Accepted manuscript](https://arxiv.org/abs/1905.01074), PDF 1 and 6. The manuscript gives the asymmetry parameter as 0.673 on PDF 1 and 13 and as 0.687 on PDF 8. We use 0.673.
[Return to the grain properties](#theory-21.2.2-p4).

<a id="vincendon09"></a>
[4] M. Vincendon, Y. Langevin, F. Poulet, A. Pommerol and others (2009). Yearly and seasonal variations of low albedo surfaces on Mars in the OMEGA/MEx dataset: Constraints on aerosols properties and dust deposits. *Icarus* 200, 395–405. [doi:10.1016/j.icarus.2008.12.012](https://doi.org/10.1016/j.icarus.2008.12.012). [Accepted manuscript](https://arxiv.org/abs/1103.3426), PDF 13–14, §4.3.
Return to [the orbital ambiguity](#theory-21.2.2-p12) or [changing grain size](#theory-21.2.2-p26).

<a id="haberle"></a>
[5] Robert M. Haberle, R. Todd Clancy, François Forget, Michael D. Smith and Richard W. Zurek, eds. (2017). *The Atmosphere and Climate of Mars*. Cambridge University Press. [doi:10.1017/9781139060172](https://doi.org/10.1017/9781139060172). [Publisher’s excerpt](https://assets.cambridge.org/97811070/16187/excerpt/9781107016187_excerpt.pdf#page=10), PDF 10, §2.4.
[Return to the direct Sun](#theory-21.2.2-p14).

<a id="smith"></a>
[6] M. D. Smith, J. C. Pearl, B. J. Conrath and P. R. Christensen (2000). Mars Global Surveyor Thermal Emission Spectrometer (TES) observations of dust opacity during aerobraking and science phasing. *Journal of Geophysical Research: Planets* 105, 9539–9552. [doi:10.1029/1999JE001097](https://doi.org/10.1029/1999JE001097). [NASA preprint](https://ntrs.nasa.gov/citations/20000073304), PDF 3–4, Eq. 1.
Return to [the infrared equation](#theory-21.2.2-p50) or [the clearer channel](#theory-21.2.2-p26).

<a id="montabone"></a>
[7] L. Montabone, F. Forget, E. Millour, R. J. Wilson and others (2015). Eight-year climatology of dust optical depth on Mars. *Icarus* 251, 65–95. [doi:10.1016/j.icarus.2014.12.034](https://doi.org/10.1016/j.icarus.2014.12.034). [Accepted manuscript](https://arxiv.org/abs/1409.4841), PDF 8–9, §2.1.1, and PDF 11, §2.2.
Return to [the conversion factor](#theory-21.2.2-p20) or [the temperature screen](#theory-21.2.2-p21).

<a id="vincendon15"></a>
[8] M. Vincendon, J. Audouard, F. Altieri and A. Ody (2015). Mars Express measurements of surface albedo changes over 2004–2010. *Icarus* 251, 145–163. [doi:10.1016/j.icarus.2014.10.029](https://doi.org/10.1016/j.icarus.2014.10.029). [Accepted manuscript](https://arxiv.org/pdf/1407.2831#page=18), PDF 8, 12–13 and 18–19, Figs. 11–12.
Return to [the albedo changes](#theory-21.2.2-p27), [how long they lasted](#theory-21.2.2-p28) or [the dust correction](#theory-21.2.2-p29).

<a id="vicente"></a>
[9] A. Vicente-Retortillo, G. M. Martínez, M. T. Lemmon, R. Hueso and others (2023). Dust lifting through surface albedo changes at Jezero crater, Mars. *Journal of Geophysical Research: Planets* 128, e2022JE007672. [doi:10.1029/2022JE007672](https://doi.org/10.1029/2022JE007672). [Open copy](https://hal.science/hal-04905002/document), print pp. 2–3, 8 and 10, one less than the PDF page.
Return to [the storm at Jezero](#theory-21.2.2-p33), [the darker patch](#theory-21.2.2-p45) or [the timing](#theory-21.2.2-p34).
